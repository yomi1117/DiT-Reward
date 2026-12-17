"""Training entrypoint for hpsv3_genrm (clean-image BT reward).

Supports two routes controlled by `model.backbone_type` in yaml:
- sd3: SD3.5 medium/large via `reward_model.py`
- qwenimage: Qwen-Image via `qwenimage_reward_model.py`
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, List, Optional, Tuple

import torch
import yaml
from transformers import TrainingArguments

# PyTorch 2.6+ defaults weights_only=True, but transformers Trainer._load_rng_state
# uses bare torch.load() to read rng_state_*.pth which contains numpy objects.
# Monkey-patch it to always use weights_only=False (safe — these are our own ckpts).
import transformers.trainer as _hf_trainer
_orig_load_rng = _hf_trainer.Trainer._load_rng_state
def _patched_load_rng_state(self, checkpoint):
    _orig_torch_load = torch.load
    torch.load = lambda *a, **kw: _orig_torch_load(*a, **{**kw, "weights_only": False})
    try:
        return _orig_load_rng(self, checkpoint)
    finally:
        torch.load = _orig_torch_load
_hf_trainer.Trainer._load_rng_state = _patched_load_rng_state

# PyTorch 2.6+ defaults torch.load(weights_only=True), but DeepSpeed ZeRO
# checkpoints contain many custom objects (LossScaler, ZeroStageEnum, etc.).
# Rather than allowlisting them one by one, monkey-patch the DS checkpoint
# engine to always use weights_only=False (safe — these are our own ckpts).
try:
    import deepspeed.runtime.checkpoint_engine.torch_checkpoint_engine as _ds_ckpt
    _orig_load = _ds_ckpt.TorchCheckpointEngine.load
    def _patched_load(self, path, map_location=None):
        return torch.load(path, map_location=map_location, weights_only=False)
    _ds_ckpt.TorchCheckpointEngine.load = _patched_load
except Exception:
    pass

from .dataset import PairwiseImageCollator, PairwiseImageDataset
from .qwenimage_reward_model import QwenImageRMConfig, QwenImageRewardModel
from .reward_model import GenRMConfig, GenerativeBackboneRewardModel
from .trainer import BTRewardTrainer, compute_pairwise_accuracy


@dataclass
class DataConfig:
    train_json_list: List[str] = field(default_factory=list)
    test_json_list: List[List] = field(default_factory=list)  # [[name, [json,...]], ...]
    confidence_threshold: Optional[float] = None
    image_size: int = 512


@dataclass
class ExtraTrainingConfig(TrainingArguments):
    rm_head_lr: Optional[float] = None
    loss_margin: float = 0.0
    remove_unused_columns: bool = False
    save_full_model: bool = True


def _filter_kwargs(cls, raw: dict) -> dict:
    valid = {f.name for f in fields(cls)}
    return {k: v for k, v in raw.items() if k in valid}


def _coerce_value(raw: str) -> Any:
    """Parse a CLI override value via yaml.safe_load.

    Handles ints/floats/bools/null/lists/dicts naturally, falls back to str.
    Examples:
        "0.01"        -> 0.01
        "false"       -> False
        "null"        -> None
        "[15,28,37]"  -> [15, 28, 37]
        "cosine"      -> "cosine"
        "2e-4"        -> 0.0002 (special-cased; PyYAML 1.1 leaves it as str)
    """
    # PyYAML follows YAML 1.1: scientific notation without a dot ("2e-4")
    # is NOT a float, so safe_load returns the raw string. Try float first.
    try:
        if any(c in raw for c in "eE") and "[" not in raw and "{" not in raw:
            return float(raw)
    except ValueError:
        pass
    try:
        return yaml.safe_load(raw)
    except yaml.YAMLError:
        return raw


def _apply_overrides(cfg: Dict[str, Any], overrides: List[str]) -> List[Tuple[str, Any]]:
    """Apply ``key.subkey=value`` overrides in-place on the yaml-loaded dict.

    Returns the list of (dotted_key, parsed_value) actually applied, for logging.
    Creates intermediate dicts on the fly if needed.
    """
    applied: List[Tuple[str, Any]] = []
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"--override expects key=value, got: {item!r}")
        key, raw_val = item.split("=", 1)
        key = key.strip()
        value = _coerce_value(raw_val.strip())

        parts = key.split(".")
        node = cfg
        for p in parts[:-1]:
            if p not in node or not isinstance(node[p], dict):
                node[p] = {}
            node = node[p]
        node[parts[-1]] = value
        applied.append((key, value))
    return applied


def _parse_model_cfg(model_raw: dict):
    backbone_type = str(model_raw.get("backbone_type", "sd3")).lower()
    if backbone_type == "qwenimage":
        model_cfg = QwenImageRMConfig(**_filter_kwargs(QwenImageRMConfig, model_raw))
    elif backbone_type == "sd3":
        model_cfg = GenRMConfig(**_filter_kwargs(GenRMConfig, model_raw))
    else:
        raise ValueError("Supported backbones: sd3, qwenimage")
    return model_cfg, backbone_type


def parse_yaml(
    path: str,
    overrides: Optional[List[str]] = None,
) -> Tuple[object, str, DataConfig, ExtraTrainingConfig, List[Tuple[str, Any]]]:
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)

    applied = _apply_overrides(cfg, overrides or [])

    model_cfg, backbone_type = _parse_model_cfg(dict(cfg.get("model", {})))
    data_cfg = DataConfig(**_filter_kwargs(DataConfig, cfg.get("data", {})))

    training_raw = dict(cfg.get("training", {}))
    if "output_dir" not in training_raw:
        training_raw["output_dir"] = "output_models_genrm/run"
    training_args = ExtraTrainingConfig(**_filter_kwargs(ExtraTrainingConfig, training_raw))
    return model_cfg, backbone_type, data_cfg, training_args, applied


def build_eval_datasets(data_cfg: DataConfig):
    out = {}
    for entry in data_cfg.test_json_list:
        if isinstance(entry, dict):
            name = entry["name"]
            jsons = entry["json_list"]
        else:
            name, jsons = entry[0], entry[1]
        out[name] = PairwiseImageDataset(
            jsons,
            confidence_threshold=data_cfg.confidence_threshold,
            image_size=data_cfg.image_size,
        )
    return out


def _build_model_and_trainer(backbone_type, model_cfg, training_args, train_ds, eval_dict, collator):
    if backbone_type == "qwenimage":
        model = QwenImageRewardModel(model_cfg)
        trainer_cls = BTRewardTrainer
    else:
        model = GenerativeBackboneRewardModel(model_cfg)
        trainer_cls = BTRewardTrainer

    trainer = trainer_cls(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_dict,
        data_collator=collator,
        compute_metrics=compute_pairwise_accuracy,
        loss_margin=training_args.loss_margin,
    )
    return model, trainer


def _keep_trainable_key(k: str, backbone_type: str, model_cfg) -> bool:
    if "rm_head" in k or "lora_" in k:
        return True

    indices = getattr(model_cfg, "trainable_block_indices", None) or []
    return any(f"transformer_blocks.{i}." in k for i in indices)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--local_rank", type=int, default=-1)
    parser.add_argument(
        "--override",
        nargs="*",
        default=[],
        metavar="key=value",
        help=(
            "Dotted-key overrides for the yaml, applied after load. "
            "Values parsed by yaml.safe_load (supports int/float/bool/null/list). "
            "Examples: model.noise_sigma=0.01 training.rm_head_lr=2e-4 "
            "model.fixed_timestep=null model.feature_block_indices='[15,28,37]'"
        ),
    )
    parser.add_argument(
        "--tag",
        type=str,
        default=None,
        help=(
            "Experiment sub-directory name (under training.output_dir). "
            "Defaults to the yaml basename. A timestamp _YYYYmmdd_HHMMSS is always appended."
        ),
    )
    args, _unknown = parser.parse_known_args()

    model_cfg, backbone_type, data_cfg, training_args, applied_overrides = parse_yaml(
        args.config, overrides=args.override
    )

    base_tag = args.tag or os.path.splitext(os.path.basename(args.config))[0]
    config_tag = base_tag
    training_args.output_dir = os.path.join(training_args.output_dir, config_tag)
    training_args.logging_dir = training_args.output_dir
    os.makedirs(training_args.output_dir, exist_ok=True)

    if training_args.local_rank in (-1, 0):
        with open(os.path.join(training_args.output_dir, "resolved_config.json"), "w") as f:
            dump = {
                "model": asdict(model_cfg),
                "backbone_type": backbone_type,
                "data": asdict(data_cfg),
                "training": {k: v for k, v in asdict(training_args).items() if k not in {"local_rank", "_n_gpu"}},
                "_meta": {
                    "config_path": os.path.abspath(args.config),
                    "tag": base_tag,
                    "overrides": [f"{k}={v!r}" for k, v in applied_overrides],
                },
            }
            json.dump(dump, f, indent=2)
        if applied_overrides:
            print(f"[hpsv3_genrm] applied {len(applied_overrides)} override(s):")
            for k, v in applied_overrides:
                print(f"  {k} = {v!r}")
        print(f"[hpsv3_genrm] output_dir = {training_args.output_dir}")

    train_ds = PairwiseImageDataset(
        data_cfg.train_json_list,
        confidence_threshold=data_cfg.confidence_threshold,
        image_size=data_cfg.image_size,
    )
    eval_dict = build_eval_datasets(data_cfg) if data_cfg.test_json_list else None
    collator = PairwiseImageCollator()

    model, trainer = _build_model_and_trainer(
        backbone_type=backbone_type,
        model_cfg=model_cfg,
        training_args=training_args,
        train_ds=train_ds,
        eval_dict=eval_dict,
        collator=collator,
    )

    if training_args.local_rank in (-1, 0):
        print(f"[hpsv3_genrm] backbone={backbone_type} train samples: {len(train_ds)}")
        if eval_dict:
            for k, v in eval_dict.items():
                print(f"[hpsv3_genrm] eval `{k}`: {len(v)}")
        n_total = sum(p.numel() for p in model.parameters())
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"[hpsv3_genrm] params: {n_train/1e6:.2f}M trainable / {n_total/1e6:.2f}M total")

    trainer.train(training_args.resume_from_checkpoint)

    if training_args.local_rank in (-1, 0):
        out_dir = training_args.output_dir
        torch.save(
            {k: v for k, v in model.state_dict().items() if _keep_trainable_key(k, backbone_type, model_cfg)},
            os.path.join(out_dir, "trainable_state_dict.pt"),
        )
        if training_args.save_full_model:
            torch.save(model.state_dict(), os.path.join(out_dir, "full_state_dict.pt"))


if __name__ == "__main__":
    main()
