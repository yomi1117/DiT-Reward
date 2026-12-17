"""Portable image-and-prompt scoring with a fully checked DiT-Reward checkpoint."""
from __future__ import annotations

import argparse
from dataclasses import fields
import hashlib
import json
from pathlib import Path
from typing import Sequence

import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file
from torchvision import transforms


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_weight_index(directory):
    root = Path(directory)
    index = json.loads((root / "model.safetensors.index.json").read_text())
    mapping = index["weight_map"]
    if not mapping or not all(isinstance(k, str) and isinstance(v, str) for k, v in mapping.items()):
        raise ValueError("Invalid weight index")
    for filename in set(mapping.values()):
        if Path(filename).name != filename or not filename.endswith(".safetensors"):
            raise ValueError("Invalid shard filename")
        if not (root / filename).is_file() or (root / filename).is_symlink():
            raise ValueError("Missing or unsafe weight shard")
    return index


def check_checkpoint_schema(model, directory, index):
    expected = model.state_dict()
    mapping = index["weight_map"]
    if set(expected) != set(mapping):
        raise ValueError(f"Checkpoint keys differ: missing={len(set(expected)-set(mapping))}, unexpected={len(set(mapping)-set(expected))}")
    seen = set()
    for filename in sorted(set(mapping.values())):
        with safe_open(str(Path(directory) / filename), framework="pt", device="cpu") as handle:
            keys = set(handle.keys())
            if keys != {key for key, value in mapping.items() if value == filename}:
                raise ValueError("Shard contents differ from the index")
            for name in keys:
                if name in seen or list(handle.get_slice(name).get_shape()) != list(expected[name].shape):
                    raise ValueError("Duplicate tensor or checkpoint shape mismatch")
                seen.add(name)
    return {name: value.dtype for name, value in expected.items()}


def materialize_checkpoint(model, directory, index, dtype_map):
    from accelerate.utils import set_module_tensor_to_device
    for filename in sorted(set(index["weight_map"].values())):
        state = load_file(str(Path(directory) / filename), device="cpu")
        for name, value in state.items():
            if value.is_floating_point() and not torch.isfinite(value).all():
                raise ValueError("Checkpoint contains a non-finite tensor")
            set_module_tensor_to_device(model, name, "cpu", value=value, dtype=dtype_map[name])
        del state
    if any(value.is_meta for value in model.state_dict().values()):
        raise ValueError("Checkpoint did not materialize every parameter/buffer")


class DiTReward:
    """One frozen scorer per process; instances are not thread-safe (feature hooks)."""

    def __init__(self, directory, *, backbone_path=None, device="cuda", verify_hashes=False):
        root = Path(directory).resolve()
        self.config = json.loads((root / "config.json").read_text())
        self.device = torch.device(device)
        raw = dict(self.config["model_parameters"])
        if self.config["architecture"] == "sd3":
            from .sd3_reward_model import GenRMConfig, GenerativeBackboneRewardModel
            if backbone_path is None:
                from huggingface_hub import snapshot_download
                backbone_path = snapshot_download(
                    self.config["base_model"],
                    allow_patterns=["text_encoder/*", "text_encoder_2/*", "text_encoder_3/*", "tokenizer/*", "tokenizer_2/*", "tokenizer_3/*"],
                )
            raw["pretrained_path"] = str(Path(backbone_path).resolve())
            raw["component_path"] = str(root / "components")
            model_class, config_class = GenerativeBackboneRewardModel, GenRMConfig
        elif self.config["architecture"] == "qwenimage":
            from .qwen_reward_model import QwenImageRMConfig, QwenImageRewardModel
            raw["pretrained_path"] = str(root / "components")
            model_class, config_class = QwenImageRewardModel, QwenImageRMConfig
        else:
            raise ValueError("Unsupported architecture")
        valid = {field.name for field in fields(config_class)}
        if set(raw) - valid:
            raise ValueError("Unknown inference configuration field")
        raw.update(freeze_vae=True, freeze_text_encoders=True, freeze_backbone=True)
        self.model = model_class(config_class(**raw))
        if self.config["architecture"] == "sd3" and self.model._text_bundle is None:
            raise RuntimeError("Text encoders failed to load; vision-only fallback is not permitted")
        if self.config["architecture"] == "qwenimage" and (self.model._text_encoder is None or self.model.tokenizer is None):
            raise RuntimeError("Qwen text conditioning failed to load")
        index = read_weight_index(root)
        if verify_hashes:
            expected = json.loads((root / "manifest_sha256.json").read_text())
            for filename in set(index["weight_map"].values()):
                if sha256_file(root / filename) != expected[filename]:
                    raise ValueError("Weight shard SHA-256 mismatch")
        dtype_map = check_checkpoint_schema(self.model, root, index)
        materialize_checkpoint(self.model, root, index, dtype_map)
        self.model.requires_grad_(False).eval().to(self.device)
        self.transform = transforms.Compose([
            transforms.Resize(self.config["image_size"], interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(self.config["image_size"]),
            transforms.ToTensor(),
            transforms.Normalize([0.5] * 3, [0.5] * 3),
        ])

    @classmethod
    def from_pretrained(cls, repo_id, *, revision=None, **kwargs):
        from huggingface_hub import snapshot_download
        directory = snapshot_download(repo_id, revision=revision)
        return cls(directory, **kwargs)

    @torch.inference_mode()
    def score(self, images: Sequence, prompts: Sequence[str], *, batch_size=1):
        if len(images) != len(prompts) or not images or batch_size < 1:
            raise ValueError("Require equal, nonempty image/prompt lists and a positive batch size")
        results = []
        for start in range(0, len(images), batch_size):
            tensors = []
            for image in images[start:start + batch_size]:
                if isinstance(image, Image.Image):
                    tensors.append(self.transform(image.convert("RGB")))
                else:
                    with Image.open(image) as handle:
                        tensors.append(self.transform(handle.convert("RGB")))
            pixels = torch.stack(tensors).to(self.device)
            scores = self.model(pixels, list(prompts[start:start + batch_size])).squeeze(-1).float()
            if scores.ndim != 1 or not torch.isfinite(scores).all():
                raise RuntimeError("Invalid/non-finite reward scores")
            results.extend(scores.cpu().tolist())
        return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-dir", default=".")
    parser.add_argument("--backbone", help="Optional local SD3.5 directory containing frozen text encoders/tokenizers")
    parser.add_argument("--image", nargs="+")
    parser.add_argument("--prompt", nargs="+")
    parser.add_argument("--input-jsonl", help="Records with image and prompt fields")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--verify-hashes", action="store_true")
    args = parser.parse_args()
    if args.input_jsonl:
        if args.image or args.prompt:
            parser.error("Use either JSONL or image/prompt arguments")
        records = [json.loads(line) for line in Path(args.input_jsonl).read_text().splitlines() if line.strip()]
        images, prompts = [record["image"] for record in records], [record["prompt"] for record in records]
    else:
        images, prompts = args.image, args.prompt
    if not images or not prompts or len(images) != len(prompts) or args.batch_size < 1:
        parser.error("Provide one prompt per image and a positive batch size")
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    scorer = DiTReward(args.repo_dir, backbone_path=args.backbone, device=args.device, verify_hashes=args.verify_hashes)
    scores = scorer.score(images, prompts, batch_size=args.batch_size)
    print(json.dumps({"scores": scores, "seed": args.seed, "batch_size": args.batch_size, "noise_sigma": scorer.config["model_parameters"]["noise_sigma"]}, allow_nan=False))


if __name__ == "__main__":
    main()
