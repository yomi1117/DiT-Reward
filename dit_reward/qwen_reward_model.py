"""Generative-backbone Bradley-Terry reward model (Qwen-Image).

This mirrors the SD3.5 implementation in ``reward_model.py`` (same pooling +
reward-head design, same BT trainer API) but swaps the backbone to the
Qwen-Image DiT (``QwenImageTransformer2DModel``).

Design summary (identical idea to the SD3 version):
    1. VAE encodes clean image -> latent z0 (frozen by default).
       Qwen-Image uses a 3D causal VAE (``AutoencoderKLQwenImage``), so the
       image is given a singleton frame dim and the latent is normalised with
       the VAE's per-channel ``latents_mean`` / ``latents_std``.
    2. Add small Gaussian noise via a FlowMatch convention at a small sigma:
           z_t = (1 - sigma) * z0 + sigma * noise.
    3. Pack the latent into 2x2 patches (Qwen-Image packs 16-ch latents into
       64-ch tokens) and run the DiT dual-stream blocks. The block returns
       ``(encoder_hidden_states, hidden_states)`` -> we capture the IMAGE side
       (``hidden_states``, the second element) of selected blocks via hooks.
    4. Mean-pool the captured image tokens (concat across selected layers) and
       feed into the SAME MLP head as the SD3 reward model -> scalar reward.
    5. Pairwise Bradley-Terry loss is applied in the trainer.

Key Qwen-Image specifics vs SD3:
    * timestep fed to the transformer is ``sigma`` (in [0, 1]); the DiT scales
      it internally by 1000 (the pipeline passes ``t / 1000``).
    * text encoder is ``Qwen2_5_VLForConditionalGeneration`` with the official
      prompt template; we use the last hidden state with the template prefix
      dropped, plus an attention mask -> (prompt_embeds, prompt_embeds_mask).
    * the DiT needs ``img_shapes`` (packed grid) for 3D RoPE.

Config-controlled freezing / LoRA (same knobs as the SD3 config):
    freeze_vae, freeze_text_encoders, freeze_backbone,
    trainable_block_indices (partial unfreeze when freeze_backbone=True),
    backbone_lora (+ lora_r, lora_alpha, lora_dropout, lora_target_modules).
"""

from __future__ import annotations

import os
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


# -----------------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------------
@dataclass
class QwenImageRMConfig:
    # selector used by train.py to route here.
    backbone_type: str = "qwenimage"

    pretrained_path: str = ""

    # which transformer block outputs to use for reward features.
    # Qwen-Image DiT has 60 blocks (0..59). Mid/late layers tend to encode
    # high-level semantics best for reward modeling.
    feature_block_indices: Sequence[int] = (29, 44, 59)

    # noise level applied to clean latents (FlowMatch convention):
    #   z_t = (1 - sigma) * z0 + sigma * noise, with sigma in (0, 1).
    # Use a SMALL sigma so the backbone sees a near-clean latent.
    noise_sigma: float = 0.005
    # timestep fed to the transformer. Qwen-Image expects t in [0, 1] (the
    # pipeline passes `t / 1000`), so by convention t = sigma. If set, this
    # overrides sigma for the timestep only (noise still uses noise_sigma).
    fixed_timestep: Optional[float] = None  # if None: t = sigma

    # head (identical to SD3 reward head)
    head_hidden_dim: int = 1536
    head_dropout: float = 0.1
    output_dim: int = 1  # scalar reward

    # freezing / lora
    freeze_vae: bool = True
    freeze_text_encoders: bool = True
    freeze_backbone: bool = True  # if True, backbone params requires_grad=False
    trainable_block_indices: Optional[List[int]] = None  # partial unfreeze

    backbone_lora: bool = False
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: Optional[List[str]] = field(
        default_factory=lambda: [
            "to_q", "to_k", "to_v", "to_out.0",
            "add_q_proj", "add_k_proj", "add_v_proj", "to_add_out",
        ]
    )

    # whether to use real text conditioning (slower but stronger). If False,
    # zero prompt embeddings are used -> reward is purely vision-driven.
    use_text_conditioning: bool = True
    # cap text length (Qwen tokenizer). The pipeline default is 1024.
    max_text_tokens: int = 512

    # When True, the text-side hidden states from the same DiT blocks used for
    # image features are also pooled (last valid token per layer) and
    # concatenated with the image features before the rm_head.  Each stream is
    # independently LayerNorm-ed before concat to equalise amplitude.
    # Default False: behaviour is identical to the original image-only model,
    # so all existing configs and launch commands continue to work unchanged.
    use_text_hidden_in_rm_head: bool = False

    # dtype for backbone forward.
    backbone_dtype: str = "bfloat16"

    # When True, the (large ~8B) Qwen text encoder is moved to CPU after
    # encoding prompts and brought back to GPU on the next call. This saves a
    # lot of GPU memory when the reward model shares a card with a big trainer.
    offload_text_encoders: bool = False


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def _resolve_dtype(name: str) -> torch.dtype:
    return {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }[name]


# Official Qwen-Image prompt template (from QwenImagePipeline).
_PROMPT_TEMPLATE = (
    "<|im_start|>system\nDescribe the image by detailing the color, shape, size, "
    "texture, quantity, text, spatial relationships of the objects and background:"
    "<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
)
_PROMPT_TEMPLATE_START_IDX = 34


# -----------------------------------------------------------------------------
# Model
# -----------------------------------------------------------------------------
class QwenImageRewardModel(nn.Module):
    """Reward model using the (frozen-by-default) Qwen-Image DiT backbone.

    Forward signature matches the SD3 / Z-Image reward models:
        forward(pixel_values, prompts) -> Tensor[B, output_dim]
    """

    def __init__(self, cfg: QwenImageRMConfig):
        super().__init__()
        self.cfg = cfg
        self._captured: List = []
        self._captured_txt: List = []  # text-side hook results (only used when use_text_hidden_in_rm_head)
        self._txt_valid_lengths: Optional[torch.Tensor] = None  # set each forward pass

        dtype = _resolve_dtype(cfg.backbone_dtype)

        try:
            from diffusers import AutoencoderKLQwenImage, QwenImageTransformer2DModel
        except Exception as e:  # noqa: BLE001
            raise ImportError(
                "Qwen-Image requires diffusers>=0.34 with QwenImageTransformer2DModel / "
                "AutoencoderKLQwenImage. Please upgrade: "
                "pip install -U diffusers"
            ) from e

        root = cfg.pretrained_path
        from .component_loader import load_diffusers_component
        self.vae = load_diffusers_component(AutoencoderKLQwenImage, os.path.join(root, "vae"), dtype)
        self.transformer = load_diffusers_component(QwenImageTransformer2DModel, os.path.join(root, "transformer"), dtype)

        # text encoder (Qwen2.5-VL) + tokenizer. Stored as plain attrs so they
        # stay frozen and don't pollute the trainable state_dict.
        self.tokenizer = None
        self._text_encoder = None
        if cfg.use_text_conditioning:
            self._load_text_encoder(root, dtype)

        # ---- freeze ----
        self._apply_freezing()

        # ---- optional LoRA on backbone ----
        if cfg.backbone_lora:
            self._inject_lora()

        # ---- hook intermediate features ----
        self._register_hooks(cfg.feature_block_indices)

        # DiT hidden size = num_attention_heads * attention_head_dim (3072).
        hidden_size = (
            self.transformer.config.num_attention_heads
            * self.transformer.config.attention_head_dim
        )
        n_streams = 2 if cfg.use_text_hidden_in_rm_head else 1
        feat_dim = hidden_size * len(cfg.feature_block_indices) * n_streams

        # Per-stream LayerNorm (no learnable affine) to equalise amplitude
        # before concat.  When use_text_hidden_in_rm_head=False only
        # img_norm is used (replaces the old single global LayerNorm).
        img_feat_dim = hidden_size * len(cfg.feature_block_indices)
        self.img_norm = nn.LayerNorm(img_feat_dim, elementwise_affine=True).to(torch.float32)
        if cfg.use_text_hidden_in_rm_head:
            self.txt_norm = nn.LayerNorm(img_feat_dim, elementwise_affine=False)

        # ---- reward head ----
        # LayerNorm before the first linear normalises the pooled backbone
        # features to unit scale.  Qwen-Image's 20B residual stream has an
        # inherently large amplitude (~O(1000) RMS per element) that causes
        # gradient norms of 1e7+, which gradient clipping then reduces to an
        # update of essentially zero.  The LayerNorm (no learnable affine
        # params so it stays neutral at init) brings the input to O(1) scale
        # and restores proper gradient flow.
        self.rm_head = nn.Sequential(
            nn.Linear(feat_dim, cfg.head_hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.head_dropout),
            nn.Linear(cfg.head_hidden_dim, cfg.head_hidden_dim // 4),
            nn.GELU(),
            nn.Linear(cfg.head_hidden_dim // 4, cfg.output_dim),
        )
        # head always trains in fp32 for numerical stability (same as HPSv3).
        self.rm_head.to(torch.float32)

    # -- public ---------------------------------------------------------
    @property
    def device(self) -> torch.device:
        return next(self.transformer.parameters()).device

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    # -- HF Trainer compatibility shims ---------------------------------
    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        if hasattr(self.transformer, "gradient_checkpointing_enable"):
            try:
                self.transformer.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs=gradient_checkpointing_kwargs
                )
            except TypeError:
                self.transformer.gradient_checkpointing_enable()
        if hasattr(self.vae, "gradient_checkpointing_enable") and any(
            p.requires_grad for p in self.vae.parameters()
        ):
            try:
                self.vae.gradient_checkpointing_enable()
            except Exception:
                pass

    def gradient_checkpointing_disable(self):
        if hasattr(self.transformer, "gradient_checkpointing_disable"):
            self.transformer.gradient_checkpointing_disable()
        if hasattr(self.vae, "gradient_checkpointing_disable"):
            try:
                self.vae.gradient_checkpointing_disable()
            except Exception:
                pass

    @property
    def is_gradient_checkpointing(self):
        return getattr(self.transformer, "is_gradient_checkpointing", False)

    # -- internals ------------------------------------------------------
    def _load_text_encoder(self, root: str, dtype):
        from transformers import AutoTokenizer, Qwen2_5_VLForConditionalGeneration

        self.tokenizer = AutoTokenizer.from_pretrained(
            os.path.join(root, "tokenizer")
        )
        from .component_loader import load_qwen_text_component
        self._text_encoder = load_qwen_text_component(Qwen2_5_VLForConditionalGeneration, os.path.join(root, "text_encoder"), dtype)

    def _apply_freezing(self):
        cfg = self.cfg
        if cfg.freeze_vae:
            for p in self.vae.parameters():
                p.requires_grad = False
            self.vae.eval()

        if cfg.freeze_text_encoders and self._text_encoder is not None:
            for p in self._text_encoder.parameters():
                p.requires_grad = False
            self._text_encoder.eval()

        if cfg.freeze_backbone:
            for p in self.transformer.parameters():
                p.requires_grad = False
            # optional partial unfreeze of selected blocks
            if cfg.trainable_block_indices:
                for i in cfg.trainable_block_indices:
                    for p in self.transformer.transformer_blocks[i].parameters():
                        p.requires_grad = True

    def _inject_lora(self):
        cfg = self.cfg
        from peft import LoraConfig, get_peft_model

        lora_cfg = LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            bias="none",
            target_modules=cfg.lora_target_modules,
        )
        self.transformer = get_peft_model(self.transformer, lora_cfg)

    def _register_hooks(self, indices: Sequence[int]):
        # Each QwenImageTransformerBlock returns
        #   (encoder_hidden_states, hidden_states)
        # We always capture the IMAGE-side (output[1]).
        # When use_text_hidden_in_rm_head=True we also capture the TEXT-side
        # (output[0]) into a separate list for independent pooling + norm.
        if hasattr(self.transformer, "transformer_blocks"):
            blocks = self.transformer.transformer_blocks
        else:
            # peft-wrapped: reach into the base model.
            blocks = self.transformer.base_model.model.transformer_blocks
        wanted = sorted(set(indices))

        def make_hook(slot: int):
            def hook(module, inputs, output):
                if isinstance(output, tuple) and len(output) == 2:
                    txt_hs, img_hs = output[0], output[1]
                else:
                    txt_hs, img_hs = None, output
                self._captured.append((slot, img_hs))
                if self.cfg.use_text_hidden_in_rm_head and txt_hs is not None:
                    self._captured_txt.append((slot, txt_hs))
            return hook

        self._hook_handles = []
        for slot, idx in enumerate(wanted):
            h = blocks[idx].register_forward_hook(make_hook(slot))
            self._hook_handles.append(h)

    @staticmethod
    def _apply_norm(norm: nn.LayerNorm, feat: torch.Tensor) -> torch.Tensor:
        """Run LayerNorm in fp32.

        DeepSpeed ZeRO + bf16 keeps a bf16 copy of trainable γ/β for the
        forward. ``F.layer_norm`` requires input and weight to share dtype,
        so we cast both sides to fp32 here. ``.float()`` is a view: grads
        still flow back to the original parameters.
        """
        x = feat.to(torch.float32)
        weight = norm.weight.float() if norm.weight is not None else None
        bias = norm.bias.float() if norm.bias is not None else None
        return F.layer_norm(x, norm.normalized_shape, weight, bias, norm.eps)

    # -- latent packing (mirrors QwenImagePipeline._pack_latents) --------
    @staticmethod
    def _pack_latents(latents, batch_size, num_channels_latents, height, width):
        latents = latents.view(
            batch_size, num_channels_latents, height // 2, 2, width // 2, 2
        )
        latents = latents.permute(0, 2, 4, 1, 3, 5)
        latents = latents.reshape(
            batch_size, (height // 2) * (width // 2), num_channels_latents * 4
        )
        return latents

    @torch.no_grad()
    def _encode_vae_latents(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Image [B,3,H,W] in [-1,1] -> normalised latent [B, z, H', W']."""
        # 3D VAE expects a frame dim: [B, 3, F=1, H, W].
        image = pixel_values.to(device=self.device, dtype=self.vae.dtype)
        image = image.unsqueeze(2)
        latent = self.vae.encode(image).latent_dist.sample()  # [B, z, 1, H', W']

        z_dim = self.vae.config.z_dim
        mean = (
            torch.tensor(self.vae.config.latents_mean)
            .view(1, z_dim, 1, 1, 1)
            .to(latent.device, latent.dtype)
        )
        inv_std = (
            1.0
            / torch.tensor(self.vae.config.latents_std)
            .view(1, z_dim, 1, 1, 1)
            .to(latent.device, latent.dtype)
        )
        latent = (latent - mean) * inv_std
        return latent[:, :, 0]  # drop frame dim -> [B, z, H', W']

    # -- text conditioning ----------------------------------------------
    @torch.no_grad()
    def _zero_prompt_embeds(self, batch_size: int, device, dtype):
        """Zero prompt embeddings -> vision-only reward fallback."""
        joint_dim = self.transformer.config.joint_attention_dim
        prompt_embeds = torch.zeros(batch_size, 1, joint_dim, device=device, dtype=dtype)
        prompt_embeds_mask = torch.ones(batch_size, 1, device=device, dtype=torch.long)
        return prompt_embeds, prompt_embeds_mask

    @torch.no_grad()
    def _encode_prompts(self, prompts: List[str], device, dtype):
        cfg = self.cfg
        if (not cfg.use_text_conditioning) or self._text_encoder is None:
            return self._zero_prompt_embeds(len(prompts), device, dtype)

        if next(self._text_encoder.parameters()).device != device:
            self._text_encoder.to(device)

        txt = [_PROMPT_TEMPLATE.format(p) for p in prompts]
        drop_idx = _PROMPT_TEMPLATE_START_IDX
        toks = self.tokenizer(
            txt,
            max_length=cfg.max_text_tokens + drop_idx,
            padding=True,
            truncation=True,
            return_tensors="pt",
        ).to(device)

        out = self._text_encoder(
            input_ids=toks.input_ids,
            attention_mask=toks.attention_mask,
            output_hidden_states=True,
        )
        hidden = out.hidden_states[-1]  # [B, L, 3584]

        # drop the template prefix per-sample, then right-pad to a common len.
        bool_mask = toks.attention_mask.bool()
        valid_lengths = bool_mask.sum(dim=1)
        selected = hidden[bool_mask]
        split = torch.split(selected, valid_lengths.tolist(), dim=0)
        split = [e[drop_idx:] for e in split]

        max_len = max(e.size(0) for e in split)
        prompt_embeds = torch.stack(
            [torch.cat([u, u.new_zeros(max_len - u.size(0), u.size(1))]) for u in split]
        ).to(dtype=dtype, device=device)
        prompt_embeds_mask = torch.stack(
            [
                torch.cat(
                    [
                        torch.ones(u.size(0), dtype=torch.long, device=device),
                        torch.zeros(max_len - u.size(0), dtype=torch.long, device=device),
                    ]
                )
                for u in split
            ]
        )

        if cfg.offload_text_encoders:
            self._text_encoder.to("cpu")
            torch.cuda.empty_cache()

        return prompt_embeds, prompt_embeds_mask

    # -- main forward ---------------------------------------------------
    def forward(
        self,
        pixel_values: torch.Tensor,  # [B,3,H,W] in [-1, 1]
        prompts: List[str],
    ) -> torch.Tensor:
        cfg = self.cfg
        dtype = _resolve_dtype(cfg.backbone_dtype)
        device = self.device

        # 1) encode image -> normalised latent [B, z, H', W']
        ctx = torch.no_grad() if cfg.freeze_vae else nullcontext()
        with ctx:
            latents = self._encode_vae_latents(pixel_values).to(dtype)

        b, z, hl, wl = latents.shape

        # 2) add small flow-matching noise on the [B, 1, z, H', W'] layout
        latents_5d = latents.unsqueeze(1)  # [B, 1, z, H', W']
        noise = torch.randn_like(latents_5d)
        sigma = float(cfg.noise_sigma)
        noisy = (1.0 - sigma) * latents_5d + sigma * noise

        # 3) pack 2x2 patches -> [B, (H'/2)*(W'/2), z*4]
        packed = self._pack_latents(noisy, b, z, hl, wl)

        # 4) timestep: Qwen-Image expects t in [0,1] (pipeline passes t/1000),
        #    so by convention t = sigma.
        t_val = sigma if cfg.fixed_timestep is None else float(cfg.fixed_timestep)
        timesteps = torch.full((b,), t_val, device=device, dtype=dtype)

        # img_shapes: packed grid (frame=1, H'/2, W'/2) per sample for 3D RoPE.
        img_shapes = [[(1, hl // 2, wl // 2)]] * b

        # 5) text cond
        prompt_embeds, prompt_embeds_mask = self._encode_prompts(prompts, device, dtype)
        # stash valid lengths for text-side pooling inside the forward hooks
        if self.cfg.use_text_hidden_in_rm_head:
            self._txt_valid_lengths = prompt_embeds_mask.sum(dim=1).long()  # [B]

        # 6) backbone forward, capturing intermediate features via hooks
        self._captured.clear()
        self._captured_txt.clear()
        import inspect
        compatible_kwargs = {}
        if "txt_seq_lens" in inspect.signature(self.transformer.forward).parameters:
            compatible_kwargs["txt_seq_lens"] = prompt_embeds_mask.sum(dim=1).tolist()
        _ = self.transformer(
            hidden_states=packed,
            encoder_hidden_states=prompt_embeds,
            encoder_hidden_states_mask=prompt_embeds_mask,
            timestep=timesteps,
            img_shapes=img_shapes,
            **compatible_kwargs,
            return_dict=False,
        )

        if not self._captured:
            raise RuntimeError("No intermediate features captured. Check hooks.")

        # sort by slot to keep deterministic order; mean-pool image tokens.
        captured = sorted(self._captured, key=lambda x: x[0])
        img_pooled = [hs.mean(dim=1) for _, hs in captured]          # each [B, C]
        img_feat = torch.cat(img_pooled, dim=-1)                      # [B, C*L]
        head_dtype = next(self.rm_head.parameters()).dtype
        img_feat = self._apply_norm(self.img_norm, img_feat).to(head_dtype)

        if self.cfg.use_text_hidden_in_rm_head:
            captured_txt = sorted(self._captured_txt, key=lambda x: x[0])
            valid_lens = self._txt_valid_lengths  # [B]
            # last valid token per layer: hs[b, valid_lens[b]-1, :]
            txt_pooled = []
            for _, hs in captured_txt:
                # clamp to avoid index errors when valid_len == 0 (empty prompt)
                idx = (valid_lens - 1).clamp(min=0)          # [B]
                last = hs[torch.arange(hs.size(0), device=hs.device), idx]  # [B, C]
                txt_pooled.append(last)
            txt_feat = torch.cat(txt_pooled, dim=-1)                  # [B, C*L]
            txt_feat = self._apply_norm(self.txt_norm, txt_feat).to(head_dtype)
            feats = torch.cat([img_feat, txt_feat], dim=-1)           # [B, C*L*2]
        else:
            feats = img_feat

        # 7) reward head
        reward = self.rm_head(feats)

        return reward
