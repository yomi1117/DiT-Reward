"""Generative-backbone Bradley-Terry reward model (SD3.5-Medium).

Design summary:
    1. VAE encodes clean image -> latent z0    (frozen by default)
    2. Add small Gaussian noise via FlowMatch schedule at a small t -> z_t
    3. SD3 MMDiT backbone forward(z_t, t, prompt_embeds, pooled_projections);
       capture intermediate `hidden_states` (image-side tokens) of one or more
       transformer blocks via forward hooks.
    4. Mean-pool the captured tokens (concat across selected layers) and feed
       into a small MLP head -> scalar reward.
    5. Pairwise Bradley-Terry loss is applied in the trainer.

The backbone is loaded with diffusers (`SD3Transformer2DModel`,
`AutoencoderKL`) and the text-encoders/tokenizers are kept untouched in the
pipeline-level wrapper to avoid duplicating logic. Only the parts required
for inference (VAE.encode, transformer.forward up to a chosen depth, text
embeddings) are used.

Config-controlled freezing / LoRA:
    freeze_vae: bool
    freeze_text_encoders: bool
    freeze_backbone: bool
    backbone_lora: bool (+ lora_r, lora_alpha, lora_dropout, lora_target_modules)
    trainable_block_indices: optional list[int] when backbone_lora=False and
        freeze_backbone=True, only unfreeze these block indices.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# -----------------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------------
@dataclass
class GenRMConfig:
    # selector used by train.py to route to SD3 or Z-Image implementation.
    # keep default as sd3 for backward compatibility.
    backbone_type: str = "sd3"

    pretrained_path: str = "pretrained/sd35-medium"

    # which transformer block outputs to use for reward features
    # SD3.5-Medium has 24 blocks (0..23). Mid/late layers tend to encode
    # high-level semantics best for reward modeling.
    feature_block_indices: Sequence[int] = (11, 17, 23)

    # noise level applied to clean latents. SD3 uses FlowMatchEuler:
    # z_t = (1 - sigma) * z0 + sigma * noise, with sigma in (0,1).
    # We use a SMALL sigma so the backbone sees a near-clean latent.
    noise_sigma: float = 0.05
    # corresponding timestep fed to the transformer (FlowMatchEuler treats
    # timesteps in [0, 1000]; t = sigma * 1000 by convention).
    fixed_timestep: Optional[float] = None  # if None: sigma * 1000

    # head
    head_hidden_dim: int = 1024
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
        default_factory=lambda: ["to_q", "to_k", "to_v", "to_out.0"]
    )

    # whether to use real text conditioning (slower but stronger).
    # If False, will use cached "empty prompt" embeddings ->reward is
    # purely vision-driven (still valid, just weaker text alignment signal).
    use_text_conditioning: bool = True
    # cap T5 token length for speed. SD3 default is 256/77.
    max_t5_tokens: int = 154
    max_clip_tokens: int = 77

    # Z-Image text length (Qwen-based text encoder hidden states)
    max_text_tokens: int = 256

    # When True, the text-side hidden states from the same JointTransformerBlocks
    # used for image features are also pooled (last token, fixed-length SD3
    # encoder_hidden_states has no padding) and concatenated with the image
    # features before the rm_head.  Each stream gets its own LayerNorm before
    # concat to equalise amplitude.
    # Default False: behaviour is identical to the original image-only model.
    use_text_hidden_in_rm_head: bool = False

    # dtype for backbone forward. Trainer args still control the rest.
    backbone_dtype: str = "bfloat16"

    # When True, text encoders are moved to CPU after encoding prompts and
    # brought back to GPU on the next call.  This saves ~10 GB of GPU memory
    # (T5-XXL ~9.4 GB + CLIP ~0.9 GB) at the cost of a small latency increase
    # per scoring call.  Essential when the reward model shares GPU with a
    # large training model (e.g. FLUX 12B + FlowReward 9.3B on the same card).
    offload_text_encoders: bool = False

    # Z-Image latent temporal frames (keep 1 for image reward modeling)
    zimage_frames: int = 1


# -----------------------------------------------------------------------------
# Loader helpers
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


def load_sd3_components(cfg: GenRMConfig):
    """Load just (vae, transformer, scheduler) from a local SD3.5 dir.

    We deliberately avoid `StableDiffusion3Pipeline.from_pretrained` because
    on diffusers 0.33.x it forwards an `offload_state_dict` kwarg into
    `T5EncoderModel.__init__`, which newer transformers reject. Loading the
    two sub-modules we actually need is also faster and saves several GB of
    GPU memory.
    """
    import os
    from diffusers import AutoencoderKL, SD3Transformer2DModel
    from diffusers.schedulers import FlowMatchEulerDiscreteScheduler

    dtype = _resolve_dtype(cfg.backbone_dtype)
    root = cfg.pretrained_path
    vae = AutoencoderKL.from_pretrained(os.path.join(root, "vae"), torch_dtype=dtype)
    transformer = SD3Transformer2DModel.from_pretrained(
        os.path.join(root, "transformer"), torch_dtype=dtype
    )
    try:
        scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
            os.path.join(root, "scheduler")
        )
    except Exception:
        scheduler = None  # we don't actually need it for reward forward

    # Optionally load text encoders (lazy + manual to avoid the diffusers
    # pipeline-loading bug). Disabled by default; turn on with use_text_conditioning.
    text_bundle = None
    if cfg.use_text_conditioning:
        text_bundle = _try_load_text_encoders(root, dtype)

    return {
        "vae": vae,
        "transformer": transformer,
        "scheduler": scheduler,
        "text_bundle": text_bundle,  # None or dict
    }


def _try_load_text_encoders(root: str, dtype):
    """Best-effort manual loading of CLIP-L + CLIP-G + T5 used by SD3.

    Returns a dict or None on failure (in which case the model falls back to
    zero/empty prompt embeddings — vision-only reward).
    """
    import os
    try:
        from transformers import (
            CLIPTextModelWithProjection,
            CLIPTokenizer,
            T5EncoderModel,
            T5TokenizerFast,
        )
        bundle = {
            "tokenizer": CLIPTokenizer.from_pretrained(os.path.join(root, "tokenizer")),
            "tokenizer_2": CLIPTokenizer.from_pretrained(os.path.join(root, "tokenizer_2")),
            "tokenizer_3": T5TokenizerFast.from_pretrained(os.path.join(root, "tokenizer_3")),
            "text_encoder": CLIPTextModelWithProjection.from_pretrained(
                os.path.join(root, "text_encoder"), torch_dtype=dtype),
            "text_encoder_2": CLIPTextModelWithProjection.from_pretrained(
                os.path.join(root, "text_encoder_2"), torch_dtype=dtype),
            "text_encoder_3": T5EncoderModel.from_pretrained(
                os.path.join(root, "text_encoder_3"), torch_dtype=dtype),
        }
        return bundle
    except Exception as e:  # noqa: BLE001
        print(f"[hpsv3_genrm] text encoders not loaded ({e}); "
              f"falling back to zero prompt embeddings.")
        return None


# -----------------------------------------------------------------------------
# Model
# -----------------------------------------------------------------------------
class GenerativeBackboneRewardModel(nn.Module):
    """Reward model using a (frozen-by-default) generative backbone.

    Forward signature is intentionally simple:
        forward(pixel_values, prompts) -> Tensor[B, output_dim]
    """

    def __init__(self, cfg: GenRMConfig):
        super().__init__()
        self.cfg = cfg

        comps = load_sd3_components(cfg)
        self.vae = comps["vae"]
        self.transformer = comps["transformer"]
        self.scheduler = comps["scheduler"]
        # text bundle: dict or None. Stored as a plain attr (not nn.Module)
        # so we can keep these encoders frozen and out of state_dict noise.
        self._text_bundle = comps["text_bundle"]

        # ---- freeze ----
        self._apply_freezing()

        # ---- optional LoRA on backbone ----
        if cfg.backbone_lora:
            self._inject_lora()

        # ---- hook intermediate features ----
        self._captured: List[torch.Tensor] = []
        self._captured_txt: List = []  # text-side hook results (only when use_text_hidden_in_rm_head)
        self._register_hooks(cfg.feature_block_indices)

        # infer feature dim. SD3 transformer hidden size = num_attention_heads
        # * attention_head_dim. We read it from the loaded module.
        hidden_size = self.transformer.config.attention_head_dim * self.transformer.config.num_attention_heads
        n_streams = 2 if cfg.use_text_hidden_in_rm_head else 1
        feat_dim = hidden_size * len(cfg.feature_block_indices) * n_streams

        # Per-stream LayerNorm (no learnable affine) to equalise amplitude.
        img_feat_dim = hidden_size * len(cfg.feature_block_indices)
        self.img_norm = nn.LayerNorm(img_feat_dim, elementwise_affine=False)
        if cfg.use_text_hidden_in_rm_head:
            self.txt_norm = nn.LayerNorm(img_feat_dim, elementwise_affine=False)

        # ---- reward head ----
        self.rm_head = nn.Sequential(
            nn.Linear(feat_dim, cfg.head_hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.head_dropout),
            nn.Linear(cfg.head_hidden_dim, cfg.head_hidden_dim // 4),
            nn.GELU(),
            nn.Linear(cfg.head_hidden_dim // 4, cfg.output_dim),
        )
        # head always trains in fp32 for numerical stability (same trick as
        # HPSv3's reward head).
        self.rm_head.to(torch.float32)

    # -- public ---------------------------------------------------------
    @property
    def device(self) -> torch.device:
        return next(self.transformer.parameters()).device

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    # -- HF Trainer compatibility shims --------------------------------
    # The Trainer calls these on the top-level model. We delegate to the
    # diffusers SD3 transformer (the only big module that supports them).
    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        if hasattr(self.transformer, "gradient_checkpointing_enable"):
            try:
                self.transformer.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs=gradient_checkpointing_kwargs
                )
            except TypeError:
                # older diffusers signature without kwargs
                self.transformer.gradient_checkpointing_enable()
        # also enable on VAE if it's trainable (rare)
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
    def _apply_freezing(self):
        cfg = self.cfg
        if cfg.freeze_vae:
            for p in self.vae.parameters():
                p.requires_grad = False
            self.vae.eval()
        if cfg.freeze_text_encoders and self._text_bundle is not None:
            for name in ("text_encoder", "text_encoder_2", "text_encoder_3"):
                te = self._text_bundle.get(name)
                if te is None:
                    continue
                for p in te.parameters():
                    p.requires_grad = False
                te.eval()

        if cfg.freeze_backbone:
            for p in self.transformer.parameters():
                p.requires_grad = False
            # optional partial unfreezeof selected blocks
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
        # PEFT works on nn.Module; wrap the transformer.
        self.transformer = get_peft_model(self.transformer, lora_cfg)

    def _register_hooks(self, indices: Sequence[int]):
        # Each SD3 JointTransformerBlock returns
        #   (encoder_hidden_states, hidden_states)
        # We always capture the IMAGE-side hidden_states (output[1]).
        # When use_text_hidden_in_rm_head=True we also capture the TEXT-side
        # (output[0]) into a separate list for independent pooling + norm.
        blocks = self.transformer.transformer_blocks
        wanted = sorted(set(indices))

        def make_hook(slot: int):
            def hook(module, inputs, output):
                # output = (encoder_hidden_states, hidden_states)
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

    # -- text conditioning ---------------------------------------------
    @torch.no_grad()
    def _zero_prompt_embeds(self, batch_size: int, device, dtype):
        """Return zero-filled prompt embeddings of the shapes SD3 expects.

        SD3 transformer wants:
            encoder_hidden_states: [B, L, joint_attention_dim]    (default 4096)
            pooled_projections:    [B, pooled_projection_dim]     (default 2048)
        Using zeros effectively turns the model into vision-only reward; this
        works as a no-text fallback when text encoders fail to load.
        """
        joint_dim = self.transformer.config.joint_attention_dim
        pooled_dim = self.transformer.config.pooled_projection_dim
        L = self.cfg.max_t5_tokens + self.cfg.max_clip_tokens  # SD3 concats T5 + CLIP
        prompt_embeds = torch.zeros(batch_size, L, joint_dim, device=device, dtype=dtype)
        pooled_embeds = torch.zeros(batch_size, pooled_dim, device=device, dtype=dtype)
        return prompt_embeds, pooled_embeds

    @torch.no_grad()
    def _encode_text_sd3(self, prompts: List[str], device, dtype):
        """Manual SD3 text encoding without diffusers pipeline.

        Mirrors `StableDiffusion3Pipeline.encode_prompt` but only the path we
        need (no negatives, no CFG). Returns (prompt_embeds, pooled_embeds).
        """
        tb = self._text_bundle
        cfg = self.cfg
        # ---- CLIP-L ----
        tok_l = tb["tokenizer"](
            prompts, padding="max_length", max_length=cfg.max_clip_tokens,
            truncation=True, return_tensors="pt"
        ).to(device)
        out_l = tb["text_encoder"](tok_l.input_ids, output_hidden_states=True)
        pooled_l = out_l[0]                          # [B, 768]
        hidden_l = out_l.hidden_states[-2]           # [B, 77, 768]

        # ---- CLIP-G ----
        tok_g = tb["tokenizer_2"](
            prompts, padding="max_length", max_length=cfg.max_clip_tokens,
            truncation=True, return_tensors="pt"
        ).to(device)
        out_g = tb["text_encoder_2"](tok_g.input_ids, output_hidden_states=True)
        pooled_g = out_g[0]                          # [B, 1280]
        hidden_g = out_g.hidden_states[-2]           # [B, 77, 1280]

        # concat CLIP hiddens along channel: [B, 77, 768+1280=2048]
        clip_hidden = torch.cat([hidden_l, hidden_g], dim=-1)
        # pad to joint_attention_dim (4096) on channel axis with zeros
        joint_dim = self.transformer.config.joint_attention_dim
        pad = joint_dim - clip_hidden.shape[-1]
        if pad > 0:
            clip_hidden = torch.nn.functional.pad(clip_hidden, (0, pad))

        # ---- T5 ----
        tok_t5 = tb["tokenizer_3"](
            prompts, padding="max_length", max_length=cfg.max_t5_tokens,
            truncation=True, add_special_tokens=True, return_tensors="pt"
        ).to(device)
        t5_hidden = tb["text_encoder_3"](tok_t5.input_ids)[0]  # [B, T, 4096]

        prompt_embeds = torch.cat([clip_hidden, t5_hidden], dim=1).to(dtype)
        pooled_embeds = torch.cat([pooled_l, pooled_g], dim=-1).to(dtype)  # [B, 2048]
        return prompt_embeds, pooled_embeds

    def _encode_prompts(self, prompts: List[str]):
        cfg = self.cfg
        device = self.device
        dtype = _resolve_dtype(cfg.backbone_dtype)
        if (not cfg.use_text_conditioning) or (self._text_bundle is None):
            return self._zero_prompt_embeds(len(prompts), device, dtype)
        # move text encoders to device on first use
        for name in ("text_encoder", "text_encoder_2", "text_encoder_3"):
            mod = self._text_bundle[name]
            if next(mod.parameters()).device != device:
                mod.to(device)
        result = self._encode_text_sd3(prompts, device, dtype)
        # Offload text encoders to CPU after encoding to free ~10 GB GPU memory.
        # They will be moved back to GPU on the next call (lazy loading).
        if cfg.offload_text_encoders:
            for name in ("text_encoder", "text_encoder_2", "text_encoder_3"):
                self._text_bundle[name].to("cpu")
            torch.cuda.empty_cache()
        return result

    # -- main forward ---------------------------------------------------
    def forward(
        self,
        pixel_values: torch.Tensor,  # [B,3,H,W] in [-1, 1]
        prompts: List[str],
    ) -> torch.Tensor:
        cfg = self.cfg
        dtype = _resolve_dtype(cfg.backbone_dtype)
        device = self.device

        # 1) encode image -> latent
        from contextlib import nullcontext
        ctx = torch.no_grad() if cfg.freeze_vae else nullcontext()
        with ctx:
            pixel_values = pixel_values.to(device=device, dtype=self.vae.dtype)
            latents = self.vae.encode(pixel_values).latent_dist.sample()
            # SD3 latent normalization
            latents = (latents - self.vae.config.shift_factor) * self.vae.config.scaling_factor
            latents = latents.to(dtype)

        # 2) add small flow-matching noise
        noise = torch.randn_like(latents)
        sigma = float(cfg.noise_sigma)
        noisy = (1.0 - sigma) * latents + sigma * noise
        if cfg.fixed_timestep is None:
            t_val = sigma * 1000.0
        else:
            t_val = float(cfg.fixed_timestep)
        timesteps = torch.full((latents.shape[0],), t_val, device=device, dtype=dtype)

        # 3) text cond
        prompt_embeds, pooled = self._encode_prompts(prompts)

        # 4) backbone forward, capturing intermediate features via hooks
        self._captured.clear()
        self._captured_txt.clear()
        _ = self.transformer(
            hidden_states=noisy,
            timestep=timesteps,
            encoder_hidden_states=prompt_embeds,
            pooled_projections=pooled,
            return_dict=False,
        )

        if not self._captured:
            raise RuntimeError("No intermediate features captured. Check hooks.")

        # sort by slot to keep deterministic order; mean-pool image tokens.
        captured = sorted(self._captured, key=lambda x: x[0])
        img_pooled = [hs.mean(dim=1) for _, hs in captured]          # each [B, C]
        img_feat = torch.cat(img_pooled, dim=-1)                      # [B, C*L]
        head_dtype = next(self.rm_head.parameters()).dtype
        img_feat = self.img_norm(img_feat.to(torch.float32)).to(head_dtype)

        if self.cfg.use_text_hidden_in_rm_head:
            # SD3 encoder_hidden_states is a fixed-length concat of CLIP+T5
            # tokens (no padding at the hidden level), so last token = index -1.
            captured_txt = sorted(self._captured_txt, key=lambda x: x[0])
            txt_pooled = [hs[:, -1, :] for _, hs in captured_txt]    # each [B, C]
            txt_feat = torch.cat(txt_pooled, dim=-1)                  # [B, C*L]
            txt_feat = self.txt_norm(txt_feat.to(torch.float32)).to(head_dtype)
            feats = torch.cat([img_feat, txt_feat], dim=-1)           # [B, C*L*2]
        else:
            feats = img_feat

        # 5) reward head
        reward = self.rm_head(feats)
        return reward
