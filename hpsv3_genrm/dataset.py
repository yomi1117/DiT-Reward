"""Pairwise clean-image dataset for hpsv3_genrm.

Reuses the same JSON schema as HPSv3 (`path1`, `path2`, `prompt`,
`choice_dist`, optional `confidence`). We only need the clean RGB image, so
no QWen2VL processor is involved.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import List, Optional

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from tqdm import tqdm


class PairwiseImageDataset(Dataset):
    """Returns (image_chosen, image_rejected, prompt) tuples.

    By convention in HPSv3 json, `path1` is the chosen image and `path2` is
    rejected (this matches `_convert_A_B_to_chosen_rejected` which simply
    assigns A->chosen). Soft labels are not handled here; BT loss uses hard
    chosen/rejected. Confidence filtering is supported.
    """

    def __init__(
        self,
        json_list: List[str],
        confidence_threshold: Optional[float] = None,
        image_size: int = 512,
    ):
        self.samples = []
        for json_file in json_list:
            with open(json_file, "r") as f:
                self.samples.extend(json.load(f))

        if confidence_threshold is not None:
            kept = []
            for s in tqdm(self.samples, desc="filter by confidence"):
                c = s.get("confidence", float("inf"))
                if c is None:
                    c = float("inf")
                if c >= confidence_threshold:
                    kept.append(s)
            self.samples = kept

        # SD3 VAE expects pixel range [-1, 1]; keep aspect by center-crop.
        self.tfm = transforms.Compose([
            transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),  # [0,1], float32
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])

    def __len__(self):
        return len(self.samples)

    def _load(self, path):
        return self.tfm(Image.open(path).convert("RGB"))

    def __getitem__(self, idx):
        # Fail explicitly instead of silently replacing a corrupted pair.
        s = self.samples[idx]
        return {
            "image_chosen": self._load(s["path1"]),
            "image_rejected": self._load(s["path2"]),
            "prompt": s["prompt"],
        }

    # TRL RewardTrainer compat: claim columns are already tokenized so it
    # won't try to call `_tokenize` on us.
    @property
    def column_names(self):
        return [
            "input_ids_chosen",
            "input_ids_rejected",
            "attention_mask_chosen",
            "attention_mask_rejected",
        ]


@dataclass
class PairwiseImageCollator:
    """Stacks images into batched tensors, keeps prompts as List[str]."""

    def __call__(self, batch):
        images_chosen = torch.stack([b["image_chosen"] for b in batch], dim=0)
        images_rejected = torch.stack([b["image_rejected"] for b in batch], dim=0)
        prompts = [b["prompt"] for b in batch]
        return {
            "pixel_values_chosen": images_chosen,
            "pixel_values_rejected": images_rejected,
            "prompts": prompts,
        }
