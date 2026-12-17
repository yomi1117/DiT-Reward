"""Bradley-Terry preference trainer for DiT-Reward.

We subclass HuggingFace's plain `Trainer` (not trl.RewardTrainer) because we
do not use tokenized text columns; the reward model takes raw pixel tensors
and a list of prompts directly.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Trainer


class BTRewardTrainer(Trainer):
    """Pairwise BT reward trainer.

    `inputs` (from collator) must contain:
        pixel_values_chosen:  [B,3,H,W]
        pixel_values_rejected:[B,3,H,W]
        prompts: List[str] of length B
    """

    def __init__(self, *args, loss_margin: float = 0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.loss_margin = loss_margin

    # The HF Trainer auto-removes columns it doesn't recognize. Disable that
    # by setting `args.remove_unused_columns=False` in the launcher.

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        prompts = inputs["prompts"]
        r_chosen = model(inputs["pixel_values_chosen"], prompts)        # [B,1]
        r_rejected = model(inputs["pixel_values_rejected"], prompts)    # [B,1]

        # standard Bradley-Terry on scalar rewards (compute in fp32 for stability)
        diff = (r_chosen - r_rejected).float() - self.loss_margin
        loss = -F.logsigmoid(diff).mean()

        if return_outputs:
            return loss, {"r_chosen": r_chosen, "r_rejected": r_rejected}
        return loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        model.eval()
        inputs = self._prepare_inputs(inputs)
        with torch.no_grad():
            loss, out = self.compute_loss(model, inputs, return_outputs=True)
        if prediction_loss_only:
            return loss.detach(), None, None
        # logits: stack [r_chosen, r_rejected] -> [B, 2]
        logits = torch.cat([out["r_chosen"], out["r_rejected"]], dim=-1).detach()
        labels = torch.ones((logits.shape[0], 1), device=logits.device)
        return loss.detach(), logits, labels

    # HF Trainer's default optimizer creation is fine; we just rely on
    # `requires_grad` being correctly set inside the model. However we expose
    # a knob to set a separate LR for the reward head, which is the most
    # commonly tuned group.
    def create_optimizer(self):
        if self.optimizer is not None:
            return self.optimizer
        opt_model = self.model
        head_lr = getattr(self.args, "rm_head_lr", None)
        decay = self.get_decay_parameter_names(opt_model)
        groups = []
        if head_lr is None:
            groups = [
                {"params": [p for n, p in opt_model.named_parameters()
                            if p.requires_grad and n in decay],
                 "weight_decay": self.args.weight_decay},
                {"params": [p for n, p in opt_model.named_parameters()
                            if p.requires_grad and n not in decay],
                 "weight_decay": 0.0},
            ]
        else:
            head_names = {n for n, _ in opt_model.named_parameters() if "rm_head" in n}
            groups = [
                {"params": [p for n, p in opt_model.named_parameters()
                            if p.requires_grad and n in decay and n not in head_names],
                 "weight_decay": self.args.weight_decay},
                {"params": [p for n, p in opt_model.named_parameters()
                            if p.requires_grad and n not in decay and n not in head_names],
                 "weight_decay": 0.0},
                {"params": [p for n, p in opt_model.named_parameters()
                            if p.requires_grad and n in head_names],
                 "weight_decay": 0.0,
                 "lr": head_lr},
            ]
        # Drop empty param groups (e.g., head-only fine-tune leaves the
        # non-head decay/no-decay groupsempty). Otherwise DeepSpeed may
        # filter empties internally while the HF lr_scheduler still tracks
        # all groups, causing a length mismatch in lr_scheduler.step().
        groups = [g for g in groups if len(g["params"]) > 0]
        cls, kwargs = self.get_optimizer_cls_and_kwargs(self.args, opt_model)
        self.optimizer = cls(groups, **kwargs)
        return self.optimizer


def compute_pairwise_accuracy(eval_pred) -> Dict[str, float]:
    preds, _ = eval_pred
    r_chosen = preds[:, 0]
    r_rejected = preds[:, 1]
    acc = float(np.mean(r_chosen > r_rejected))
    return {
        "acc": acc,
        "r_chosen_avg": float(np.mean(r_chosen)),
        "r_rejected_avg": float(np.mean(r_rejected)),
        "reward_gap": float(np.mean(r_chosen - r_rejected)),
    }
