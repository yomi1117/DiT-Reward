# Reproduction and release scope

## Source provenance

The public package uses `dit_reward` throughout. Preference training lives in
`dit_reward/training/`; launch it with `python -m dit_reward.training.train`.
Inference uses `DiTReward`, with `SD3RewardConfig` / `SD3RewardModel` and
`QwenRewardConfig` / `QwenRewardModel` as the backbone implementations.
This naming cleanup leaves model parameters, tensor names, checkpoint fields,
and scoring computations unchanged. Published safetensors checkpoints do not
need conversion. See `NOTICE` and `LICENSE` for upstream attribution.

Native training code was selected from the research codebase's `diffusion_rm`
branch at source commit `a4ac2e9`, including its current working-tree changes.
The source revision alone therefore does not identify every released file.
Portable inference was selected from the previously verified November2026
model-release snapshot. Publication changes are limited to packaging/imports,
relative local defaults, removing unrelated Z-Image routing, explicit corrupt
data failure, and adding documented scoring/evaluation tools.
No upstream Git history, cloud credentials, job receipt, private path, log,
optimizer state or weight tensor is included in this clean export.

## Historical checkpoints vs newly matched ablations

The three published Hugging Face models were selected in earlier research runs:
Medium step19,000; Large step9,000; Qwen parameter merge with weights0.5/0.4/0.1
for steps13,400/14,000/13,800. Their sigma is0.005.
Reference YAML records relevant model, optimizer and configured schedule fields,
not every historical environment/cluster admission setting. The original world
size and data snapshot must also be matched to reproduce exact optimizer steps.
The newly provided CLI is not claimed to recreate those weights byte-for-byte.

The **Medium single/multi-layer comparison is a separate experiment**:

- Layers11,17,23 individually versus concatenated[11,17,23].
- Full backbone configured trainable; frozen text encoders/VAE, no LoRA.
- Hidden width1024, dropout0.1; singles are not widened to parameter-match multi.
- Same pretrained Medium base, seed42 and three-dataset mixture.
- 1,420,995 retained training pairs; global pair batch256, eight GPUs,
  32 pairs/device and accumulation1.
- BackboneLR5e-6, headLR1e-4; cosine schedule, warmup0.05.
- Fixed2epochs, final checkpoint11,102; no best-on-test selection.

Changing the readout layer also changes the effective gradient path: blocks
after the chosen layer do not receive a loss signal from that earlier readout.
The single last-layer23 comparison most directly tests the value of adding
intermediate features. Do not interpret all-layer `requires_grad=True` as proof
that every downstream block receives a nonzero gradient in every variant.

## Verification boundaries

The original model release contains per-model `verification.json` and weight
SHA-256 manifests. Those document a small GPU native-vs-portable forward check,
not a full benchmark reevaluation. This clean source tree adds offline tests
for syntax, package-relative imports and evaluation semantics.

The export's training/CLI packaging has not been revalidated in a fresh GPU
environment. No new training job is automatically submitted by publishing code.

## RL scope

End-to-end Flow-GRPO training and its research scripts are not bundled in this
first release candidate. The original policy-optimization integration should be
exported and audited separately rather than copying a large internal repository.
An image-score wrapper does not establish a correct direct-latent RL integration.
