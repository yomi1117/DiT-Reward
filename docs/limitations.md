# Limitations and prior work

LRM already explored diffusion-native reward modeling and MMDiT-based rewards.
DiT-Reward's evidence centers on pretrained generative preference representations,
depth-wise probing, strong reward prediction and human-evaluated policy outcomes;
the general diffusion-as-reward paradigm is not claimed as novel.

Matched-backbone LRM reward/RL/latency comparisons remain an evidence boundary.
No claim of matched-backbone superiority follows from comparisons that change
the backbone. Model capacity comparisons are observed trends confounded by
architecture, pretraining and text representations, not causal parameter-count
scaling laws.

Medium full-finetuning layer ablations show benchmark-dependent gains, not
consistent multi-layer superiority. Multi-layer gains on a larger backbone
cannot be inferred from Medium results without a matched comparison.

Stronger offline reward accuracy need not imply stronger downstream RL;
cross-backbone Qwen-reward/SD3.5-policy experiments and their evaluator choices
must be reported with their actual settings before claiming generalization.
Prolonged RL can exhibit reward hacking and degrade prompt alignment.
Overall visual preference is not a guarantee of prompt fidelity.

GPT/Gemini judgments are not substitutes for independent human evidence.
Agreement depends on human consensus and tie handling; disclose evaluator
versions, eligibility counts, and uncertainty when reporting comparisons.
