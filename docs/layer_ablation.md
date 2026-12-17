# SD3.5-Medium full-finetuning layer ablation

All results below use the predetermined final2epoch checkpoint at step11,102.
The multi-layer baseline and the three singles use identical data and optimization
budgets. Head hidden width is fixed at1024, not parameter-matched by widening.

| Feature blocks | ImageReward | HPDv2 | HPDv3 | Pick-a-Pic |
|---|---:|---:|---:|---:|
| [11,17,23] |62.10%|84.43%|76.58%|64.40%|
| [11] |63.65%|84.03%|76.20%|63.50%|
| [17] |63.59%|84.44%|76.73%|63.80%|
| [23] |63.24%|84.30%|76.79%|62.90%|

The additional benefit of aggregation is benchmark-dependent. Compared with
single layer23, multi improves Pick-a-Pic by1.50 percentage points but is lower
on ImageReward by1.14 points; HPDv2/HPDv3 differ only modestly. These point
estimates do not establish statistical significance.

Training-time HPDv3 evaluation occurs every500steps, with22points per run.
Those curves stop at11,000 and are distinct from the final11,102 benchmark.
Multi peaks at77.35% at step5,500, but does not maintain a clear late-training
advantage over layers17/23. Do not choose each method's best test checkpoint
to replace the predetermined comparison.
