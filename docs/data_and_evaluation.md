# Data and evaluation

The training mixture uses HPDv3, ImageReward and Pick-a-Pic. Users must obtain
the datasets under their original licenses; this repository does not redistribute
their images or imply that every dataset permits unrestricted redistribution.

## Chosen/rejected training format

Each training JSON is a list of records with `prompt`, `path1`, `path2`, and
optional `confidence`. `path1` **must be the chosen image**; do not feed
unsorted A/B pairs or original soft labels directly into the hard-label BT trainer.
Confidence >=0.95 is retained; missing/null confidence is retained. Image paths
for the native trainer are relative to the launch working directory.
Corrupt or unavailable images now fail explicitly instead of silently selecting
a random replacement record. This safety change is documented and does not
alter valid-sample feature computation or the loss.

## Scored evaluation format

`scripts/score_pairs.py` reads a JSON list with unique `pair_id`, `prompt`,
`path1`, `path2`, `label_0`, `label_1`. Its image paths are relative to the input
JSON's directory. Preserve original image ordering and labels.
Pick-a-Pic labels are `(1,0)`, `(0,1)`, or `(0.5,0.5)` for human ties.
Chosen/rejected datasets may omit labels, which defaults to `(1,0)`; **never
omit the original Pick-a-Pic labels**. ImageReward/HPDv2/HPDv3 ranking formats
must first be converted into the corresponding labeled pair protocol; this
release does not silently guess a benchmark's ranking or tie conventions.

The scorer retains raw `score_0`/`score_1`, labels and pair IDs in batch JSON
and merged JSONL. Fixed per-batch seeds support resumption. VAE posterior sampling,
flow noise and device kernels mean seeds/batch sizes/order must be recorded;
these scores are not guaranteed bitwise identical to all historical jobs.

## Pick-a-Pic

Use Pick-a-Pic v1 `validation_unique` and `test_unique`, each 500 pairs.
Apply a two-score softmax; predict a tie when the absolute probability difference
is <= threshold. Exact agreement gives 1 point; a tie on exactly one side gives
0.5; opposite non-tied preferences give 0. Threshold selection maximizes
validation accuracy; the first maximum in ascending grid order wins. Test labels
are never used for threshold selection.

The paper's reported grid spacing is0.05, while the PickScore reference script
uses0.1. Both choices can be recomputed from the same cached raw scores.
The HPSv3 discrepancy with its paper's72.8% is not fully explained; do not claim
that grid choice alone resolves it.

Original reference: https://github.com/yuvalkirstain/PickScore/blob/main/trainer/scripts/eval_preference_predictor.py
