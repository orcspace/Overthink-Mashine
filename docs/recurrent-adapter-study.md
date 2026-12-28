# Controlled recurrence experiment: a negative/qualified result

**Question:** Does sharing one learned residual update over repeated latent steps improve compositional accuracy at small parameter budgets? We test a deliberately narrow task, not natural language, Qwen inference, or speech.

The synthetic data consists of randomly generated 12-node directed permutation graphs. An example includes shuffled (source, destination) edges, an anchor node, and labels after following 1, 2 and 3 directed transitions. 6,000 training, 800 development and 1,200 test graph permutations are globally unique, i.e. the split is by whole graph, not merely by anchor/horizon. Every architecture gets the same deterministic training batches, 35 epochs and 1,645 AdamW updates, all three hop-depth labels and an anchor auxiliary label. Checkpoints are selected by development accuracy only. There is no pretrained checkpoint, downloaded dataset, external evaluation or paid API.

Controls:

- Shared recurrent residual attention: width 32, one cell applied at most three times; 4,941 trainable parameters.
- Untied residual attention cells: width 32, three independently parameterized cells, same per-step operations/width; 13,263 parameters.
- Narrow untied cells: width 19, independently parameterized, near-identical total parameter budget (4,917), fewer per-step activation channels.
- Direct MLP: approximately matched parameters (5,037), sees whole adjacency, anchor and requested hop depth without iterative feedback; different compute/inductive bias.

The adapter has a scalar gate initialized exactly zero, so the residual path is an exact identity for finite input at initialization. Unit tests confirm the gate receives a gradient, projection gradients become active once the gate opens, the zero-step budget is a bypass, and no mutable cross-example state is carried. This is a small adapter component proof, not native Qwen checkpoint integration.

The aggregate report (`experiments/recurrent_adapter_report.json`) lists accuracy for each compute-step budget (rows 0–3) against each target horizon (columns 1–3), including mismatched budgets. Anchor self-return varies with graph cycle lengths; a uniform random predictor has 1/12 accuracy but is not the same baseline as the 0-step anchor predictor. No language-model reasoning extrapolation is valid. This task exposes graph edges explicitly and strongly favors an attention cell inductive bias; in particular, the direct MLP is a useful but not structurally matched negative control. Untied controls are stronger comparisons.

## Measured aggregate (three initialization/minibatch seeds: 11, 17, 23)

| Model | Parameters | 1-hop | 2-hop | 3-hop | Mean |
|---|---:|---:|---:|---:|---:|
| Shared recurrent W32 | 4,941 | 54.06% | 98.03% | 48.61% | 66.90% |
| Untied W32 | 13,263 | 100.00% | 100.00% | 99.97% | 99.99% |
| Untied W19 (near parameter match) | 4,917 | 100.00% | 96.75% | 97.28% | 98.01% |
| Direct MLP (near parameter match) | 5,037 | 25.22% | 14.44% | 15.47% | 18.38% |

The narrower untied cells beat the larger-width shared cell on mean accuracy despite approximately equal parameters, fewer per-step activation channels and the same optimizer-update budget. The shared cell’s 1-hop performance spans 26.17–100.00% across seeds; its 3-hop performance remains 46.50–52.67%. This is a negative result for default shared recurrence in this synthetic setting, while it is still much stronger than the direct MLP baseline. All three model-training seeds used the same graph split; the standard deviations measure seed variation rather than uncertainty over independent test sets.

## Design recommendation

A shared recurrent cell is not automatically superior or reliably compositional: it can reach high accuracy at one hop budget and collapse at another. The untied and narrow untied variants should be tested alongside a recurrent Loop before accepting the extra recurrence architecture. Keep a zero-gated Loop off by default and gate on actual heldout task quality, stable behavior across step counts, and cost under a real target model. Do not equate an apparent synthetic improvement with reasoning gains, speech quality, latency, or real-world utility.

Reproduce (optional CPU Torch installed):

```sh
python -m experiments.recurrent_adapter_probe --epochs 35 --train-seed 11 --output /tmp/seed11.json
python -m experiments.recurrent_adapter_probe --epochs 35 --train-seed 17 --output /tmp/seed17.json
python -m experiments.recurrent_adapter_probe --epochs 35 --train-seed 23 --output /tmp/seed23.json
python -m unittest discover -s tests -p test_recurrent_adapter_probe.py -v
```
