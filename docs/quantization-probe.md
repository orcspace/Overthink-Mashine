# Relay layer precision probe

One actual Qwen3.5 layer-11 FFN capture (H=1024, W=3584), with 126 calibration
and 47 held-out activation rows. The source's three matrices were verified as
exact BF16 values expanded to float32. The original and all diagnostic
reconstructions use the same NumPy float32 FFN math, not native BF16 or
quantized kernels.

Storage is an actual simple array representation, not a GGUF file. INT8 uses
one signed byte per parameter and one FP32 scale per row. INT4 uses signed
symmetric -7..7 values encoded as q+8 and two actual packed nibbles per byte,
one FP32 scale per group, with group padding included if needed. Counts
exclude container metadata. All-zero groups use a unit scale. Compaction is
fixed at width 2688 (75%); train-only relative salience chooses channels,
with no downstream weight refit. No test rows influence channel selection.

| Variant | Representation bytes | % original BF16 | Mean held-out relative FFN residual | p95 |
|---|---:|---:|---:|---:|
| Full BF16 | 22,020,096 | 100% | 0% | 0% |
| Full INT8 row | 11,042,816 | 50.15% | 1.58% | 1.79% |
| Full INT4 g32 | 6,881,280 | 31.25% | 16.58% | 18.47% |
| Full INT4 g64 | 6,193,152 | 28.13% | 18.75% | 20.83% |
| Compact BF16 | 16,515,072 | 75% | 26.84% | 36.06% |
| Compact INT8 row | 8,283,136 | 37.62% | 26.89% | 36.07% |
| Compact INT4 g32 | 5,160,960 | 23.44% | 31.14% | 39.33% |
| Compact INT4 g64 | 4,644,864 | 21.09% | 32.12% | 40.13% |

Full INT8 is the most promising primary next step for this capture: half the
stored weight footprint and low layer error. On this layer alone it dominates
the unrefitted compact BF16 option in both dimensions. Full g32 INT4 also has
lower error and footprint than this particular compact baseline, but its
16.58% mean layer residual is substantial and requires real model quality
evaluation. Group32 trades more scale bytes for smaller output error than
group64. Structural and quantization errors do not add linearly; the combined
variant is measured directly instead. This does not compare against
down-projection-refit compaction or production quantizers.

The aggregate report includes per-tensor reconstruction error and
same-structure reference error. No raw weights, activations, prompt data,
or channel indices are distributed. Only one captured layer and finite
activation set were evaluated. No whole-model task accuracy, native speed,
GPU performance, memory footprint, activation/KV quantization, or deployable
model format is measured. Actual deployment needs hardware-appropriate
quantized kernels, end-to-end model quality/latency and memory measurements.

Reproduce with an authorized local NPZ capture:
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.quantization_probe capture.npz --output quantization_report.json
python -m unittest discover -s tests -p 'test_quantization_probe.py' -v
```

## Actual native CPU dynamic INT8 challenger

Pinned Qwen3.5 conditional model, native PyTorch x86 dynamic per-channel
qint8 only in the 72 FFN projections (all 264,241,152 weights). Actual native
attention/GDN and tied embedding/head retained; all non-FFN module and
parameter identities verified unchanged. Float32 baseline and INT8 use the
same eight fixed EN/RU prompts, same fixed next token from baseline, warmed
all prompt lengths and fixed shuffled timing order, 24 samples per stage.
The runs are sequential on this host, not interleaved multi-model timing.

| Stage | FP32 p50 / p95 ms | Native dynamic INT8 p50 / p95 ms |
|---|---:|---:|
| Prefill | 481.72 / 1063.15 | 293.23 / 609.63 |
| Cached next token | 174.86 / 326.45 | 126.70 / 318.41 |

FFN logical floating-weight payload 1,056,964,608 bytes vs reconstructed
qint8 payload + exposed per-channel scales/zero points 267,386,880 bytes.
Total named parameter storage 3,411,943,680 byte FP32 reference, arithmetic
candidate logical representation 2,622,365,952 bytes; not measured packed
backend memory or RSS. No model artifact was exported.

**This dynamic INT8 variant fails numerical cache consistency and is not a
deployment recommendation.** Versus original, mean relative L2 final-token
logits 16.54%, 14/16 top1 agreement. Candidate's own cached vs fresh prefix
mean relative L2 is 27.50%, max absolute delta 3.8915, top1 7/8; baseline
own cache error ~8.05e-7 mean relative L2 and 8/8 top1. The strict diagnostic
max absolute tolerance 5e-4 plus all-top1 agreement therefore fails. This
gate was calculated descriptively from unchanged measurements, not tuned as
a task-quality threshold. Dynamic activation scale can be dependent on
sequence/batch ranges; the fixed-weight reconstruction control is designed
to isolate this explanation. The result does not establish that weight-only
quantization or a genuine packed weight-only kernel will preserve quality.

`experiments/native_int8_ffn_report.json` contains actual aggregate values and
per-module logical accounting, not weights. The next fixed INT8 challenger
uses those same PyTorch qint8 weight quantization parameters, dequantizes once
into the original Float32 native linears, and preserves all module identities.
It explicitly provides **no** packed speed or memory reduction claim.

### Mechanism check: changing the dynamic activation range

A separate synthetic native PyTorch 2.9.1 CPU/x86 Linear experiment held the
first row and all weights fixed, then added a second row with 100× input
range. The original FP32 same-row difference was 1.19e−7. Dynamic INT8's
same-row result changed by **0.27083** maximum absolute output; fixed
per-channel quantized weights dequantized once into FP32 Linear differed by
only 5.96e−8. This supports the mechanism that batch/sequence activation
scaling can make cached one-token execution disagree with full prefix
prefill. It does not establish the only cause for the full Qwen measurement,
nor packed runtime performance. [Tiny mechanism report](../experiments/dynamic_activation_range_report.json).

## Fixed weight-only control: actual result

The same x86 PyTorch per-output-channel qint8 weight quantizer used above
was applied to every native FFN projection, but each quantized matrix was
dequantized **once into its original Float32 Linear**. This is an intentionally
uncompressed execution control, not a deployable quantized model. All native
module/parameter identities and actual Float32 parameter storage remain
unchanged. The same eight fixed EN/RU prompts and baseline-chosen continuation
were used, with fresh-prefix vs cached probes separately.

| Diagnostic | Dynamic weight+activation INT8 | Fixed reconstructed INT8 weights, FP32 activations |
|---|---:|---:|
| Vs original final-token mean relative logit L2 | 16.54% | 1.83% |
| Top1 agreement vs original (16 checks) | 14/16 | 16/16 |
| Own cached vs fresh mean relative logit L2 | 27.50% | 8.33e-7 |
| Own cache maximum absolute logit delta | 3.8915 | 1.812e-5 |
| Own cache top1 agreement | 7/8 | 8/8 |
| Strict cache diagnostic gate | Fail | Pass |

Fixed reconstruction altered weight values with aggregate relative L2
0.9014%. Their cache gate passes the same strict descriptive criterion
(max absolute delta ≤5e-4 and all top1 equal). This controlled sample supports
dynamic activation quantization as the source of the major cache/fresh mismatch,
rather than the fixed per-channel weight quantization alone. It does **not**
establish task accuracy or the behavior of a genuine packed weight-only
kernel. No speed, GPU, memory/RAM reduction or exported quantized artifact is
claimed for this Float32 execution. The aggregate actual report is
`experiments/native_weight_only_int8_report.json`.
