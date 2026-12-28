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
