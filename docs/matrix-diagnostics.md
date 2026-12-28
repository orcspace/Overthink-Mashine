# Bounded matrix diagnostics

`GET /api/models/{id}/tensor/diagnostics?name=...&max_rows=32&max_cols=32`
inspects only a deterministic rank-2 coordinate grid. Each axis is capped
at 64. Small matrices that fit both bounds are reported as full scope; larger
ones are sampled at evenly spaced integer coordinates, endpoints included
(except one-coordinate requests use the midpoint). Only adjacent requested
raw values are read together, never the full span between distant grid cells.
For supported GGUF Q4_0/Q4_1/Q8_0, only intersected quantization blocks are
decoded; these values are explicitly approximate. Actual bytes read and block
count are returned.

The response includes sampled row/column coordinates, finite-only RMS per
sampled row/column, count of finite/nonfinite/zero values, zero fraction
over all sample values, singular spectrum and entropy effective rank of the
sample matrix. If any value is nonfinite, spectrum/effective rank are omitted,
not silently imputed. If a singular value overflows Float64 range, it is null;
the normalized spectrum still permits effective-rank calculation. The singular
spectrum of a sparse grid is not the original large matrix's singular spectrum.

Supported source types are readable floating-point and exactly Float64-convertible
integer/bool types from Safetensors or GGUF, plus the bounded approximate GGUF
formats above. 64-bit integers, unsupported float8/complex, rank other than two,
empty matrices and ONNX diagnostics are rejected; ONNX would require a different
bounded inline tensor reader. Values are never edited, and no model is loaded.

Tests cover known exact diagonal matrix, a large deterministic sparse grid with
explicit byte bound, nonfinite and zero values, unsupported types, actual HTTP
route and approximate GGUF block counting.

### Actual service path timing on pinned 873.44M Qwen

For layer 11 gate projection BF16 [3584,1024] (7,340,032 raw tensor bytes),
the actual FastAPI TestClient route performed 20 alternating warm requests
per sample size with the model registered only through metadata:

| Grid | Values | Selected bytes | Warm median / p95 |
|---|---:|---:|---:|
| 32×32 | 1,024 | 2,048 | 11.14 / 22.41 ms |
| 64×64 | 4,096 | 8,192 | 21.61 / 26.36 ms |

All repeated response hashes were deterministic for each grid. This is
local API request→JSON on a shared CPU host, not native inference, browser
rendering or full-matrix SVD. No OS cache reset or target hardware claim.
The two sampled effective ranks are not comparable to true whole-matrix rank.
See [report](../experiments/real_matrix_service_bench.json) and
[`benchmarks.matrix_service_bench`](../benchmarks/matrix_service_bench.py).
