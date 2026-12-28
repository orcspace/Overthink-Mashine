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
