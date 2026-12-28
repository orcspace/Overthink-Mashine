# GGUF read-only quantized tensor inspection

GGUF little-endian v2/v3 remains **read-only**. Besides existing unquantized numeric types, the inspector now supports bounded numerical previews for Q4_0, Q4_1 and Q8_0. It does not create, edit, requantize or fully materialize quantized tensors. K and IQ quantizations, other unsupported encodings, and unknown type IDs remain metadata-only.

The implementation follows the official [GGML block layouts](https://github.com/ggml-org/ggml/blob/master/src/ggml-common.h) and [GGML dequantization math](https://github.com/ggml-org/ggml/blob/master/src/ggml-quants.c), using separately written NumPy decoding:

| Type | Values/block | Encoded bytes/block | Reconstruction |
|---|---:|---:|---|
| Q4_0 | 32 | 18 | FP16 scale × (unsigned nibble − 8) |
| Q4_1 | 32 | 20 | FP16 scale × unsigned nibble + FP16 minimum |
| Q8_0 | 32 | 34 | FP16 scale × signed 8-bit integer |

For both 4-bit layouts, lower nibbles map to positions 0–15 and upper nibbles to positions 16–31, **not alternating adjacent positions**. GGUF dimensions are stored fastest-first; the API reverses to conventional row-major shape. Every row's final dimension must align to its quantization block, not just the total tensor element count. Tensor payload bounds are checked before reading.

A flat `tensor_view` request is capped at 16,384 logical values and reads only whole encoded blocks intersecting that interval (then slices the decoded values). At worst, an unaligned maximal request needs 513 Q8_0 blocks = 17,442 encoded bytes plus bounded decoded arrays. Empty end-position requests read zero blocks. A request spanning row boundaries decodes the relevant adjacent blocks without reading the rest of the tensor. Float32 reconstructed values are approximations of the former pre-quantization weights; original values cannot be recovered. Storage bytes remain precise metadata for supported blocks, separate from logical decoded values. Malformed layouts/lengths are rejected, and nonfinite decoded values are shown as JSON null with counts.

```python
from overthink import modelio
info = modelio.inspect_model('/path/to/model.gguf')
weights = next(t for t in info['tensors'] if t.get('numeric_view') == 'dequantized_sample')
assert weights['quantized'] and weights['readable'] and not info['editable']
v = modelio.tensor_view(info['path'], weights['name'], offset=31, limit=4)
print(v['values'], v['blocks_read'], v['compressed_bytes_read'])
assert v['approximate'] and v['value_dtype'] == 'F32'
```

A same-quantization `compare_models` comparison may compare bounded leading decoded values and labels them approximate. Equal samples do not prove equal raw quantized bytes, full tensor equality, or model behavior. A change of storage dtype is still a structural metadata difference. `raw_tensor`, `stream_tensor`, `read_tensor` (for quantized tensors), and all GGUF surgery exports remain intentionally disallowed.

Reference fixture tests cover both nibble halves, negative scales, Q4_1 offset, signed Q8_0 extremes, cross-block/cross-row reads with instrumented exact bytes, row-alignment rejection, truncation, unsupported K/IQ, nonfinite scales and approximate comparisons. Run `python -m unittest discover -s tests -p test_gguf_dequant.py -v` (no external checkpoint downloads).
