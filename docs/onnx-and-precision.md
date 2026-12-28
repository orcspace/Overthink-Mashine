# ONNX graph inspection and numerical precision conversion

Install optional ONNX parser support with `pip install '.[onnx]'`. Direct `.onnx` files or a directory with one `.onnx` file are supported for **read-only** inspection. No inference, shape inference, checker execution, provider loading, custom operators or remote model code are invoked.

- The graph is actual serialized **top-level value flow**: input and initializer sources, operator nodes, edges labeled with the value and input index, output nodes. It is not a verified executable runtime graph. Nested graph/function internals, node attribute tensors and sparse initializer payloads are not expanded.
- Dense initializer inventory includes shape, dtype, element count and logical fixed-width payload size (not protobuf storage overhead). External initializer payload sizes are unverified; `external=true`, `readable=false`, `exact_bytes=false`. External locations are never opened, even if relative or absolute. Inline supported numeric types have bounded flat samples, heatmaps, statistics and exact decimal strings for 64-bit integers. Packed, complex, string and unknown encodings are metadata-only.
- ONNX protobuf parsing materializes the model; therefore the file itself is capped at 128 MiB and top-level graph items/edges are capped. This is not a solution for arbitrarily large inline ONNX weight files. A graph describing external weights can be inspected without those weights. For very large models, export ONNX with separate external weights first using your trusted source tooling; keep weights private. No ONNX surgery or runnable-format export is provided.

Example:

```python
from overthink import modelio
m = modelio.inspect_model('/path/to/model.onnx')
assert m['architecture']['serialized_graph']
print(m['architecture']['operator_count'])
print(modelio.tensor_view('/path/to/model.onnx', 'weight', offset=0, limit=64))
```

For Safetensors only, the `cast_dtype` operation converts one floating-point tensor between `F32`, `F16`, and `BF16` using bounded chunks (1 MiB of source storage). The plan reports unchanged parameter count but changed bytes, and labels the runtime unvalidated. Apply rejects nonfinite input and target overflow; finite underflow/rounding can change values. It does not overwrite the input, preserves untouched tensor bytes, and writes a separate derivative with a manifest. Native loaders can choose their own computation dtype, so a smaller stored tensor is not proof of smaller runtime memory or faster inference. Validate on representative inputs.

```python
from overthink import surgery
ops = [{'op': 'cast_dtype', 'tensor': 'model.layers.0.mlp.gate_proj.weight', 'dtype': 'F16'}]
plan = surgery.dry_run('source.safetensors', ops)
print(plan['byte_delta'], plan['precision_changed'])
surgery.apply_operations('source.safetensors', ops, 'derivative.safetensors')
```

Tests (optional dependency installed): `python -m unittest discover -s tests -p 'test_onnx_adapter.py' -v`; precision tests: `python -m unittest discover -s tests -p 'test_cast_dtype.py' -v`.
