# Overthink Machine

Local-first AI model engineering workbench. Examine and transform neural network checkpoints in a real local environment; preserve the original and validate every derivative. Built as a model laboratory for Lumi Relay, not a trained model or generic execution sandbox.

## Getting started

[Инструкция на русском для Windows/macOS/Linux](docs/START_RU.md)

Requires Python 3.10+, Node.js 20.19+/22.12+, npm. The UI and API bind to loopback only by default.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
cd frontend
npm ci
npm run build
cd ..
python -m overthink.cli serve
```

Alternatively on Windows run `./start.ps1 -Setup` once (then `./start.ps1`); on macOS/Linux run `bash start.sh --setup` once (then `bash start.sh`). Setup installs application dependencies only; it does not download model weights.

Open http://127.0.0.1:8765. Click the Tiny Fixture option to create a real miniature Safetensors checkpoint locally, no external services. Explore the tensors, plan a surgery, create a separate derivative, and compare results. Open http://127.0.0.1:8765/docs for the API schema. The Research screen exposes allowlisted aggregate experiment reports with provenance and source hashes, distinguishing measured, synthetic, and unmeasured targets.

## Architecture

```
React / TypeScript model workbench
               │ local HTTP
FastAPI registry & jobs ───────── CLI / local stdio MCP
        │                    │
Lazy binary inspector    Transactional surgery
Safetensors / sharded    dry-run → export → manifest
GGUF metadata            exact unchanged copies
        │                    │
        └────── comparison ──┘
             optional runtime
    trusted Transformers / pinned HF models
```

No model format is assumed to be fully editable. The UI visualizes groups inferred from names and available model config, and actual serialized top-level graphs for supported ONNX files; it does not infer arbitrary executable graphs reliably.

| Format | Inspection | Editing / export |
| --- | --- | --- |
| Safetensors | Header, shape, dtype, parameter count, bounded tensor samples/statistics | Supported numeric tensors and listed operations; separate derivative |
| HF directory (sharded Safetensors) | Indexed shards, config, inferred architecture | Export to new Safetensors; structural changes need a compatible runtime |
| GGUF | Metadata, tensor inventory; supported unquantized types + bounded approximate Q4_0/Q4_1/Q8_0 dequantized views | Read-only in this release |
| ONNX (optional parser) | Serialized graph nodes/edges, initializer metadata and bounded supported samples; external data not read | Read-only; no graph execution |
| Pickled PyTorch checkpoints | Rejected by default | Not supported |
| Quantized / arbitrary custom graph formats | Metadata where recognized | Not universal; no silent pretend-conversion |

## Agent and CLI usage

For direct connection from a local coding agent, see the [optional stdio MCP server](docs/mcp-agent-interface.md), read-only by default. Derivative export is an explicit opt-in; model files stay inside the chosen workspace.

```bash
python -m overthink.cli inspect /path/to/model.safetensors
python -m overthink.cli tensor /path/to/model.safetensors 'model.layers.0.mlp.gate_proj.weight' --offset 0 --limit 128
python -m overthink.cli plan /path/to/model.safetensors '[{"op":"scale","tensor":"model.layers.0.mlp.gate_proj.weight","factor":0.99}]'
python -m overthink.cli apply /path/to/model.safetensors '[{"op":"scale","tensor":"model.layers.0.mlp.gate_proj.weight","factor":0.99}]' ./derivative.safetensors
python -m overthink.cli compare /path/to/model.safetensors ./derivative.safetensors
```

Windows users may put operations in a JSON file to avoid shell quoting. `apply` refuses an existing output. The derivative's manifest records inputs, operations and compatibility warnings. Do not treat a successful checkpoint write as proof of inference equivalence.

For a supported tied Qwen3.5 conditional checkpoint, the [text-only native export](docs/text-only-qwen.md) removes vision/MTP while retaining every text tensor byte-for-byte.

Typical operations: `scale`, `add_scalar`, `zero`, `set_slice`, `clone`, `rename`, `split`, `merge`, `permute`, `transpose`, `reshape`, `replace`, `grouped_moe`, `compact_ffn`, `cast_dtype`, decoder layer graph plans. Unsupported native execution is rejected explicitly. Example of grouping a bias-free SwiGLU FFN:

```json
[
  {"op": "grouped_moe", "prefix": "model.language_model.layers.3.mlp", "groups": 8, "copies": 2}
]
```

This slices matching gate/up rows and down columns, duplicates alternatives, and preserves all original channel contributions when one expert from every pair is selected. It is not a standard HF layer format; use an explicit compatible runtime adapter. Dynamic group skipping is a separate training experiment.

## Safety and limitations

- Local-only; there is no production multi-user authentication or remote exposure mode. Run on a trusted private computer.
- Never load a model's untrusted Python, pickle, or hidden executable configuration.
- Imports are explicit local files or trusted public pinned revisions; no writing to source or a shared HF cache.
- Bounded numeric samples are not full-tensor statistical measurements.
- A custom layer manifest is a topology change proposal, not proof that another inference engine can load it. No universal architecture surgery claim.
- Weights, personal data, downloaded caches and tokens are intentionally absent from this source repository.
- No speed, reasoning-quality or voice-latency claim without target-device benchmark. Prototype CPU results are marked separately.

## Tests

```bash
python -m unittest discover -s tests -v
cd frontend && npm run build
```

Optional MCP: `python -m pip install -e ".[mcp]"` (stdio only).

Native activation diagnostics: `python -m overthink.cli activations MODEL_DIR --list-modules`, then choose a catalog module and use `--module model.layers.0.mlp --token-ids "[2,4,7]"`. Optional transient ablation zeroes selected output channels in memory and compares last-token logits; it does not alter checkpoint weights.

Optional ONNX inspector: `python -m pip install "onnx>=1.17,<2"` (no model execution).

Optional runtime dependencies: `python -m pip install -r requirements-runtime.txt` (choose the PyTorch wheel matching your device). See the runtime capability matrix and architecture notes before loading a large model.

## References

- [Safetensors specification](https://github.com/safetensors/safetensors)
- [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)
- [Hugging Face Hub downloads](https://huggingface.co/docs/huggingface_hub/guides/download)
- [Qwen3.5 model card](https://huggingface.co/Qwen/Qwen3.5-0.8B)

## Research and agent workflow

- [Agent workflow](AGENTS.md) — inspect, dry-run, version, validate, compare.
- [One-page result (RU)](docs/SUMMARY_RU.md) · [Full final architecture (RU)](docs/FINAL_ARCHITECTURE_RU.md).
- [Relay architecture design and real model evidence](docs/relay-design.md).
- [Independent architecture review](docs/architecture_review.md).
- [Observed test environment](docs/TESTED_ENVIRONMENT.md).
- [Training plan](docs/training-plan.md) and [acceptance gates (RU)](docs/ACCEPTANCE_GATES_RU.md).
- [Experiments](experiments/) and [bilingual Relay tools benchmark harness](benchmarks/).

```mermaid
flowchart LR
    UI["React workbench"] --> API["Local FastAPI"]
    AGENT["Agent CLI"] --> API
    API --> STORE["Checkpoint registry"]
    STORE --> INSPECT["Metadata / lazy tensor view"]
    STORE --> PLAN["Transactional plan"]
    PLAN --> EXPORT["Separate derivative + manifest"]
    EXPORT --> VALID["Native runtime validation"]
    INSPECT --> COMPARE["Model / tensor comparison"]
    VALID --> COMPARE
    EXPORT --> STORE
```

### Real checkpoint inspection evidence

The benchmark `python -m benchmarks.inspect_checkpoint SOURCE TENSOR --revision REVISION --repeats 30` on the pinned 873.4M-parameter Qwen checkpoint inspected 488 tensors. On the CPU cloud host (concurrent research load), warm metadata p50 ≈5.86 ms and bounded 256-value tensor view p50 ≈6.38 ms; recorded peak process RSS ≈23 MiB without loading all weights. These are metadata and bounded-read numbers, not inference benchmarks. See `benchmarks/reports/real_inspection_bench.json`.

![Lumi Relay Reflex Full reference architecture](docs/relay-architecture.svg)

[Research Switchback challenger diagram](docs/switchback.svg) · [Decision ledger](docs/RESEARCH_DECISIONS.md).

[GGUF quantized inspection limits](docs/gguf-quantized-inspection.md). [Matrix diagnostics: deterministic bounded sampling, RMS and singular spectrum](docs/matrix-diagnostics.md). [Hybrid state memory/MAC estimates](docs/hybrid-cache-budget.md).

The actual official checkpoint also passed a structural `layer_drop` export (24→23 decoder layers, 873.44M→851.88M serialized parameters). The 474 remapped tensor payloads were verified byte-for-byte against the correct source counterparts. This proves the export itself; independent graph runtime validation checks cache consistency, **not** original-model quality or parity. See [QA](docs/QA.md).
