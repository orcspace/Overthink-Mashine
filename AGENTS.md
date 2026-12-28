# Overthink Machine: agent workflow

This is a local model engineering workbench. Agents can use `python -m overthink.cli`, optional workspace-scoped read-only stdio MCP, or the loopback API to inspect and modify checkpoints. Do not use the web UI as an API substitute when the typed interface is available.

## Model research loop

1. Import an explicitly selected local checkpoint or a public revision pinned by full commit SHA. Use safetensors; do not run remote model code or load executable pickle.
2. Inspect the actual checkpoint's tensor inventory, parameter count, config and assumed architecture. Distinguish serialized tensors from unique loaded runtime parameters, and inferred names from measured graphs.
3. Define a falsifiable hypothesis and baseline. Record the prompt/data split, seed, dtype, hardware, model revision and benchmark operation before changing tensors.
4. Dry-run the named operation(s). Inspect shapes, parameter delta, warnings and source identity. Do not apply to the only copy; never overwrite source or an existing output. Export a separate version and immutable manifest.
5. Read-back and verify exact preservation of unaffected tensors. Run actual native model validation when supported, including prefill and cached decode. Record failures, not just passes. Structural changes require a compatible explicit loader.
6. Freeze train/dev decisions before evaluating independently authored test sets; document overlap checks and abstention coverage. Only after functional verification, compare task outcomes and real target-device p50/p95, memory, and energy where possible. No untrained conversion or simulated result should be described as a trained model, and no toy/CPU result as a GPU speed guarantee.
7. Keep a regression test, evidence JSON (no raw private inputs/activations/weights) and source-code commit. A failed hypothesis is a valuable outcome; retain baseline and select the simplest design that passes the user goal.

For Lumi Relay, see `docs/relay-design.md` and `docs/architecture_review.md`. Keep tool intent separate from external execution: ASR partials may speculate but may not commit a tool; validate the final intent and schema, respect user action policy, and fence new turns from previous callbacks.

## Quick CLI

```bash
python -m overthink.cli --help
python -m overthink.cli inspect MODEL_PATH
python -m overthink.cli tensor MODEL_PATH TENSOR_NAME --offset 0 --limit 256
python -m overthink.cli plan MODEL_PATH operations.json
python -m overthink.cli apply MODEL_PATH operations.json NEW_DERIVATIVE.safetensors
python -m overthink.cli compare MODEL_PATH NEW_DERIVATIVE.safetensors
python -m overthink.cli serve --port 8765
```

Use [the MCP adapter](docs/mcp-agent-interface.md) when an agent client supports it; writes are off by default. Use `/docs` or `/openapi.json` for the exact live API schema. The service is a single-user localhost tool, not authenticated public cloud hosting.

## Code changes

Use small reviewable changes, unit tests and end-to-end real fixture checks. Never commit secrets, model assets, caches, raw private prompts/activations, or generated weights. Follow the owner's current repository permissions.
