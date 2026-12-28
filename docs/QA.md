# Independent verification and adversarial QA

This review is separate from the component agents' own tests. The workbench
operates on actual checkpoint bytes; the QA fixtures are tiny, deterministic
local files and never contain downloaded model weights, secrets or private user
data.

## Reproduce the local checks

From the repository root, install the core requirements and build the
frontend first. Commands:

    python -m unittest discover -s tests -v
    python -m unittest discover -s tests -p test_integration.py -v
    python -m unittest discover -s tests -p test_relay_evaluation.py -v
    python -m unittest discover -s tests -p test_reflex_calibration.py -v
    cd frontend
    npm ci
    npm run build
    npm run test:dom

If the package script name differs, run node frontend/smoke_dom.mjs from the
repository root after building. Optional native runtime extras are required
for actual Transformers model tests and official Safetensors interoperability;
without them the relevant tests are explicitly skipped rather than claimed as
passed. Research benchmarks use scikit-learn additionally; instructions are
in benchmarks/README.md.

## Independent checks observed

| Area | Actual verification |
|---|---|
| File formats | Manually encoded valid Safetensors fixture; exact FP32, BF16, and I64 raw bytes. Official Safetensors library interoperability independently checked in both directions. Real format header parsing, not a mock. |
| Structural safety | Malformed header, negative/noninteger shape, shape-byte mismatch, truncated data, overlapping offsets and duplicate tensor keys all rejected. GGUF mixed unquantized/quantized metadata, unquantized sample and truncated/overlong descriptor rejection verified. |
| ONNX | Official protobuf package tests passed for top-level serialized edges and initializer values, exact I64 above 2^53, bounded malformed input and external references that never load their targets. This is read-only metadata/serialization inspection, not runtime execution. |
| HF sharding | Reconstruct indexed two-shard model, architecture metadata, bounded sample; path-traversal index rejected. |
| Surgery | Source SHA unchanged; scale and flattened slice exact; untouched BF16 (including NaN payload and signed zero) and I64 bits unchanged. Clone/split/merge round-trip; grouped MoE partition copies verified independently. Invalid edits leave no partial derivative; no overwrite. |
| Integer reliability | I64 maximum and >2^53 integer edits preserve exact values. Comparison detects a difference of one between neighboring >2^53 integers. Exact integer display values are decimal strings to avoid JavaScript Number precision loss. |
| Local API | Cross-origin writes and hostile rebinding Host rejected; upload traversal/device filenames rejected; indexed model download excludes unrelated neighboring weights; history contains parent and manifest; registry survives app restart. |
| Cancellation | Independently held surgery in a test barrier, sent cancellation before registration, released work and observed terminal CANCELLED state with exactly one original model in registry. No claim of forcibly interrupting an active low-level tensor computation. |
| UI | Reran production React bundle DOM test against live FastAPI: demo → architecture → tensor explorer → scale dry run → apply → history → compare → validation → agent API. Confirmed exactly two registered checkpoints and every sampled transformed value doubled. No mocked HTTP endpoints. |

The visible desktop Chromium executable was nonfunctional in the test
environment (wrapper points at missing binary). Browser binary acquisition
returned an HTTP 403. Thus the DOM integration test and frontend production
build were exercised; actual Chromium visual rendering remains a separate
acceptance check. No screenshot or visual behavior is fabricated.

## Defects identified, corrected and regression-tested

1. DNS rebinding: origin comparison alone trusted an arbitrary Host.
   Added restrictive trusted-host policy; test rejects an adversarial
   matching Origin/Host even on GET.
2. Download overreach: indexed folders could bundle unrelated neighboring
   Safetensors. Export now selects the inspected checkpoint shards;
   independent ZIP test confirms omitted unrelated weights/files.
3. Integer precision: I64/U64 scalar edits and sampled comparisons risked
   coercion through float64. Tests now use exact value 2^53+1/neighbor and I64
   maximum, and runtime exposes exact strings for JS.
4. GGUF resource bounds: per-read caps alone were insufficient; header
   cumulative and tensor identifier caps verify malformed input.
5. Source mutability: runtime adapter now verifies source shard set, byte
   sizes, SHA-256 values and canonical config against the derivative manifest.
   A mutated source or mismatched configuration fails validation rather than
   silently applying derived graph semantics.
6. JSON evaluator: literal placeholder decision was removed after a pilot
   exposed model copying. Final comparison selects new representative cases,
   strict parser rejects duplicate JSON keys, NaN, Markdown fragments and
   malformed outputs.

## Boundaries

- An inferred layer graph and tensor metadata are not proof of forward
  execution. Optional native runtime validation is separate; actual architecture
  surgery changes semantics, so cached-vs-fresh checks and source parity are
  distinct.
- Tensor-value validation and sampled differences do not prove model quality.
  Untrained reduced MoE/compact paths require matched benchmarks and actual
  learning before claiming quality/speed. A grouped MoE all-partition initial
  parity is not permission to drop groups.
- GGUF quantized tensors remain read-only metadata; no unvalidated quantized
  graph surgery. Dynamic runtime dependencies, model family adapters and
  unsupported operations must report clear errors.
- User intent, tool schema, action policy and external authorization are
  distinct. Classifier/LLM outputs and untrusted model files cannot grant
  permission for real actions. The offline routing benchmark never executes
  any tool.
- Browser/desktop, CUDA and audio first-token/first-audio, barge-in and native
  hardware throughput need independent deployment testing.

## Deterministic property probes and optional CI

`python -m unittest discover -s tests -p test_property_checkpoint.py -v`
exercises 48 independently encoded tiny random valid checkpoints with varied
floating/integer/boolean dtypes, scalar and zero-sized dimensions; 132 bounded
malformed header/payload variants; 36 random arithmetic and structural surgery
round trips with exact data and SHA-256 source invariants; another 24 randomized BF16 split/merge/inverse-permutation cases preserve every raw bit including NaN payload and signed zero. The optional official
Safetensors interoperability check adds 48 cases in both read/write directions.
Two deterministic race tests additionally proved that same-size source writes with restored mtime, and an added config sidecar during export, discard both staged derivative and manifest without reverting the external writer. Additional symlink escape, actual >1MiB I64/F32 chunk crossing and intentionally misaligned 13-byte stream-fragment regressions passed. Every random case uses the fixed seed 20261229 and bounded allocations. These tests are
not an exhaustive fuzzing proof; they are repeatable regression probes.

GitHub Actions workflow **Manual verification** (`.github/workflows/verify.yml`)
has only the `workflow_dispatch` trigger. No jobs start automatically on push.
After publishing it, the owner can open repository Actions → Manual verification
→ Run workflow and choose the branch. The initial core job installs the package,
runs unit tests, builds the UI and exercises the production React DOM against
live local FastAPI. Select the optional `native` toggle for CPU-only Torch,
Transformers, ONNX, MCP and scikit-learn tests with tiny local fixtures. The native
job sets offline-model flags and downloads software dependencies, not model
checkpoints. It does not benchmark the official Qwen weights, require a GPU or
assert a visual browser result. This workflow was authored but not dispatched;
local results above remain the verification evidence.

## Real official checkpoint structural export

Using the pinned Qwen3.5-0.8B source, actual API layer-drop export removed middle linear-attention decoder layer 12: 24→23 layers, 873,438,784→851,883,424 serialized parameters (minus 21,555,360), 488→474 tensors. Source checkpoint/config SHA unchanged. **All 474 derivative payloads** compared exactly byte-for-byte with their expected remapped source counterparts. Proposed text-config patch has 23 hidden layers and remapped layer types; source config was not copied as a false executable derivative config. Export took 13.81 s and export plus exhaustive byte checks 22.9 s on this CPU cloud host. See `experiments/real_graph_api_export.json`. Runtime graph execution is separately validated; dropping a layer is intentionally not an equality-to-source operation.

The latest independent property group additionally rejects overflow/nonfinite
config JSON, same-size source writes with restored mtime, source-directory
symlink escapes, and Windows device/ADS output names even on POSIX. Actual
1 MiB-stream boundary edits and intentionally misaligned 13-byte fragments
preserve I64 maximum values and FP32 arithmetic/slices exactly. With the
official Safetensors package installed, all 12 independent property tests
passed, including 48 random valid cases, 132 malformed variants, 36 arithmetic
round trips and 24 BF16 bit-exact structural round trips. Optional native
fixtures and full suite should be rerun when the shared native-model slot is
free; skipped optional tests are not counted as passes.

For the separate pinned Qwen3 small-model candidate, the actual alias-only
export is covered in `docs/qwen3-small-candidate.md`. The 310 retained tensors
were each re-read and compared byte-exactly against the original checkpoint;
the derivative and original file SHA-256 and all config/tokenizer file hashes
were verified. The local source/derivative artifact audit completed 13/13
checks; native load/cache parity remained separately queued at that point.

### Full real graph execution exposed a dtype bug

The actual 24→23-layer official Qwen derivative materialized 831,430,560 native
parameters. The first CPU run declared requested float32 and passed both
prefills, but all six cached-vs-fresh continuation comparisons failed strict
allclose (maximum absolute delta 0.20483, argmax unchanged). This is a failed
correctness gate, not proof of quality. The constructor could honor the
source BF16 config while the adapter skipped the cast when float32 was
requested. The loader now explicitly casts to every requested floating dtype,
validates actual floating parameter dtype, and isolates native model-level
rotary state around fresh probes. The actual tiny BF16 conditional fixture
with requested FP32 passes all cache checks; the full real derivative must be
rerun separately. Keep the failed original report rather than silently
rewriting evidence; a fresh full-model result is necessary for promotion.

**Subsequent actual official-model rerun passed.** With floating parameter dtype
verified as exactly `float32`, the same 23-layer derivative completed 8/8
native candidate prefill/cached-vs-fresh checks; max logit delta
9.179115e−6 versus 0.20483 before the fix. The derivative file SHA was unchanged.
Earlier failed measurements remain in `experiments/real_graph_api_runtime_before_dtype_fix.json`;
corrected runtime report is `experiments/real_graph_api_runtime_report.json`.
No equivalence to the original 24-layer model or quality of the dropped layer
is claimed.
