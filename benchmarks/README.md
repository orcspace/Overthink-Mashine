# Relay Live v0 — offline model routing benchmarks

## Held-out fixture

The repository contains 98 synthetic held-out cases: 49 Russian and 49 English.
Categories: direct tool calls, conversation, explicit non-action/negation,
ambiguity, corrected commands, cancel/stop, untrusted tool-output instructions,
partial ASR and out-of-scope escalation. The transcript and decision are defined
independently for every case. The tools are fictional closed fixtures; they
grant no permission to use tools. None of these benchmark scripts executes an
external action.

- relay_live_cases.jsonl: 98 held-out test prompts and expected outputs.
- relay_tools.json: explicit decisions, typed arguments, normalization and stage policy.
- reflex_training.jsonl: 230 independently authored decision examples used only for fitting.
- reflex_dev.jsonl: 60 independently authored development examples used only to calibrate abstention/margins.
- Exact normalized text overlap across training/development/held-out: zero;
  all sets are small and synthetic and were written by one author, so this
  does not demonstrate population-level generalization.
- The held-out suite must not be used to train or tune thresholds.

## Evaluator

From repository root:

    python benchmarks/evaluate_relay.py
    python benchmarks/evaluate_relay.py --predictions predictions.jsonl --require-complete --output metrics.json

The first command validates the fixture only. Prediction format, JSONL:

    {"id":"en-tool-02","decision":"TOOL","tool":"set_volume","arguments":{"percent":27},"latency_ms":402.5}
    {"id":"en-no-01","decision":"NO_TOOL","latency_ms":215.9}

The evaluator checks exact action, decision, tool name, typed argument values
and schema, no-tool false positives, missing/duplicate/unknown IDs, and
language/category breakdowns. No-tool false positives include any TOOL prediction
on a non-tool expected case, even invalid tool arguments. Missing rows are
failures, not abstentions. p50/p95 are calculated from supplied valid nonnegative
latencies; they are not independently measured by the evaluator. Oracle rows in
unit tests verify scoring only and are NOT model scores.

## Optional genuine model benchmark

Use an existing local official Qwen Safetensors folder with config/tokenizer.
The restricted runtime loader disables remote code and pickle. Model download
is not performed by this runner.

    python benchmarks/run_relay_baseline.py --model /models/Qwen3.5-0.8B --threads 4 --limit 3 --predictions pilot.jsonl
    python benchmarks/run_relay_baseline.py --model /models/Qwen3.5-0.8B --threads 4 --warm-up --predictions full.jsonl
    python benchmarks/evaluate_relay.py --predictions full.jsonl --require-complete --output full-report.json

Greedy, seeded, strict output JSON. Raw generations retained in the prediction
file for audit. Invalid JSON is not silently repaired. Wall-clock timing includes
tokenization, prefill and generation, excluding model load/warm-up. These are
text routing tests, not end-to-end audio measurements. The prompt changed once
during an initial pilot when a placeholder enum was copied literally; the
corrected prompt enumerates full JSON literals. Any pilot prompts seen during
that correction must not be treated as pristine held-out examples.

## Reflex lane experiments

Simple low-latency classifier, NOT a language model or an argument generator.
Dependencies: NumPy, scikit-learn. Run:

    python benchmarks/reflex_benchmark.py --output reflex_fixed.json
    python benchmarks/reflex_calibration.py --output reflex_calibrated.json

The first records fixed predeclared conservative thresholds. The second selects
thresholds using ONLY the 60-case dev split, with objective minimize false
positive tool intents then maximize recall; ties prefer stricter gates. It
evaluates held-out once. The classifier sees the latest user utterance only,
never retrieved data; partial transcript is blocked from TOOL. Aggregate
observations:

- Fixed thresholds: 59.18% decision accuracy, 3/36 TOOL recall (8.33%),
  0/62 non-tool false positives, 51.02% abstentions.
- Calibrated lexical: 70.41% decision accuracy; 16/36 TOOL recall (44.44%),
  16/18 precision (88.89%), 2/62 false positives (3.23%), 35.71% abstentions.
- Important: zero development false positives did NOT generalize to zero
  held-out false positives. A high-confidence predicted TOOL is never enough
  to execute anything. The head should be used only for candidate routing,
  with abstention, argument validation and authorization broker.

A separate inert risk policy in reflex_calibration.py illustrates independent
final-utterance/typed-schema/risk/owner-confirmation conditions. Unknown risk
never means safe, and model-emitted confidence never acts as approval.

## Optional frozen Qwen decision head

    python benchmarks/frozen_qwen_reflex.py --model /models/Qwen3.5-0.8B --output qwen-head.json --depths 6,12,24

Fits lightweight classifiers only on frozen representations at decoder depths
6/12/24, calibrates thresholds and chooses depth only on dev, evaluates held-out
once, and separately measures single-prefix classifier latency for a capped
decoder path. Runtime uses native Qwen text model, no LM logits or autoregressive
generation. Train/dev feature extraction batches real prefixes and tests parity
against single examples. The capped-depth experiment uses a dedicated model
instance without cached history, restores modified layer-limit config, and
validates captured-vs-capped representation agreement; it is not proof of
cache-correct early exit during generation. It does not lower loaded parameter
memory or constitute a production model. Only aggregate metrics are persisted;
hidden states and weights are NOT saved.

All scripts preserve stage and labels, never execute tool calls, and distinguish
measurements from proposed architecture objectives. Actual tool success requires
separate integration tests with trusted schemas, explicit authority, idempotency,
barge-in/cancellation and measured first audio on target hardware.

For a reporting-only comparison to generated routing, the calibrated and frozen
head reports also include the exact same 18 cases (second case in each of nine
category × two language buckets; no threshold or depth tuning on the subset).
On that subset calibrated lexical decisions were correct on 14/18 (77.78%),
with 3/6 TOOL recall, 3/3 precision, 0/12 non-tool false-positive intents and
6/18 abstentions. This is a **decision-only** metric, not tool-name/argument
accuracy. The full 98-case evaluation is still the primary lexical result.
Even zero observed false positives in a small synthetic set do not establish
an operational safety guarantee; hardware, distribution and human authorization
remain separate evaluation gates.

### Supplementary paired text-noise diagnostic

    python benchmarks/reflex_noise_diagnostic.py --output reflex_noise.json

Uses the **same 98 source utterances** with the same independently calibrated
lexical thresholds. Does not tune on any altered utterance. With leading
language-specific disfluency fillers, opposite-language discourse prefixes, or
one synthetically omitted character in a letter-only word of at least five
letters (93/98 changed), the measured decision accuracy / TOOL recall / false
positive counts respectively were 66.33% / 33.33% / 1 of 62; 68.37% / 38.89% /
1 of 62; and 69.39% / 44.44% / 1 of 62. No new false-positive IDs were observed
in these perturbations compared with clean, but lower recall under fillers is
important. These measurements retain intended labels; corrupted utterances may
be genuinely ambiguous and abstention can be preferable. Results are paired,
not 392 independent test cases, and are not a measured microphone, ASR error
rate, word error rate or voice latency benchmark.

### Actual native Qwen decision-head result

Official Qwen/Qwen3.5-0.8B checkpoint pinned at
`2fc06364715b967f1860aea9cf38778875588b17`, native Transformers 5.3.0,
CPU FP32 with four Torch threads, seed and classifier random state 2026.
See `reports/frozen_qwen_reflex.json` for checkpoint and split SHA-256, exact
metric denominators, calibration and device/dtype. All 852,985,920 unique
loaded parameters remained in memory. Only 6,150 classifier coefficients /
biases per depth are fit; no backbone parameters changed. Features are the last
valid text-prefix token, without an autoregressive LM head or cache.

Development-only calibration chose depth 6 (probability ≥.95, margin ≥.80),
score on heldout 98:

| Depth | Decision accuracy | TOOL recall | TOOL precision | Non-tool FPs | Abstain | Fresh prefix+classifier p50/p95 |
|---|---:|---:|---:|---:|---:|---:|
| **6** | **85.71%** | 27/36 (75%) | 27/28 (96.43%) | 1/62 | 11.22% | 117.36 / 135.60 ms |
| 12 | 61.22% | 0/36 | undefined | 0/62 | 40.82% | 228.87 / 296.02 ms |
| 24 | 63.27% | 0/36 | undefined | 0/62 | 38.78% | 540.64 / 640.74 ms |

Depth 12/24 selected maximally conservative gates on dev and emitted no TOOL.
Their zero false positives mean no coverage, not proof of a superior classifier.
Depth 6 produced one false-positive intent on an English negated/hypothetical
case even at its conservative gate; it is a candidate router, never execution
permission. RU subset decision 89.80%, EN 81.63%. On the exact 18 generation
comparison subset, depth 6 decision-only accuracy was 83.33% (15/18), 4/6 TOOL
recall, 4/4 precision, zero non-tool FPs and 3/18 abstentions. The wider 98-set
result remains primary and no head emitted actual tool names/arguments.

Actual extraction: batch size 8 verified vs separate single examples (maximum
relative L2 <1.5e-6); all capped-prefix features exactly equaled those captured
from full native passes (relative L2 = 0 at all three tested depths). Train/dev/
heldout full-depth batched feature extraction took 43.1/12.4/19.4 seconds. Latency
numbers above are separate single-prefix fresh CPU tests of six utterances,
including tokenization, capped native decoder and classifier, excluding model
load, cached generation, ASR/TTS and real action. The full model stays loaded;
this is neither a memory-reduced model nor validated streaming cache exit.

For the tool-catalogue follow-up, `reflex_tool_training_labels.jsonl` manually
labels only the existing 60 training TOOL examples in the nine-schema fixture
(open_app 16, volume 10, timer 8, note 6, remaining five tools 4 each). The
separate tool-name head is trained at the decision head's dev-selected depth;
its probability and margin thresholds are calibrated only on development gold
TOOL names to minimize wrong accepted names then maximize exact names. The
held-out tool name is used only in scoring. A combined proposal requires the
existing accepted TOOL decision and an accepted retrieved name; the typed
binder may parse **that candidate only**, not try other tool grammars to rescue
an incorrect retrieval. A separate four-grammar scan comparison is labeled as
such. All are inert proposals in a small synthetic catalogue; no free-form
argument generator, external effects, production authorization or hardware
throughput claim. `frozen_qwen_reflex.py` reruns the same decision experiment
before scoring the tool head, and preserves only JSON metrics/candidate IDs,
not checkpoint weights, activations or fitted classifier weights.

The same paired lexical noise diagnostic also measures the unchanged finite
four-grammar binder gate: clean 3 exact proposals, 0 wrong, 95 fallbacks;
all three text perturbations yield zero typed proposals (98 fallbacks each).
This is a useful safety/coverage tradeoff but a clear limitation for spoken
fillers, code-switching, and recognition errors. No binder rules were retuned.

### Structural guard audit on raw model predictions

    python benchmarks/policy_guard_diagnostic.py --predictions full.jsonl --output guard-report.json

No free-form content inspection or labels are used in gating: final stage,
latest origin user, known catalogue tool and strict typed arguments only. The
report measures raw wrong proposals, blocked wrong and exact proposals, and
remaining structurally eligible candidates. A semantic false-positive proposal
can still pass all structural guards; independent risk/authorization broker
remains required, and neither gate result nor confidence executes anything.
The fixture lacks trusted generation/revision IDs, real confirmation state and
risk tiers, and its latest message is always user; stale/ownership or origin
safety are not established by this audit. This is distinct from raw model
accuracy and does not change or repair generated outputs.
