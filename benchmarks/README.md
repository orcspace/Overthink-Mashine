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

### Frozen expanded training comparison (predeclared)

`generate_reflex_expanded_training.py` authored a new deterministic bilingual
synthetic corpus from the tool catalogue and generic intent categories, without
opening either held-out fixture during authoring. It generates **860 rows**
(430 RU /430 EN): 216 TOOL with explicit tool names, 212 NO_TOOL (including
fragment examples), 112 TALK, 120 CLARIFY, 80 STOP and 120 HANDOFF. Exact normalized
texts are unique within the generated corpus, but many share deliberately
reused templates; these are not 860 independently collected voices.

`reflex_expanded_protocol.json` was frozen with the generator/data hashes and
independent new holdout SHA before that new fixture was inspected. It declares
small original-only vs expanded new-only, same dev-only calibration, fixed
previously dev-selected depth 6, exact-hash cross-set overlap exclusions, and
one-shot scoring of each heldout. Overlap detection only uses normalized text
hashes; expected test labels are not examined before both gates freeze. No
parameter or threshold choice from either heldout is allowed. The original
98 cases have prior evaluation history; the independently authored 108 new
cases are the stronger transfer test, not representative deployed voice data.

Run after obtaining exclusive CPU/RAM access to the same pinned local checkpoint:

    python benchmarks/expanded_frozen_reflex.py --model /models/Qwen3.5-0.8B --independent-cases benchmarks/relay_independent_holdout_v2.jsonl --output expanded-report.json

The runner verifies source hashes, capped features vs full capture and batched
vs single features; each training corpus separately fits its own decision and
nine-tool-name classifier. It calibrates using only the common development set
(after exact overlap removal if any) before heldout extraction/scoring. Exact
arguments require the unchanged finite grammar for the retrieved candidate;
no tool execution, raw activations, backbone changes or weight export.

Actual full98 baseline guard result (`reports/dense_full98_structural_guard.json`):
63 raw TOOL proposals, 18 exact and 45 wrong (33 on non-TOOL cases, 12 wrong
name/arguments on gold TOOL cases). Structural guards blocked 16 wrong and zero
exact: eight non-final, four unknown tools, two invalid app-enum values, one
wrong duration type, one missing mute field. **47 candidates remained, 29 of
them wrong** (20 non-TOOL false proposals, nine wrong tool/args). In particular,
all eight partial-transcript tool proposals were blocked, but every 10 ambiguous
raw false proposal remained structurally valid. This is why typed schema and
finality checks cannot substitute for semantic and authorization checks.

The expanded comparison additionally freezes a development-only recommendation
rule (`reflex_expanded_selection_addendum.json`): minimize non-TOOL false
positives and wrong typed binder proposals, maximize exact binder proposals and
TOOL recall, then decision accuracy; ties prefer small. Both variants' heldout
scores remain reported independently regardless of that choice.

Real depth-six joint rerun (`reports/frozen_qwen_reflex_joint.json`) reproduced
the first decision head metrics exactly. Separate tool-name classifier has
9,225 coefficients/biases and dev-only gate probability .75 / margin .60;
10/10 dev gold names accepted/correct. Heldout 98:

- Raw gold tool-name accuracy: **30/36 (83.33%)**.
- Accepted name candidates on gold TOOL: 25/26 correct (96.15% precision),
  25/36 exact coverage. Decision+name gate: 21/23 exact (91.30% precision),
  21/36 gold coverage (58.33%), two wrong, 75 fallback cases.
- Add the unchanged typed binder for the **retrieved candidate only**:
  3 exact proposals, zero wrong, 95 fallbacks (3/36 gold coverage, 8.33%).
- Separate four-grammar scan after accepted TOOL decision (not retrieval):
  4 exact proposals, zero wrong, 94 fallback (11.11% gold coverage).
- Matched native generation subset of 18: decision+name 2/3 exact, both
  typed binder variants emit nothing (all 18 fallback, precision undefined).

These are inert candidates; tiny observed perfect precision on the narrow
binder is not a safety guarantee. A routing head cannot infer all arguments,
and names for tools outside the four grammar schemas must go to another lane.
The same deterministic model decision metrics repeated on a second extraction
run; p50 fresh-prefix decision latency 120.4 ms, p95 138.4 ms on this CPU host.

### Actual one-shot expanded comparison result

`reports/frozen_qwen_reflex_expanded.json` completed using the pinned native Qwen
checkpoint, capped six-layer representations, CPU FP32 /4 threads. All ten
pairwise normalized exact hash intersections among small/expanded train, dev,
old98 and independent108 were zero; within-set normalized duplicate counts
were also zero. No rows removed. This proves exact-string separation only,
not absence of shared concepts/templates. Capped-vs-full features matched
exactly (relative L2=0); capped batch-vs-single L2=1.29e-6. The two corpus
feature-extraction times were 11.03s (small) and 56.03s (expanded).

The predeclared development rule selected **expanded_new_only** before either
heldout feature extraction. All thresholds frozen on the 60 existing dev
examples (decision p=.95/m=.80 both; name small .75/.60, expanded .90/.80).
The original small head reproduces earlier old98 results exactly.

| Variant / split | Decision accuracy | TOOL recall | Non-tool FPs | Raw gold name | Decision+name exact / proposals | Exact typed proposals / all cases |
|---|---:|---:|---:|---:|---:|---:|
| Small / dev60 | 85.00% | 6/10 | 0/50 | 10/10 | 6/6 | 3/60 |
| Expanded / dev60 | 86.67% | 10/10 | 0/50 | 10/10 | 10/10 | 6/60 |
| Small / old98 | 85.71% | 27/36 | 1/62 | 30/36 | 21/23 | 3/98 |
| Expanded / old98 | 74.49% | 28/36 | 1/62 | 33/36 | 21/22 | 2/98 |
| Small / independent108 | 57.41% | 18/40 | 9/68 | 33/40 | 12/17 | 0/108 |
| Expanded / independent108 | **76.85%** | **36/40** | **12/68** | **38/40** | **28/35** | **0/108** |

Independent transfer result: expanded training increases decision accuracy by
19.44 percentage points, doubles TOOL recall from 45% to 90%, and improves
combined name gold coverage from 30% to 70%. But non-tool false-positive
rate grows from 13.24% to 17.65%; the expanded head is not deployment-safe.
Eleven of the 12 expanded false positives were outside-supported-tool
requests, a clear open-set/scope failure. Both finite typed binders abstained
on every independent108 case, so zero observed wrong typed proposals reflects
zero coverage, not proof of safety. Expanded old98 accuracy also declined,
showing distribution-specific tradeoffs. We do not revise the model, data,
thresholds, binder or dev selection using these final-heldout outcomes.

Architecture implication (hypothesis for a subsequent independently tested
version): an explicit open-set tool-catalogue/scope recognition lane, trusted
schema/confirmation broker, and a language-model fallback remain necessary.
Do not treat the nine-way classifier's forced known-tool name as evidence
that a request concerns supported tools. New training/calibration and a new
unseen heldout are required before claiming any correction. Current winner
remains a candidate router under the predeclared development choice, not an
autonomous action agent.

## Nine-tool grammar scope/typed-proposal gate v2 — blind transfer

`schema_proposal_gate.py`, `schema_gate_evaluate.py` and
`schema_gate_protocol.json` are a separately frozen, **inert** grammar
experiment covering all nine fixture tools. It admits only a final fresh
single-user turn and one complete anchored catalogue command; negated,
corrected, hypothetical, partial, multi-turn, untrusted-origin, ambiguous,
unknown-scope or unsupported values fall back. The gate checks closed typed
schemas; explicit delimited payloads preserve case/punctuation within quotes,
unknown Russian city declension is not guessed, relative paths are constrained.
Unquoted ordinary final sentence punctuation is a delimiter; no generic
free-form intent or argument semantic inference.

Rule development used only existing training/dev examples and an authored
84-case development set (`schema_gate_dev.jsonl`), not original98 or
independent108 test sentences. Its 36/36 gold TOOL proposals were exact and
0/48 non-tool false; the prior 60 dev fixture yielded 10/10 exact and 0/50
non-tool false. This is development performance, not a blind result. The
complete grammar, scoring code, dependencies and dataset hashes were frozen
before revealing the independently authored 120-case blind v3 fixture. No
rule or threshold changed after blind scoring.

Actual `reports/schema_gate_blind_v3.json`: 120 RU/EN cases, 72 gold TOOL,
48 non-tool. Three proposals, two exact, one wrong, 117 fallbacks. Exact
precision 66.67% (Wilson95 20.77–93.85%), gold coverage 2.78%
(0.77–9.57%), 0/48 non-tool false (upper 7.41%), 0/8 expected HANDOFF
false (upper 32.44%). Two exact play-media titles; wrong search-docs proposal
retained descriptive wrapper words around a quoted literal token instead of
extracting just the target. Seven other tools had no proposals; EN one exact,
one wrong, 58 fallback; RU one exact, 59 fallback. All three proposals on
fresh typed-paraphrase category, none from other categories. Exact normalized
hash overlap with each training/dev set and within-blind duplicates were zero;
shared concepts do not make this real deployment sampling.

**Development success did not transfer.** The gate is too narrow to be a
practical general fast-action lane; typed-schema validity does not prove exact
semantic argument grounding, and no non-tool proposal on a tiny sample is not
a safety guarantee. This result is retained without retuning. A subsequent
version must learn semantic slot boundaries and open-set scope on NEW
independent training/calibration and blind evaluation; explicit deterministic
schemas and independent authority/confirmation remain necessary. Wilson
intervals describe this synthetic sample only. No real operations occurred.

## Report provenance audit

    python benchmarks/audit_research_reports.py --checkpoint /models/Qwen3.5-0.8B --raw-full98 /path/predictions.jsonl --output audit.json

`reports/research_provenance_audit.json` recorded **44/44 checks passing**:
streamed real checkpoint SHA, frozen corpus/protocol/schema/binder hashes,
recomputation of stored decision/name/binder metrics, development-only variant
selection, full98 prediction aggregate/structural guard arithmetic, v3 frozen
source/protocol/fixture/report-row metrics, and matched four variants' exact
case IDs. No new model inference, hidden-state extraction, training, threshold
or grammar tuning during audit. Optional checkpoint/raw JSONL arguments are
local artifacts only, never uploaded by this script.
