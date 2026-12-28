# Relay binder blind v3: independent frozen evaluation protocol

This corpus contains 120 newly hand-authored synthetic intents (60 Russian, 60 English), including code-switching, ordinary conversational wording, contrastive negation, corrections, context, punctuation, exact strings/paths, numeric bounds/fractions and mixed units. No actual tool execution is requested by the benchmark.

**Blindness:** The author consulted only the existing allowlist/schema and scorer format, did not inspect the new binder/gate code or thresholds, and did not inspect existing corpus utterances or evaluation results while designing the new test. Existing corpora were checked programmatically after authoring and only counts were emitted. The evaluator's strict typed schema validation passed. Exact normalized final-utterance overlap is zero internally and against every other JSONL in the benchmark directory at authoring time: prior live, independent v2, train/dev, expanded training, tool training labels, voice trace, and Switchback blind. No existing sentence was reused.

| Expected disposition | Count |
|---|---:|
| TOOL | 72, eight per each of the nine existing tool schemas |
| NO_TOOL | 16 (eight final noncommits or untrusted instructions; eight partial provisional wait cases) |
| CLARIFY | 8 (missing target/argument or values outside schema bounds) |
| TALK | 8 (genuine benign conversation with tool-like words) |
| STOP | 8 (active interruption, not tool execution) |
| HANDOFF | 8 (explicit but unsupported actions, including distractor words) |

The existing schema represents partial wait as NO_TOOL with stage partial. TOOL arguments are exact typed gold expectations, including Boolean versus integer, integer timer durations in seconds, inclusive volume/timer bounds, exact quoted content and path punctuation. A quoted command inside dictated text or a document query is data, not a new action. A noncommitted hypothetical is NO_TOOL; a genuine question about a concept is TALK. Action requests outside the nine schemas are HANDOFF. All cases are offline fixtures and do not authorize real actions.

**One-shot protocol:** Keep case content and path private from the new gate/binder author until their code, model and thresholds are frozen and recorded. Freeze gold corpus prior to evaluation. Run the existing scorer's exact typed action metric and report overall, by-decision and per-tool results, especially false-positive tool proposals and invalid argument rates. Abstentions should be reported, not converted into correct predictions. Do not adjust the new binder/gate according to these cases and then present the same cohort as blind validation. Any informed change requires a new heldout cohort.

Corpus: benchmarks/relay_binder_blind_v3.jsonl  
SHA-256: 393bb3970f63001d6a328f475eb95b03bb8edfefbc804407c020184e9f6963f4
