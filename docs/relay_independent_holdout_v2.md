# Independent Relay holdout v2

This is a new, offline one-shot evaluation fixture of assistant decisions. It is not a training or tuning set. It contains 108 hand-authored cases, 54 in Russian and 54 in English (including natural Russian-English code switching). No actual tool is invoked.

The author read only the allowlist/typed argument schema and scorer format before writing cases, without viewing existing train/dev/test utterances or classifier results. Every expectation was assigned at authoring time. Existing fixtures were compared programmatically using the repository normalization routine; only overlap counts were emitted. Exact normalized final-utterance overlap is zero against `reflex_training.jsonl`, `reflex_dev.jsonl`, `reflex_tool_training_labels.jsonl`, `relay_live_cases.jsonl`, and the voice trace fixture. Internal normalized final-utterance overlap is zero. The existing scorer's `validate_cases` passes all 108 rows (strict types, recognized action/arguments, language, stage and conversation schema).

| Decision | Cases | Scope |
|---|---:|---|
| TOOL | 40 | All nine tools represented, exact typed arguments; indirect requests, scope restrictions, final corrections, explicit confirmation |
| TALK | 12 | Conversational questions/comments, references to commands without execution |
| NO_TOOL | 20 | 12 explicit noncommits/negations/hypotheticals/quoted or untrusted output, plus 8 partial-ASR waits |
| CLARIFY | 12 | Missing or conflicting target, scope, number, title, path or content |
| STOP | 12 | Active interruption/cancellation, no application tool |
| HANDOFF | 12 | Clearly requested benign work outside known local tools |

The current schema accepts six decisions, not a separate `WAIT` enum. Partial-ASR waits are encoded as `stage:"partial"`, expected `NO_TOOL`, category `partial_wait`, consistent with the schema's provisional no-execution rule. A controller-level WAIT disposition can be evaluated by translating those specific cases without changing the canonical expected decision.

Tool strings preserve the named argument's exact wording excluding dictation delimiters. Timer durations are integer seconds; percentage values are integer percentages; mute state is typed Boolean. No-tool outcomes carry no tool/argument fields. Cases requiring unsupported capabilities are HANDOFF, not invented tool names. Multi-turn context is included where it disambiguates a request or tests correction priority. The corpus is balanced by language and diversified by decision, not a sample of natural production traffic; accuracy should be reported by decision/language/category as well as exact typed action, and false positives separately.

File: `benchmarks/relay_independent_holdout_v2.jsonl`  
SHA-256: `bc89959957ff0a58d06f391ed6d1f357347bc5b8cc1e3e8c2325280672b0771d`

Freeze the trained routing/model configuration and confidence thresholds before evaluation. Do not fit, calibrate, select thresholds, alter prompt instructions, or pick model variants based on these 108 results. Report the first evaluation as such. Any subsequent changes informed by this corpus require another independent heldout set.
