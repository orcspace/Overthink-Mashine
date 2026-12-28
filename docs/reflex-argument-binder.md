# Reflex argument binding: abstain-first prototype

The semantic intent model and argument binding are separate. An upstream classifier
can nominate a TOOL decision and candidate tool. `bind(case, decision, tool, spec)`
returns typed data only when the utterance is a final fresh user turn, a complete finite
grammar matches, and the fixture schema validates every field. Unsupported syntax,
wrong candidate, partial ASR, context-sensitive corrections, multiple commands,
negation, ambiguous values, and out-of-range values fall back to clarification or
the language-model lane. There is no execution or authorization.

The grammar deliberately covers only four synthetic fixture schemas: `open_app`,
`set_volume`, `set_timer`, `toggle_mute` (English/Russian). Free-form arguments,
weather, search, notes and files are not supported. Finite grammar is not equivalent
to general semantic parsing; a successful parse is still only a candidate. The
transactional turn controller must independently fence generations, enforce finality,
check tool policy/approval, and commit once.

## Frozen evaluation

Rules were authored from the training fixture, checked against the development
fixture, and frozen before opening the held-out fixture for evaluation. Rule source
SHA-256: `be671e1cda3cddb5e49caa54c5280e9bf0fd253ee529d64a3866aa16e694b7f6`.
The stress evaluator assumes a TOOL prediction for *every* case and tries all four
candidate tools, then scores exact tool/typed-argument matches. This is not measured
end-to-end classifier+binding accuracy; actual coverage is lower if upstream abstains.

| Set | Cases | Supported gold TOOL cases | Exact candidates | Wrong emissions | Supported coverage | Emission precision |
|---|---:|---:|---:|---:|---:|---:|
| Development | 60 | 6 | 6 | 0 | 100% | 100% (6/6) |
| Held-out | 98 | 22 | 6 | 0 | 27.27% | 100% (6/6) |

Held-out full-scan p50 25.0 µs, p95 97.0 µs on this host; this excludes any ASR,
classifier, model inference, TTS, authorization, permissions, and actual action.
Tests: 5/5. Tiny samples and synthetic fixtures do not establish production
precision/safety, and low coverage is an explicit tradeoff for abstention.
No held-out rule tuning was conducted.

Reproduce:
```sh
python -m unittest discover -s tests -p 'test_reflex_argument_binder.py'
python benchmarks/reflex_argument_binder.py --cases benchmarks/relay_live_cases.jsonl
```

## Joint decision + argument gate

On the unchanged 98-case held-out fixture, composing the lexical classifier's TOOL
decision with exactly one typed binder match produced:
- Existing fixed probability/margin .80/.25: 3 TOOL decisions, zero joint proposals,
  0/36 gold tool coverage; precision undefined.
- Existing dev-calibrated .50/.35: 18 TOOL decisions, 3 exact joint proposals,
  3/36 (8.33%) gold tool coverage, 3/98 overall cases, zero wrong emissions, 95
  fallbacks (precision 3/3).

Neither threshold nor grammar was retuned. This demonstrates a narrow fast path,
not a general assistant. The normal model/clarification lane remains essential.
Reproduce via `python benchmarks/reflex_joint_gate.py`. The full report includes
per-case proposals and classifier/grammar measurements.
