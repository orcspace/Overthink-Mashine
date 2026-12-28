# Research decision ledger

The objective is not highest synthetic score or most complex network. Choose the
least risky architecture that improves actual RU/EN voice and action quality
within an approximately 1B language-core or explicitly counted whole-stack budget.

| Candidate | Actual evidence | Decision |
|---|---|---|
| Original Qwen3.5 conditional | Native 873.44M stored including vision/MTP; 98 text tool cases, 33.67% exact action and 53.23% non-tool false proposals | Reference, never permit raw generated actions |
| Text-only Qwen3.5 Full | 752.39M stored; 320/320 exact payloads, actual full native 4/4 exact logit parity (delta 0) | Preferred text backbone for voice-first product; test real audio/device separately |
| PhaseWeave 16/8 | All 8 groups preserve logits; 6/4 groups worsen syntax/task quality, CPU full slower | Reversible research control; do not ship as latency feature |
| Uniform C2688 / Switchback | Full exact on sampled inputs; Fast approximate, 1.096x vs its own Full only, not faster than baseline | Research, disabled until independent quality and target device gates |
| Heterogeneous FFN | Dev layer-local proxy −47.5%, unchanged active width; heldout max logit drift worsens, text generation poor before training | Reject current challenger: real 30-step distillation produced 18/18 invalid; Full digest/parity preserved |
| C3072 end-to-end sensitivity | 110 actual per-layer candidates, exact restore, dev joint KL −35%, physical717.79M; heldout NLL worse and matched18 exact1/18 hetero vs4/18 Full | Strict-size challenger rejected for release; near-1B Full retains quality |
| Frozen early Reflex6 | 84/98 decision vs 45/98 zero-shot generation; lower non-tool false proposal count | Advisory routing only; no direct args or cache |
| Expanded Reflex | New 108: decision 76.85%, TOOL recall 90%, but 12/68 non-tool FP and out-of-scope collapse | Improve scope and abstention; no automatic action |
| Nine-tool closed grammar | Blind 120: 3 proposals, 2 exact, 1 wrong, 117 abstained | Only narrow explicit command patterns; not free natural-language action |
| Qwen3-0.6B dedup | Original runtime did not tie identical aliases; derivative ties 596.05M and 4/4 exact logits, but full98 exact20/98 and 44/62 false TOOL | Valid strict-size export, lower raw tool quality than Qwen3.5; not default |
| Full INT8 layer | Numerical reference residual 1.58%, much smaller bytes, not native speed | Native dynamic INT8: 1.64x prefill median, 1.38x cached decode median but own cache-vs-fresh 27.5% L2. Reject dynamic variant; fixed-weight dequantized numerical control restores cache consistency and 16/16 top1, no packed speed claim |
| Native packed Q8 (llama.cpp) | Direct811.84MB export, 98/98 tokenizer IDs, cache2/2 exact, full98 exact33/98 same as reference; CPU fixed decode20.91 tok/s | Preferred packed backend candidate on tested CPU, independently qualify hardware and application policy |
| Learned BIO slots | Frozen blind72: 12/15 exact proposals, 3 errors, 57 fallback; 1/36 non-tool FP; sign loss and mute polarity | More promising than narrow grammar but not direct execution; validate grounded spans and abstain |
| Voice | Real Whisper tiny offline WER EN26.09%/RU36.36% on six examples; GigaAM and Piper actual selection/budget | Benchmark causal/stateful GigaAM on real commands; no direct action from ASR |
| Control plane | Native cache correctness tests; 19 in-memory turn controller tests; durable SQLite journal prototype | Apply independently of language model; no external exactly-once claim |

The current architecture is a reference implementation plan plus component experiments,
not a new pretrained model trained from scratch. Quantization is storage/compute optimization,
not parameter-count reduction. A response must never claim an effect before verified tool results.

## Reproducible workflow

1. Pin input checkpoint and dataset SHAs. No model-supplied code, private samples or
   unreviewed weights uploaded.
2. Test exact byte-level mapping and native fresh/cached behavior before measuring quality.
3. Choose configuration on train/dev, freeze a model and evaluation protocol. Retain independently
   authored blind sets for one-shot validation; never retune after examining them.
4. Report both precision and coverage; an always-abstaining decision has zero successes.
5. Compare same prompts, dtype, runtime and target machine when the goal is latency. Distinguish
   prefix-only head from full text generation, component ASR/TTS from audible end-to-end latency.
6. Keep shipping defaults independent of failed experimental branches. Commit verified code and
   aggregate reports; preserve original weights and derivative lineage.

See [Russian architecture report](FINAL_ARCHITECTURE_RU.md), [full design](relay-design.md),
[voice model budget](voice-model-budget.md), [native cache budget](hybrid-cache-budget.md),
[durable control plane](durable-tool-journal.md), [training plan](training-plan.md).
