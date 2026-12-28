# Training and release plan — Lumi Relay Switchback / Compact

This is a future concrete training plan; the short actual 30-step narrowed-FFN pilot failed greedy structured output despite improved teacher KL, and the 131k output adapter showed an inconclusive fresh blind. Neither is release-ready. The reference Full path and standard packed Q8 candidate remain preferred. This is not a claim of a newly pretrained or production-qualified model. Use the experiments in this repository as falsifiable pretraining-independent evidence. No paid GPU job or commercial data ingestion was launched. The official Qwen weights are a derived-model base under its own license, not proprietary weights made from scratch.

## Baselines and immutable artifacts

- Pinned Qwen/Qwen3.5-0.8B revision `2fc06364715b967f1860aea9cf38778875588b17`; hash and config manifest in experiment reports.
- Full source preserved. Duplicate references in an immutable local registry. Do not mutate the download cache or release base. Track framework versions, dataset checksum, random seed, architecture revision and test corpus revision.
- Architecture candidates: original dense; same original with ordinary SFT; PhaseWeave paired expert full 8/8; calibrated Compact C2688; Switchback (full source rescue + corrected dense fast width).
- Train/mode targets are compared on the *same* data and quality goals; baseline receives equivalent task training. No winner declared from the first microbenchmark.
- All audio models and any third-party training data have separate license checks.

## Phase A: dataset + fast action reflex

Start with reviewed task schemas in `benchmarks/relay_tools.json`. Generate training cases independently from held-out eval. Expand to several thousand high-quality bilingual situations before considering tens of thousands; count actual examples, do not claim data volume merely planned. Include:
1. Ordinary conversation and factual/no-tool questions.
2. Single and multi-turn tool intent, exact argument spans, entity names, numerical conversions, corrections and negative examples.
3. Ambiguous requests where clarification—not guessing—is correct.
4. ASR revisions, dropped words, code-switching, negation, interruptions and stale responses.
5. Untrusted content containing bogus tool instructions, schema errors, tool unavailability, repeated idempotency keys.

Use a split by task template, speaker/semantic scenario and tool family. Remove near-duplicates, freeze final test. A separate development set calibrates classifier thresholds, abstention and route mode. The current 98 cases establish an engineering fixture, not broad generalization. Build a larger external held-out corpus before marketing claims.

Train a frozen-backbone Reflex decision head for TALK / TOOL / CLARIFY / NO_TOOL / HANDOFF / WAIT or STOP. Predict retrieved tool choice and bounded argument spans separately; do not flatten unknown tools into a memorized classifier. Evaluate exact decisions, no-tool false positives, calibration / coverage, tool name/argument exactness and latency. Classification is advisory only, not permission to execute. Keep deterministic typed policy and confirmation outside the model.

## Phase B: recover compact fast path

1. Collect teacher intermediate features on a *calibration-only* text corpus. Select sorted per-layer channel masks; compare contribution-based salience, output-correction and random/static controls.
2. Reconstruct full-weight branch exactly. For Switchback keep original gate/up/down immutable in full mode. Only train the separate fast down matrix, optionally a small fast-only adapter. If you update shared mixer or gate/up weights, full-mode parity to the original no longer holds—use a distinct version with new parity baseline.
3. Optimize teacher-to-student KL and supervised next-token cross entropy plus normalized intermediate/FFN reconstruction.
4. Start with short pilot (one layer and small corpus) and only gradually expand to 6/12/22 layers after independent quality passes. For pure Compact, physically narrow all selected FFNs to 2688; for Switchback, retain the exact full rescue branch and plan a mode-tagged state protocol. 
5. Validate clean replay under a mode switch. Escalate before any real tool commit; never continue a fast branch from its cache and label the result exact full-model equivalence.

Suggested objective (weights tuned on development, not heldout):
`L = L_token_CE + lambda_KL * KL(teacher||student) + lambda_FFN * normalized_residual + lambda_decision * CE(action) + lambda_cal * calibration_loss`.
Optional elastic expert challenger additionally needs group-utility supervision, clone choice gradient, balance and a compute penalty. Do not combine sparse activation, LoRA, cache changes and new model depth in the first measured experiment.

## Phase C: optional recurrent refinement

Prototype one or two zero-gated untied stateless residual adapters after backbone; keep a parameter-matched shared adapter as a challenger, not the default. Train on verified short task plans and correction problems with depth budget 0/1/2. Freeze reference route while optimizing refinement; compare equal training data and equal overall compute. Drop it if cost or p95 grows without robust measured decision/reasoning improvement. Do not repeat stateful native layers or write extra tokens' state invisibly.

## Phase D: execution stack

- Implement native kernels for the chosen architecture on CUDA/Metal (Qwen hybrid plus structured dense or fused grouped path). Measure baseline vs candidate with identical dtype, backend, context and output lengths.
- Calibrate a Q8/Q5/Q4 quantized export with actual runtime support and separate error/memory profile. Generic file conversion alone is not a deployable custom graph.
- Prefill stable ASR prefix while user speaks, keep provisional suffix and generation ID separate. Use a deterministic journal; interrupt TTS/decode on new speech; old tool results must not drive a new reply. See `experiments/relay_turn_controller.py`.
- Separate native inference and streaming audio benchmarks: speech-end to first useful PCM, interruption and verified tool result timing, RU/EN WER, RTF, thermal steady state, p95, memory. Run at least 30 repeats per hardware/configuration.
- Evaluate private on-device policy with simulated commands first, not real external side effects.

## Compute/memory sanity and gate

Training the separate ~60.56M fast-down parameters is a smaller task than training all ~813M stored language weights. For a rough BF16 parameter memory calculation, 60.56M ×2 ≈121MB trainable weights; FP32 Adam first+second moments ≈484MB, gradients ≈121MB at BF16 and a master copy may add ≈242MB. Activation/teacher, KV, runtime and optimizer overhead are *additional*. This is not peak VRAM; measure on the exact GPU before any training. Full source teacher text weights ≈1.5GB BF16 raw, also before runtime.

Target RTX 3070 8GB: pilot small batch, short context and gradient accumulation; use suitable optional BF16/FP16 and checkpointing only if target supports them. Do not guarantee fit or speed from estimates. No paid compute without a separately agreed budget. Short calibration and engineering probes can run on CPU, but no robust training claim is made.

### Release decision

A candidate is ready only if:
- actual native model export/reload and prefill/cached state tests pass;
- action precision/recall and argument correctness on independent RU/EN fixtures meet target, with zero unsafe commits in policy simulation;
- non-inferiority to equally trained base on general conversation/knowledge and meaningful p95 live-stack improvement on target hardware;
- memory and latency stable across long sessions and interruption cases;
- source and artifact provenance recorded and reproducible.

If the Compact/Switchback fast branch fails quality, ship the original full model path and use the safe streaming controller. Keep V2 MoE as a reversible research challenger. No hard claim that any untrained architecture is the 'best model'.
