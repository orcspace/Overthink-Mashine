# Lumi Relay: PhaseWeave / Switchboard research architecture

**Decision in progress:** the architecture is a design hypothesis informed by actual checkpoint surgery and independent experiments. A successful numerical parity test does not prove the trained derivative is faster, smarter, or production-ready. The target is a reliable offline-capable Russian/English voice assistant performing interactive conversation and structured computer tools on consumer hardware, with a language-core budget close to 1 billion parameters.

## 1. Non-negotiable design constraints

- Preserve real pretrained Qwen3.5-0.8B text weights and tokenizer at the first surgery. Six groups of three Gated DeltaNet layers and one gated full-attention layer already provide hybrid attention; replacing their state and RoPE casually creates a different, untrained model.
- Model is for live conversation. Measure actual speech-end-to-first-audio, interruption delay, verified tool accuracy and p95, not only FLOPs or token/s.
- No execution based on an unstable ASR partial. A caller-controlled turn generation ID fences old audio, predictions, and pending tool results.
- Keep underlying attention/cache semantics independent of reasoning depth. One committed model token advances each native recurrent state and KV cache exactly once.
- Text-core parameter budget excludes ASR/TTS and optional vision/MTP; explicitly count all components when budgeting total product memory. This is not a pretrained speech-to-speech model.
- Public result contains source code and aggregate experiments, not model weights, tokens, private voice or conversation data.

## 2. The reference backbone

Verified official configuration: 24 decoder layers (18 Gated DeltaNet, 6 gated full-attention/GQA), hidden width 1024, SiLU gated FFN width 3584, tied 248320-token input/output embedding, GQA 8 query / 2 key-value heads of dimension 256. Actual serialized source header (prior verification): language 752,393,024; vision 100,592,896; MTP 20,452,864; sum 873,438,784. A runtime omitting MTP loads 852,985,920 with vision.

Each dense FFN contains 3 × 1024 × 3584 = 11,010,048 scalar parameters. Partition corresponding gate/up rows and down columns, not just one tensor. Because the down projection is linear in partition outputs, an all-group sum holds under exact arithmetic.

## 3. PhaseWeave v1: parity control

Four groups of 896 channels, two independent expert copies per group. One alternative from each of four groups is selected. At initialization the two alternatives are identical. All 16 legal route configurations therefore preserve the complete original dense function (floating-point rounding remains). Arbitrary global top-4 does **not** have this property; it could omit entire original partitions.

Previous actual CPU FP32 test: Qwen3.5-0.8B official weights, 6 and 12 FFNs converted, two short RU/EN prompts each prefill and one cached decode. 4/4 comparison checks; argmax agreement 100%; 12-layer loaded parameters 985,204,812 and maximum absolute logit difference 1.4066696e-5. These narrow probes establish parity only, not evaluation quality or a trained release.

A 12-layer expansion is a useful safer pilot and ~1.006B serialized including optional vision and MTP. It increases total capacity with equal original active FFN width. It cannot inherently accelerate the base model.

## 4. PhaseWeave v2: elastic paired experts (research candidate)

Keep first and last FFN dense. In the 22 middle layers, split each original FFN into eight groups of 448 channels. Duplicate each partition into two experts: 16 stored, at most eight active alternatives. Each group has a two-way router (16 outputs). Eight additional independent group-utility outputs predict which groups remain active. A 24-output router per layer (16 partner logits + 8 utility scores) separates the two decisions. For parity conversion every group must remain active; subsequent group-dropping is not exact and is gated by task calibration.

| Mode | Groups active per converted FFN | Width | Nominal active language weights |
|---|---:|---:|---:|
| Fast | 4 / 8 | 1792 | 631,823,168 |
| Conversational | 6 / 8 | 2688 | 692,378,432 |
| Full | 8 / 8 | 3584 | 752,933,696 |

Stored text parameters for 16-output clone routing: 752,393,024 + 22 × (11,010,048 + 16,384) = 994,974,528. Adding 8 independent group-utility outputs costs 180,224 more, yielding **995,154,752** before loop or action heads. The exact tested prototype has the 16-output router; the extra utility outputs are proposed, with separately calibrated experimental routers. Calculated nominal active weights include tied vocabulary matrix; actual memory traffic differs with kernels and caches. Even the strong fast setting saves only ~16% of baseline nominal text parameters. A theoretical 1.19× bandwidth ratio is **not** a 1.3× real device speed guarantee. Dynamic dispatch can erase it.

Training protocol: preserve full group's parity; then use frozen teacher with KL on logits, intermediate FFN/output loss, group budget penalty, router supervision and task-specific SFT. A cloned expert has no specialization initially. Gate gradients and load balancing need explicit tests; no hard-coded mythical expert roles. Use a calibrated residual-error/decision-risk proxy, not raw softmax confidence. Learn to fail back to the full group budget *before* the token's native mixer is committed. Use fixed mode per utterance first to avoid unpredictable p95; evaluate token-level mode separately.

**Group selection experiment:** the oracle minimizes the output residual of omitted groups, not only their norms; group contributions may cancel. It is a diagnostic, requiring complete group outputs, not a runtime fast path. A learned ridge/low-rank router must predict good subsets from inputs without paying the dense FFN cost. Report held-out normalized reconstruction residual vs fixed and random routes, equal-width dense student, and full-group model. Measure real prompts and independent full-model logits, tool outcomes, perplexity, and device latency before release.

## 5. Switchboard: dual-path execution (preferred production direction if validated)

Do not demand that a 1B autoregressive generator handles every basic tool command by generating a long JSON string. Train a small decision head with explicit TALK, TOOL, CLARIFY, NO_TOOL, HANDOFF, STOP/REVISION classes and retrieved allowed tool candidates. It reads the final stable hidden representation, scores a bounded tool catalogue and extracts typed slots from stable ASR/text. Use deterministic validation and parsing for simple slots, and a constrained decoder for harder slots. Stop and externally consequential actions need independent application policy; decision labels are proposals.

This saves not only FFN compute but also potentially repeated projection into the full 248k vocabulary for straightforward actions. The tied output matrix is 254,279,680 weights. Bypassing repeated full vocabulary passes for a calibrated, unambiguous action may yield far more useful latency improvement than granular MoE on its own. It must be benchmarked against baseline because action errors are more important than token latency.

Use a small learned bottleneck, e.g. 1024→128→6 decision categories plus tool retrieval/slot heads. Keep below ~2M parameters for the combined head, with dynamic tools supplied as data rather than one hard-coded label per tool. V2 with utility head and loop totals 996,335,425 before Switchboard; with ≤2M head budget stays under 1B language-core weights. Direct head calls require stable committed utterance, exact schema, confidence calibration and appropriate confirmation; unknown or complex cases fall back to regular LM generation / clarify / larger model.

## 6. Adaptive Relay Loop

A residual cache-free refinement module after the native backbone, not repeating the stateful 24 layers. Preserve the anchor representation h:

```text
z0 = h
zt+1 = zt + alpha_t * R_theta(norm(zt), h)
```

A tied SwiGLU residual bottleneck width 384 (3×1024×384 + 1024 RMSNorm + 1 scalar = 1,180,673 params; baseline width is 1024) with initial gate zero gives a bypass at conversion. Mode 0 for normal conversation, 1 for one verification/clarification, up to 2 for harder cases. A third step is an experimental cap, not default. Train and evaluate intermediate supervision; extra recurrence alone does not imply emergent reasoning, and overthinking may worsen results. Do not place a loop directly around GDN/full attention without a rigorously validated separate state protocol.

## 7. Strong alternative: dense-width student

The lowest-risk competitor to V2 is a distilled dense model keeping the same 24-layer mixer architecture, but structured-pruning the 22 middle FFNs to width 2688 while keeping first/last dense. Weight count is 752,393,024 − 22 × 3 × 1024 × 896 = 691,837,760, before extra heads/loop. That is approximately the same nominal active width as V2 conversational mode without expert dispatch and with smaller stored weights. Distillation is mandatory because removing channels is not function-preserving.

At a 1B *budget*, fewer than 1B weights are permitted. Don't waste capacity if quality/latency tradeoff favors it. Train equal data/compute recipes for both alternatives, compare native CUDA and Metal at batch=1. If equal quality and the dense student has better p95/energy/maintenance, ship the dense student and keep PhaseWeave for research. If the sparse model demonstrates meaningful quality advantage at matched latency, ship V2 with fused grouped kernels and fixed-budget mode.

## 8. Audio and context pipeline

```text
mic → AEC/VAD → streaming ASR → stable-prefix journal ──┐
                                                         │
 turn generation ID + provisional suffix                 │
        ↘ read-only speculative prefill                 │
                             Qwen/Relay model ←──────────┘
                        /                        \
                 Switchboard decision            LM + optional ARL
                        \                        /
                       policy / schema / output broker
                       /                           \
       tool execution only after commit          streaming TTS
                       \                           /
             independently verified result / delivered audio
```

Audio input uses AEC, a VAD, genuine partial streaming ASR (GigaAM-v4/GigaSTT are candidates); smart endpointing distinct from silence detection. Precompute only from stable prefix, isolate old speculative state, commit only upon final intent. If a generation is interrupted, discard its speculative suffix and do not process old tool results as fresh instructions. History reflects what was actually spoken and side effects that actually occurred. On loss of Internet, local dialogue and local tools continue; external operations report unavailable. Separate audio/TTS weights, memory and runtime costs. True duplex audio-token model is a future separate training project.

For target hardware, FlashAttention/SDPA can accelerate only native full attention; optimized Gated DeltaNet kernel and causal convolution require separate compatibility checks. Default context 2–4k, longer only when useful. BF16 KV raw size with six full layers, 2 KV heads, 256 dims: 12,288 bytes per token, ~48 MiB at 4096; GDN recurrent state ~18 MiB FP32 plus buffers. Quantization, model weights, ASR/TTS, dispatch and GPU runtime buffers dominate actual memory differently. No universal Q4 quality/performance claim.

## 9. Evaluation gates (proposed, not achieved claims)

- Parity: actual source checkpoint pinned by revision; FP32 and BF16 separate; prefill and cache-based decode; identical greedy output on chosen fixtures, allclose tolerances justified. Investigate any discrepancy before declaring surgery safe.
- Golden task eval: held-out RU/EN direct actions, argument exactness, no-tool, negation, ambiguous input, correction, stale tool result, prompt injection in untrusted data. Never run real external actions in benchmark. Use schema/decision exact accuracy, false-positive rate, decline/handoff, and timing. Label benchmark scope; a fixture is not proof of general function-calling ability.
- End-to-end quality experiment: train V2 and dense-width student on same data and compute. Include unmodified Qwen baseline and ordinary SFT as controls. No compare mixed amounts of retraining.
- Real hardware: 30 runs per prompt/category, cold/warm separately; target RTX 3070 8GB and Apple Silicon separately. Measure time from actual speech end to first audible PCM, validated action latency, p50/p95 decode, peak VRAM/RAM, energy if exposed, interruption delay. Goals: 300–500 ms simple-response median, ≥95% action accuracy on owned fixture, zero unsafe side effects in policy tests, ≥1.3× end-to-end gain if equal quality. These are aspirational release thresholds.
- Shipping: if target fails retain best measured simpler design; report unsupported tasks and no paid training without budget.

## 10. Research sources

Primary references reviewed as of 29 December 2026:
- [Qwen3.5-0.8B model](https://huggingface.co/Qwen/Qwen3.5-0.8B), [config](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json), [HF implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py).
- [Sparse Upcycling](https://arxiv.org/abs/2212.05055), [LLM to granular MoE](https://arxiv.org/abs/2410.07524), [Slicing and Dicing](https://arxiv.org/abs/2605.11689), [Dynamic-k MoE](https://arxiv.org/abs/2310.04361), [Prox](https://arxiv.org/abs/2607.27591). Evidence supports exploring granular activation, not assuming gains at our scale.
- [Consumer and Edge Hardware MoE study](https://arxiv.org/abs/2606.21428) demonstrates memory/dispatch constraints can defeat theoretical active-parameter advantages.
- [Latent recurrent depth](https://arxiv.org/abs/2502.05171), [Retrofit](https://arxiv.org/abs/2608.11233), [Loop, Think & Generalize](https://arxiv.org/abs/2604.07822); not direct benchmarks of our architecture.
- [Needle 26M](https://huggingface.co/Cactus-Compute/needle), [FunctionGemma](https://huggingface.co/google/functiongemma-270m-it), [ToolACE](https://arxiv.org/abs/2409.00920): specialist tool selection and verified data matter more than parameter count for limited domains.
- [LFM2 technical report](https://arxiv.org/abs/2511.23404) shows why hardware-aware design should be a baseline. LFM2.5-1.2B is larger than a strict 1B text budget; vendor results are not a direct comparison against Qwen3.5.
- [Speculative decoding performance study](https://arxiv.org/abs/2601.11580): model verification and acceptance rate matter; MTP is optional, not automatically faster.
- [FlashAttention](https://github.com/Dao-AILab/flash-attention), [GatedDeltaNet](https://github.com/NVlabs/GatedDeltaNet), [GigaAM](https://github.com/salute-developers/GigaAM), [Smart Turn](https://github.com/pipecat-ai/smart-turn), [Moshi](https://github.com/kyutai-labs/moshi).

**Current conclusion:** keep native hybrid backbone and validated function-preserving conversion as a reversible research starting point; prioritize real live-action control, then select the sparse or dense student implementation based on measured quality/latency. The best shipping architecture is not necessarily the most complex.
