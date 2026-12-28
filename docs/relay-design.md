# Lumi Relay: PhaseWeave / Switchboard research architecture

**Research chronology, not the current release default.** Start with the [final decision (RU)](FINAL_ARCHITECTURE_RU.md): verified native Full text-only, Reflex6 advisory, GigaAM candidate and durable control. The older PhaseWeave/Switchback proposals below are retained for reproducibility and negative evidence.

**Research decision process:** the architecture is a design hypothesis informed by actual checkpoint surgery and independent experiments. A successful numerical parity test does not prove the trained derivative is faster, smarter, or production-ready. The target is a reliable offline-capable Russian/English voice assistant performing interactive conversation and structured computer tools on consumer hardware, with a language-core budget close to 1 billion parameters.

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

## 11. Measured results — why we changed the recommendation

These results were produced on the official pinned Qwen3.5-0.8B checkpoint revision `2fc06364715b967f1860aea9cf38778875588b17`, source weights SHA-256 `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696`. PyTorch 2.9.1 CPU / Transformers 5.3.0, FP32 eager (GPU unavailable in this experiment). The official 1,746,942,600-byte file was deliberately not uploaded to this repository.

### V2 numerical conversion and latency

| Variant | Loaded params, incl vision/no MTP | 4 parity checks | CPU p50 short prefill+cached decode** |
|---|---:|---|---:|
| Original | 852,985,920 | reference | 579.9 ms |
| V2 pilot / 12 FFNs, 8 groups | 985,303,116 | pass; 100% argmax | 630.3 ms |
| V2 final / middle 22 FFNs, 8 groups | 1,095,567,446 | pass; 100% argmax | 800.1 ms |
| V2 / 22 FFNs, untrained 6 groups | same stored | fail; max logit delta 9.8081 | 676.8 ms |
| V2 / 22 FFNs, untrained 4 groups | same stored | fail; max logit delta 10.5499 | 762.2 ms |

**Three CPU repetitions per mode, short bilingual prompts, including CPU logit copy. Not a production benchmark, not RTX/Metal, not speed measured over speech. The final 22-layer **text-only count** is 994,974,550 including per-layer scalar gates. Eight-group final max absolute logit difference ≈2.24e-5. Returning to all eight groups after experimental drops retained parity. See `experiments/qwen35_phaseweave_real_report.json`.

This falsifies an easy assumption: even the full parity old/new comparison is **slower** in the research kernel, while immediately reducing active groups changes logits materially. We must not ship the reduced groups based on their calculated active parameter count.

### Real layer-11 compact vs elastic routing

126 calibration rows and 47 held-out rows from distinct harmless bilingual prompt groups. The comparison uses normalized L2 reconstruction residual of FFN output. All original groups reconstruct the full dense output within FP32 rounding. Lower is better.

| Active FFN width | Elastic learned routing mean / p95 | Physically compact salience + train-only ridge mean / p95 |
|---|---:|---:|
| 2688 (75%) | 0.357 / 0.439 | 0.231 / 0.351 |
| 1792 (50%) | 0.539 / 0.639 | 0.357 / 0.520 |

A separately interleaved single-thread NumPy FFN microbenchmark on the same source layer, batch=1, 25 repetitions: dense 2060 µs; compact C2688 1627 µs (1.266×), C1792 1051 µs; group dynamic 1765 / 1115 µs respectively. This favors dense compact at matched width for one layer, NOT a whole-model result; the residuals are still high and require full-model distillation. The synthetic fixture gave much lower residual, demonstrating why synthetic parity by itself cannot choose our architecture. See `experiments/real_router_report.json` and `experiments/real_compact_ffn_report.json`.

### Actual workbench export

The API imported the pinned model, inspected 488 tensors and 873,438,784 stored parameters, read BF16 values from layer 11 and dry-planned an 8-group/16-expert conversion. Real API apply created a new safetensors artifact with 535 tensors, 884,465,217 parameters (+11,026,433), no source overwrite. Both copies of every expert slice and their inverse concatenation matched original BF16 tensor bits. Three separately sampled untouched original tensors were byte-identical. Export time 14.23 s on this cloud host, not a production guarantee. Hashes and precise evidence in `experiments/qwen35_actual_api_export.json`.

### Reflex classification caution

Independent lexical classifier pilot: 230 training / 60 development / 98 held-out RU/EN cases, disjoint normalized exact text. Threshold chosen on development only. Decision accuracy 70.41%, tool precision 88.89%, recall 44.44%, 2 false positives among 62 non-tool cases (ambiguous requests); abstain fraction 35.71%. Classifier-only CPU p50 1.78 ms, p95 3.03 ms. This is **not safe for direct action** even if fast. Use as a possible speculative routing hint only, with explicit policy and language-model fallback. Frozen-native hidden-state classifier and whole-model benchmarks are separate experiments.

**Interim decision:** PhaseWeave V2 is a valid reversible research control but not today's deployment winner. Compact dense FFN has better single-layer reconstruction and useful kernel properties; baseline Qwen retains known pretrained quality. Proceed with Compact+Switchboard distillation and validate the complete stack; retain PhaseWeave as an optional challenger, never enable untrained pruning or direct tool execution.

## 12. Refined candidate: PhaseWeave Switchback (dual-width dense + full rescue)

The measured one-layer result suggests a more useful conditional compute design than 16 independent experts: **two coherent dense execution widths**, using the original FFN as a guaranteed full-mode reference.

For each of the 22 middle FFNs, choose 2688 retained channels from calibration, reorder them consistently to the prefix of the gate/up rows and corresponding down columns. Remaining 896 channels are the rescue suffix. Keep the original gate/up/down weights, all 3584 channels. Fast mode computes only the retained contiguous block and uses a separately trained/folded `down_fast` of shape 1024×2688 to compensate for omitted contributions. Full mode executes all original channels with the original down projection and bypasses the correction. The full mode is mathematically identical to the original FFN at conversion (subject to floating-point reordering), fast mode is explicitly approximate and must be distilled. No duplicate expert storage or per-token scatter in the fast path. A corrected down matrix can be precomputed/fused so the fast path remains a normal dense SwiGLU.

One plausible storage accounting (separate `down_fast` on each of 22 layers):
- Original text weights: 752,393,024
- Additional fast down matrices: 22×1024×2688 = 60,555,264
- Stored core: **812,948,288** before utility heads/loop.
- Fast nominal text weights: **691,837,760** (same executed width as C2688 dense student); full nominal original text weights: 752,393,024.
- Optional 1,180,673 shared stateless latent loop + ≤2M Switchboard within the ~1B ceiling.
- If useful, a second 1792 width can be installed as a separate experiment after 2688 clears quality; do not add it solely to claim tiny active counts.

Do not keep one mixed-prefix cache and call a mid-turn switch to full mode 'exact'. Even if each full FFN is exact, previous compact token states differ. Tag caches with mode and version; when escalating, restore the last known full checkpoint and replay committed tokens (or re-prefill a bounded committed history). The default mode can be full for difficult or ambiguous turns; select compact for easy, predictable conversations only after measured quality. No external effect is executed from a branch while it remains speculative.

This design converts a measured single-layer advantage of compact dense into a reversible safe research direction. It is a *proposed product architecture*, not a trained result. It should compete against pure Compact and original dense, and against PhaseWeave 16/8 under matched data, quality, runtime and target-device constraints. The primary objective is end-to-end live interaction, not maximizing the raw parameter count.

## 13. What if the 1B budget means **all** model weights?

The user originally discussed a full size near 1B. Be explicit about two distinct budgets: for *language core* under 1B, Switchback fits; for the *entire offline speech stack* under 1B, it does not fit with a 238M ASR alone.

[GigaAM published evaluation](https://github.com/salute-developers/GigaAM/blob/main/evaluation.md) lists a 238M RNN-T GigaAM-v4 model, including streaming tests at 160/320/640 ms chunks. On the nominal parameter budget:
- Switchback 812.95M + ASR 238M = 1,050.95M **before** TTS, endpointing and extra heads.
- Compact-C2688 691.84M + ASR 238M = 929.84M, leaving about 70.16M for TTS and extra learned heads/models. This is an allocation, not verified end-to-end model size; actual architecture and voice licenses need confirmation.
- Original Qwen text 752.39M + 238M = 990.39M, leaving insufficient room for most separate neural TTS under a strict 1B total.

A local RU/EN TTS candidate such as [Piper](https://github.com/OHF-Voice/piper1-gpl) is useful for prototyping, but file size is not parameter count and voices/engine have separate licensing terms. Verify the exact models and licenses before commercial bundling. Windows/macOS OS-native TTS could be a baseline (not a jointly trained model). If a single native speech-text model is ultimately required, [LFM2.5-Audio-1.5B](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B) and [LFM3-Audio-2B](https://huggingface.co/LiquidAI/LFM3-Audio-2B) illustrate audio encoder + language backbone + streaming audio token decoder; both exceed the strict 1B budget, and the current 2B card notes English voice chat while other multilingual speech capabilities are broader. Neither is an assumption of Russian real-time tool reliability.

**Recommendation for a hard all-weights cap:** use the Compact language variant only after quality gates; choose an explicit ~238M speech recognizer and ≤70M combined remaining model budget, or separately optimize/distill the audio stack. Otherwise keep a larger total system budget and prioritize genuine conversational quality over forcing the marketing parameter count.

### Prior work for Switchback

Nested width is not globally novel: [MatFormer](https://arxiv.org/abs/2310.07707) jointly trains nested FFNs; [DynaBERT](https://arxiv.org/abs/2004.04037) orders and distills widths; [MatMamba](https://arxiv.org/abs/2410.06718) explores nested state-space models. Our specific research direction is a safe **retrofit of pretrained Qwen3.5**, with a frozen full-width fallback and a separately corrected fast down projection plus transactional mode replay. No patent-like novelty or superiority claim.

## Architecture at a glance

```mermaid
flowchart TD
    MIC["Microphone PCM<br/>AEC + VAD"] --> ASR["Streaming RU/EN ASR<br/>stable prefix / provisional suffix"]
    ASR --> TX["Turn transaction<br/>generation ID + commit barrier"]
    TX --> ROUTE["Calibrated intent / mode proposal<br/>abstain or full fallback"]
    TX --> TOK["Tokenizer + tied embedding<br/>1024 hidden"]
    ROUTE -. "mode before commit" .-> FFN
    TOK --> CORE["24 native text layers<br/>18 DeltaNet · 6 gated GQA"]
    CORE --> FFN{"Middle 22 FFNs<br/>Switchback proposed"}
    FFN -->|"compact 2688"| FAST["Dense fast down correction<br/>approximate; distill"]
    FFN -->|"rescue 3584"| FULL["Original full weights<br/>parity control"]
    FAST --> H["Final hidden state"]
    FULL --> H
    H --> ARL["Optional stateless refinement<br/>0–2 steps · no cache writes"]
    H --> SB["Switchboard candidate<br/>TALK / TOOL / CLARIFY / NO_TOOL"]
    ARL --> LM["Tied LM head<br/>constrained output if needed"]
    SB --> VALID["Typed schema + policy + permissions"]
    LM --> VALID
    VALID --> TOOL["Tool broker<br/>only committed intent"]
    TOOL --> RESULT["Independently verified result"]
    RESULT --> VOICE["Streaming TTS<br/>audible delivery"]
    LM --> VOICE
    TX -. "Stop / generation fence" .-> VOICE
    TX -. "Stop / generation fence" .-> TOOL
```

The attention and FFN operations are interleaved inside each decoder layer in actual execution; the diagram separates their roles conceptually. The first and last FFNs remain dense. The fast and full branches share the immutable source parameters but require versioned cache state. Measured conversion parity and latency apply to the workbench's research probes, not the entire architecture shown.

### Actual one-layer Switchback proof

On the same real layer-11 calibration and disjoint held-out prompt capture, full fallback reconstruction max absolute difference from original was 1.788e-7 at C2688 and 1.49e-7 at C1792 (FP32 rounding, allclose). The fast branch exactly matched the corresponding independently calibrated compact corrected output in this probe (max difference 0). Gate/up fast matrices were contiguous shared views, not separate cloned experts. At width 2688 the fast-vs-original residual remained 0.231/0.351 mean/p95. See `experiments/real_switchback_ffn_report.json`.

This establishes two-mode local compatibility, not acceptable fast-mode whole-model quality. Full model tests are separate, and the cache-replay requirement remains essential.

### Cache transaction proof (tiny native model)

A real tiny Qwen3.5 hybrid model (random initialized, four alternating GDN/full-attention layers) confirmed that mixing a Fast prefix cache with Full execution is *not equivalent* to clean Full replay. Physical FFN width 64→32; stale Fast→Full max logit error 0.176781, while replay from committed tokens reduced it to 4.77e-7 over four decode steps. Full→Fast stale error 0.133851, clean replay 2.98e-7. Both GQA KV and GDN convolution/recurrent state changed. This is a native cache-correctness test, not voice or full checkpoint quality. See `docs/cache-mode-protocol.md` and `experiments/cache_mode_probe.py`.

Thus mode changes must use versioned transactional caches, not reuse a stale other-mode cache. The actual turn controller checks stable/provisional boundaries, final-only authorization and stale-event fencing in 17 passing synthetic tests; benchmark overhead p50 33.756 µs / p95 123.349 µs is only the state machine, not mic-to-audio latency.

### Typed fast-lane experiment

For a conservative, deliberately restricted four-schema binder (open app, set volume, set timer, toggle mute; bilingual, fresh final utterances only), a frozen held-out stress test tried all candidates on 98 cases. Six exact matches, zero wrong emissions; 6/22 supported gold cases covered (27.27%), all other cases abstained. It is not a general slot extractor.

Combining the dev-calibrated lexical decision head's TOOL prediction with exactly one full-match typed reservation gave only **3/36 gold tool cases** (8.33% coverage; 3/98 total, zero incorrect proposals among the three). The fixed higher-threshold version emitted none. Thus Switchboard is a speculative routing/validation accelerator, **not a replacement for the language model or authorization policy**. Report the low coverage alongside precision; the benchmark never executes real actions. See `benchmarks/reports/reflex_joint_gate.json`.

### Matched real tool benchmark: full and reduced PhaseWeave

Same fixed strict JSON prompt, exact 18 held-out cases (second exemplar per nine categories and two languages), greedy max 48 new tokens, four real actual official-checkpoint variants. 72 predictions, no real tool calling. The earlier pilot exposed a literal placeholder flaw; it was excluded and the final corrected prompt frozen before this matched comparison. Case IDs and prompt/fixture hashes accompany the reproducible report.

| Actual CPU variant | Decision accuracy | Exact action | Valid schema | Non-tool false tool proposals | p50 generation |
|---|---:|---:|---:|---:|---:|
| Original dense | 22.22% | 22.22% | 100% | 8/12 | 6.36 s |
| 22-layer 16-expert Full | 22.22% | 22.22% | 100% | 8/12 | 8.63 s |
| 22-layer Drop6 untrained | 33.33% | 16.67% | 22.22% | 8/12 | 5.33 s |
| 22-layer Drop4 untrained | 0% | 0% | 0% | not meaningful; all 18 malformed | 12.03 s |

Full mode produced all 18 raw output strings byte-for-byte equal to original; this supports conversion preservation and demonstrates that structural upcycling alone does not improve function calling. Untrained Drop4's zero counted false positive proposals means invalid outputs, **not safety**. Drop6 saves some CPU time with severe schema/quality loss. Neither reduced route is a usable release. Full report `experiments/qwen35_phaseweave_routing_report.json`.

A much wider independent 98-case test and a frozen-backbone decision head are separate evaluations; do not generalize 18 cases to all tool tasks. The experiment is prompt-only and does not test a trained tool model or audio.

**Runtime reloading the actual workbench-exported Qwen derivative:** full official checkpoint plus the API-exported one-layer 16-expert derivative, not just in-memory patching. CPU FP32/Transformers; source config and weights SHA verified; 4/4 real prefill/cached decode probes allclose, 100% argmax agreement, max absolute logit delta 1.2993813e-5, max cached delta 6.1988831e-6. Runtime loaded 852,985,920 → 864,012,353 parameters (serialized sizes 873,438,784 → 884,465,217). This validates actual export/reload for supported grouped-SwiGLU operation. See `experiments/qwen35_api_export_runtime_validation.json`.

### Native official 22-layer Switchback proof (initial fast branch)

The full real 22-middle-FFN Switchback was materialized on the pinned official Qwen checkpoint. Loaded runtime unique parameters 913,541,184, including 100,592,896 vision, no loaded MTP; **text stored 812,948,288**, exactly matching the accounting. Full route after salience-first reordering: 4/4 baseline prefill/cached numerical checks passed, 100% argmax agreement, max absolute logit delta 2.6703e-5. Fast (no down refit) failed allclose on all four checks as expected, max drift 4.665; sampled prefill argmax agreement 87.5% English /66.7% Russian and one cached step 100% both, far too small a test to claim quality.

Ten warmed interleaved paired CPU runs of the same short prefill + one cached step: Full p50/p95 785.57/1019.52 ms, Fast 717.03/977.49 ms (1.096× relative to this prototype's Full p50). Independently measured baseline p50 656.14ms, so these data do **not** show a dependable end-to-end speed gain over original Qwen. Target GPU and actual voice untested. This validates the full rescue and approximate fast mechanism at full model scale; it strengthens the architecture candidate, not deployment readiness. Details in `experiments/real_compact_native_report.json`.

### Full-model Compact and correction comparison

Same official model, 22 middle FFNs physically narrowed to 2688 and first/last dense. Unique text weights 691,837,760, loaded with vision 792,430,656; exactly 60,555,264 fewer text weights. Switchback Fast and the physical compacted MLPs (before refit) matched 4/4 probes with maximum error **0**. A separately selected per-layer down refit (198 calibration train rows, 104 disjoint development rows) improved sampled prefill argmax agreement to 100% EN and 88.9% RU; cached next-token argmax agreement remained 100% on two prompts. All 4 allclose checks against original continued to fail; RMS logit differences declined from 0.605/0.645/0.798/0.967 to 0.559/0.562/0.666/0.739. Mean development layer reconstruction residual across middle22 declined 0.29256→0.24836 (not whole-model metric). No product-quality claim. Same geometry refit/no-refit CPU timing p50 differed (736.6 vs562.8 ms, p95 969 vs1044 ms), showing host timing variance. Prefer directly paired warmed Switchback Full/Fast result and target hardware validation.

This is more evidence for **Switchback as the research architecture**: it preserves a verified full route while permitting an independently calibratable compact route. Pure Compact is better if total storage is strictly capped and its final quality passes. Keep fast mode disabled by default until broader trained/heldout results justify it.

### Recurrence: a controlled negative result

A tiny learned attention-residual graph-transition task was trained on 6,000 disjoint graphs, with 800 development and 1,200 graph-disjoint test cases; three training seeds, 35 epochs and 1,645 updates per run. Mean held-out matched-hop accuracy: shared recurrent cell ~66.90% (4,941 parameters), matched narrower *untied* cells ~98.01% (4,917 parameters), larger untied cells ~99.99% (13,263), direct MLP ~18.38% (5,037). Shared recurrence helped some narrow cases but was unstable across horizons/seeds and inferior to a parameter-matched untied alternative on this synthetic task. This is not a Qwen language/reasoning comparison.

**Revised refinement policy:** baseline zero extra steps; train and compare one/two small untied residual adapters against the shared recurrent candidate, at equal training budget and matched execution. Keep loop as experimental, not production default. See `experiments/recurrent_adapter_report.json` and `docs/recurrent-adapter-study.md`.

![Switchback research architecture, Full verified and Fast requiring distillation](switchback.svg)

### Real frozen-backbone Reflex6 head — the strongest decision-path evidence

On the pinned native Qwen, compare learned decision heads after layers 6/12/24 (fresh prefix, no cache reuse). Fit only 230 independently authored examples; calibration of thresholds and selection of depth on 60 separate dev samples; evaluate once on 98 held-out bilingual cases. Depth 6 selected on dev (probability .95, margin .80). The head has just **6,150 trainable logistic weights**, while the original Qwen backbone remains frozen.

| Decision-only method | Heldout accuracy | TOOL precision | TOOL recall | Non-tool false positives |
|---|---:|---:|---:|---:|
| Lexical dev-calibrated | 70.41% | 88.89% | 44.44% | 2/62 |
| Real Qwen Reflex6 | **85.71%** | **96.43%** | **75.00%** | 1/62 |

Reflex6 abstained on 11.22%, RU decision 89.80% and zero false positives among 31 non-tool RU cases; EN 81.63%, one false positive among 31 (negated/hypothetical). On the fixed representative matched18 subset, decision-only accuracy 83.33% (15/18), precision 4/4, recall 4/6, false positives 0/12. This must not be conflated with the baseline full generation exact-action benchmark because the head does not generate tool arguments.

Actual standalone capped-depth fresh prefix (CPU FP32) median/p95: depth6 **117.36/135.60 ms**, depth12 228.87/296.02 ms, depth24 540.64/640.74 ms. Capped features matched the full-pass hooked features exactly on the tested rows (relative L2=0), batch parity passed. Full model weights remain resident; these are classifier feature path timings, not speech latency or proven cache-compatible token-level early exit. Depth12/24 calibrated gates selected no tools on test; zero recall is not safety. The 1 false positive in the full heldout means **the Reflex6 decision head must never autonomously authorize an external action**. See `benchmarks/reports/frozen_qwen_reflex.json`.

**Architecture revision:** Switchboard is now specifically a six-layer isolated stable-prefix Reflex6 head, not merely a conceptual head after the full backbone. Use advisory intent only; when uncertain, run full language path and typed broker. For a full route, re-prefill/replay a coherent committed cache. Do not pretend the six-layer early exit produces a complete native 24-layer cache. Train tool/slot binding separately and verify policy outside the model.

### Quantization diagnostic: preserve width before removing channels

On the same actual Qwen layer-11 capture (126 train/47 disjoint held-out rows), tested independent numerical reference reconstructions of original BF16-expanded weights. Packed representation bytes include FP32 scales. They do not implement hardware inference kernels or claim a deployable quantized checkpoint.

| One FFN representation | Bytes vs full BF16 | Held-out output residual mean / p95 |
|---|---:|---:|
| Full BF16 | 22,020,096 / 100% | reference |
| Full per-row INT8 | 11,042,816 / 50.15% | **1.58% / 1.79%** |
| Full grouped INT4 g32 | 6,881,280 / 31.25% | 16.58% / 18.47% |
| Full grouped INT4 g64 | 6,193,152 / 28.13% | 18.75% / 20.83% |
| Compact 2688 BF16 | 16,515,072 / 75% | 26.84% / 36.06% |
| Compact INT8 | 8,283,136 / 37.62% | 26.89% / 36.07% |

The critical result is that retaining full FFN width and using INT8 numerically preserved this one layer far better while using fewer representation bytes than untrained structural pruning. Thus **optimized unpruned low-precision Qwen + Reflex6 is a compulsory shipping baseline**, not merely a control. Actual quantized execution, full-model task fidelity and target GPU speed must still be measured independently. Sources motivating hardware-specific quantization: [SmoothQuant](https://arxiv.org/abs/2211.10438), [AWQ](https://arxiv.org/abs/2306.00978), [GPTQ](https://arxiv.org/abs/2210.17323). The reference code here is simple symmetric quantization, **not** a reimplementation of their complete calibrated methods. See `experiments/real_quantization_report.json`.

### Voice component timing (not end-to-end voice)
On the cloud CPU, a fresh offline FFmpeg/Flite English process produced first PCM at p50 138.34ms/p95 214.47ms; a resident local Flite whole-waveform path measured p50 29.00ms/p95 49.35ms. Outputs differ in duration; the comparison is indicative and not real streaming/device presentation, Russian speech, GigaAM ASR or an end-to-end interaction. This motivates keeping TTS resident and making audible first meaningful PCM an explicit metric. See `docs/voice-benchmark.md` and `benchmarks/reports/voice_flite_component.json`.

### Full 98-case structural broker audit

On 98 actual pinned-source prompt-only predictions (not trained or externally executed): 63 raw TOOL proposals, 18 exact, 45 wrong including 33 non-tool false proposals. Predeclared structural guards (final-stage only, latest user origin, known tool, strict typed schema) blocked 16/45 wrong proposals, zero exact, leaving 47 structurally eligible candidates: 18 exact, 29 still wrong. Among 29 were 20 false proposals in non-tool cases and nine wrong tool/argument combinations. No semantic authorization was inferred from schema validity. These guards use only runtime-origin/stage/schema facts, not expected labels, and the fixture does not exercise stale real callbacks or actual owner approvals. See `benchmarks/reports/dense_full98_structural_guard.json`.

This is precisely why typed schema validation plus a model alone is not enough: use calibrated Reflex6/intent proposal, explicit finality, trusted policy, ambiguity handling and independently verified results; otherwise clarify/abstain. Even the improved head is not authorization.
