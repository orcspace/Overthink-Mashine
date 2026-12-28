# Hybrid state cost and mode policy

Qwen3.5's pinned 24-layer configuration has 18 Gated DeltaNet layers and six full gated GQA layers. A dual-mode model must account for **state** as well as weights. The exact source revision/config hash and all formulas are in [the analytic report](../experiments/hybrid_budget_report.json). This is a tensor allocation estimate, not measured VRAM/RSS.

For batch one, each linear layer's convolution tensor is `[1,6144,4]` and recurrent state is `[1,16,128,128]`. Assume BF16/FP16 convolution and full-attention K/V (2 bytes/value), FP32 recurrent state (4 bytes/value). These are chosen backend assumptions; real native cache dtype can differ. The fixed 18-layer recurrent state totals 18 MiB, convolution totals 0.844 MiB; six GQA layers' K/V grow by 12 KiB per token. Every independent mode or speculative fork needs its own compatible state or a verified copy-on-write implementation.

| Context tokens | One cache MiB | Two independent caches MiB |
|---:|---:|---:|
| 128 | 20.34 | 40.69 |
| 512 | 24.84 | 49.69 |
| 1024 | 30.84 | 61.69 |
| 2048 | 42.84 | 85.69 |
| 4096 | 66.84 | 133.69 |
| 8192 | 114.84 | 229.69 |
| 16384 | 210.84 | 421.69 |
| 32768 | 402.84 | 805.69 |

Raw BF16 text weights are about 1.505 GB for original, 1.626 GB Switchback and 1.384 GB physically compact (decimal GB). These exclude all runtime buffers and audio, and are **not** predicted process memory. Per generated token, FFN-only projection MACs are 264.24M dense versus 203.69M fast (save 60.56M, ~22.9% in FFNs only). The final vocabulary projection alone is 254.28M MACs; it is not removed by pruning FFNs. The mixer, attention, scratch, hardware bandwidth, and kernel overhead are not included. This makes calibrated early decision/refusal attractive without assuming an untrained faster generator.

## Policy recommendation

- Default full (original or separately validated quantized full).
- One bounded speculative prefix branch may run while speech stabilizes, with explicit state/version/mode and cancellation. Reuse only matching stable-prefix states.
- On correction, restore the last compatible checkpoint and replay from committed token history. A GDN state cannot be truncated by shortening the KV arrays; the recurrent matrix embeds previous tokens.
- Treat context length as an engineering limit separately from the config's maximum. Initial live-dialogue target context 1–4k, with explicit summarized/archived history on longer sessions and quality checks. Avoid unbounded dual-cache growth.
- Evaluate actual cache dtypes, long-session p95 and peak RAM/VRAM on target device. Replay and speculation must be worthwhile versus straightforward re-prefill. No fast route from theoretical MAC counts alone.

## Native validation of cache accounting

The real pinned Qwen CPU FP32 model produced an eight-token prefill with exactly 18 conv tensors `[1,6144,4]` (1,769,472 bytes total), 18 recurrent tensors `[1,16,128,128]` (18,874,368 bytes), six key and six value tensors `[1,2,8,256]` (196,608 bytes together). Logical total and unique backing storage both **20,840,448 bytes**. At the ninth cached token, only the KV length increased by one, adding **24,576 bytes** to total 20,865,024; conv/recurrent shapes and sizes remained unchanged. This validates the formula for FP32 native CPU state—not the hypothetical BF16 device allocation, peak process memory, or replay speed. Details in the [native cache inventory report](../experiments/native_cache_inventory_report.json).

## Counterpoint: smaller Qwen3-0.6B versus hybrid Qwen3.5

The verified alias-only Qwen3-0.6B derivative has 596,049,920 serialized
text parameters after deleting only the byte-identical, tied head alias
(native model parity/quality evaluated separately). Its real official config
has 28 full GQA layers, eight KV heads of dimension 128, no sliding window.
Under the same BF16 KV assumption, cache stored growth is **112 KiB/token
across all layers** versus just 12 KiB/token Qwen3.5 (9.33× faster
growth). Qwen3.5 has a fixed ~18.84 MiB GDN+conv term.

| Context | Qwen3.5 hybrid cache MiB | Qwen3 dense cache MiB |
|---:|---:|---:|
| 512 | 24.84 | 56 |
| 1024 | 30.84 | 112 |
| 2048 | 42.84 | 224 |
| 4096 | 66.84 | 448 |
| 8192 | 114.84 | 896 |
| 16384 | 210.84 | 1792 |

Counting only raw BF16 deduplicated text weights plus caches, the larger hybrid
has a smaller logical total at **3,247 tokens** for one cache and **1,720
tokens** for two independent cache copies. Example 4096 tokens: approximately
1502 MiB hybrid versus 1585 MiB dense, before runtime overhead/ASR/TTS.
This is *not* actual memory usage or speed. Smaller stored parameter count
can be a strict all-stack budget advantage but not a long-session memory
advantage. Quantized KV, device state dtypes and backend choices change
crossovers. [Pinned analytical report](../experiments/hybrid_vs_dense_memory_budget.json).
