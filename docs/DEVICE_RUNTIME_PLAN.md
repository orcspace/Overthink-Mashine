# Device deployment plan: keep native compatibility before custom kernels

The measured cloud CPU experiments answer architecture questions but cannot
establish FPS, VRAM, or audible latency on the user's RTX 3070 / Apple Silicon.
For the first product, prefer standard text-only native checkpoints and proven
backends; keep the Model Lab's research adapters behind an explicit runtime
choice. Do not convert custom per-layer topology or MoE/Switchback by renaming
tensors as if the backend supported those graphs.

## Windows RTX 3070 (Ampere, 8 GB VRAM)

1. Pin a known CUDA-capable llama.cpp build, start with a standard native text
   model and conservative BF16/F16 or Q8 weight format. Current pinned-upstream candidate
   [Qwen conversion source](https://github.com/ggml-org/llama.cpp/blob/master/conversion/qwen.py)
   registers Qwen3.5 conditional, CausalLM and text classes, as well as Qwen3;
   [native Qwen3.5 graph source](https://github.com/ggml-org/llama.cpp/blob/master/src/models/qwen35.cpp)
   implements the hybrid mixers and recurrent state. This verifies upstream
   architecture support in source, not our derivative's converter compatibility.
   Use the exact official converter, verify output tensor map / tokenizer,
   then actual cache and quality tests. Official CPU release and source bundle have been verified against the signed commit. Actual standalone Qwen3.5 Q8_0 conversion and packed native CPU inference now passed the sampled cache/tokenizer checks and matched baseline aggregate exact-action accuracy on 98 synthetic cases; see [native Q8 report](../experiments/native_q8_deployment_report.json). Do not reuse PyTorch dynamic INT8
   FFN results as evidence of llama.cpp packed weight-kernel behavior.
2. Benchmark CUDA offloading vs CPU at the same batch, context, sampler,
   prompt/output token count and actual build. Compare BF16/F16 with Q8 before
   considering more aggressive Q4. The official [quantizer documentation](https://github.com/ggml-org/llama.cpp/tree/master/tools/quantize)
   describes selectable quantization types and calibration; reducing weight
   precision does not reduce the parameter count.
3. Alternative research runtime: native Torch SDPA + Gated DeltaNet kernels.
   [FlashAttention 2](https://github.com/Dao-AILab/flash-attention) documents
   Ampere CUDA support, but native Windows compilation is less mature than
   Linux. WSL/Linux may be a practical engineering option if the user chooses
   it; do not promise a Windows wheel or install system drivers. FlashAttention
   optimizes the full attention layers, not the GDN recurrence.
   [Flash Linear Attention](https://github.com/fla-org/flash-linear-attention)
   includes Gated DeltaNet implementation, with [backend install caveats](https://github.com/fla-org/flash-linear-attention/blob/main/INSTALL.md).
   Measure whether the exact runtime actually uses these kernels.
4. Keep audio recognizer and synthesizer warm in independent CPU/ONNX
   processes while reserving GPU for text when possible. Separate capture,
   decode, broker and playback queues. GDN state is mode/version-specific;
   speculative or stale state must be discarded or replayed, not patched
   by shortening KV arrays.

## Apple Silicon (16 GB unified memory target)

The packed format is now a verified CPU candidate; start target testing with local llama.cpp Metal or [MLX LM](https://github.com/ml-explore/mlx-lm),
which provides Apple Silicon inference, quantization and adaptation workflows.
Confirm *current exact release* supports the Qwen3.5 text-only config and cache
behavior; don't assume CUDA-specific GDN/FlashAttention kernels run on Metal.
Compare standard models with the same validation fixture; keep custom
Switchback experiments in the explicit research runtime until compatible
native kernels exist. Shared-memory pressure includes audio models, text
weights, caches, allocator overhead and the rest of the OS. Raw tensor byte
estimates are not guaranteed device fit.

## Target-device acceptance table (to fill on the actual hardware)

| Backend + exact revision | dtype / weight format | model | ctx 512 / 2k / 4k | prefill p50/p95 | decode p50/p95 | end-speech→meaningful audible PCM | peak RAM/VRAM | quality / cache gate |
|---|---|---|---|---|---|---|---|---|
| Windows CUDA baseline | F16/BF16 | validated standard text-only | pending | pending | pending | pending | pending | pending |
| Windows CUDA Q8 | Q8 weight-only | same | pending | pending | pending | pending | pending | pending |
| Apple Metal baseline | F16/BF16 | same | pending | pending | pending | pending | pending | pending |
| Apple quantized | supported format | same | pending | pending | pending | pending | pending | pending |

First compare numerical/cache and quality gates, then optimize actual p95.
Avoid unsupported third-party models or model-supplied code; this is a
local-first model lab. See [acceptance gates](ACCEPTANCE_GATES_RU.md).
