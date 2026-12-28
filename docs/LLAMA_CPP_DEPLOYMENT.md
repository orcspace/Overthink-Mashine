# Verified llama.cpp deployment path (Qwen3.5 text-only)

Status at preparation: official Linux CPU executable and converter source verified and runnable for help/version; direct model conversion, native loading and inference are **not yet measured**. No full-model work will run until the shared CPU/RAM slot is approved.

## Verified upstream

- Official release: [ggml-org/llama.cpp b13747](https://github.com/ggml-org/llama.cpp/releases/tag/b13747), 2026-12-28.
- Signed commit: [6a1e889f728c662bff50916d71152465b059c69f](https://github.com/ggml-org/llama.cpp/commit/6a1e889f728c662bff50916d71152465b059c69f), GitHub commit API verification returned true/valid. Commit tree is `94cedf13cc23939e8fd8fbd3d56f8568fb8d013e`.
- Official Ubuntu x64 CPU archive `llama-b13747-bin-ubuntu-x64.tar.gz`: 24,848,623 bytes, SHA-256 `7a46323aa9dd745e374e3f9a99ea2e0a078cd0e28101452f4d1077999b74faad`, matches the release asset digest from the [official GitHub release API](https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/b13747). `llama-bench --version` and `llama-server --version` executed on Debian 13 x86_64, reporting build 13747/commit 6a1e889f7, GNU 11.4.0 and local Zen4 CPU backend.
- Official [source archive pinned to commit](https://codeload.github.com/ggml-org/llama.cpp/tar.gz/6a1e889f728c662bff50916d71152465b059c69f): local SHA-256 `11f494e47903f1fe3e94f84a7b9651c910dacde2b0db5e07c58a905fa40aa78b`. Every one of 5,349 Git tree blobs was compared with its Git blob hash from the official recursive tree API; zero missing and zero mismatches.
- Pinned [conversion/qwen.py](https://github.com/ggml-org/llama.cpp/blob/6a1e889f728c662bff50916d71152465b059c69f/conversion/qwen.py) registers Qwen3_5ForCausalLM, Qwen3_5ForConditionalGeneration and Qwen3_5TextModel. Pinned [src/models/qwen35.cpp](https://github.com/ggml-org/llama.cpp/blob/6a1e889f728c662bff50916d71152465b059c69f/src/models/qwen35.cpp) implements the native full/linear attention hybrid and GDN operations.

Total archives downloaded ~65 MB; small sentencepiece/protobuf wheels installed locally (~1.6 MB). Executable and source tree retained external to the repository. No third-party model weights downloaded.

## Prepared conversion

The existing native standalone text-only directory contains 320 tensors and 752,393,024 stored parameters (1,504,791,232 payload bytes). Current source contains no custom Python code or auto_map, uses native Qwen2Tokenizer, and has no MTP weights. The metadata-only estimate for mostly Q8_0 is ~799.6 MB before tensor-specific F32 overrides and GGUF metadata (not a measured output file size). Free external disk after software preparation was ~5.4 GB.

The pinned converter advertises direct `--outtype q8_0`, allowing one final GGUF without a BF16 intermediate. Existing isolated Python environment torch 2.9.1 CPU / Transformers 5.3.0 / NumPy 2.6.0 successfully imports converter for help; pinned converter requirements recommend different package versions for general architecture support. Installed SentencePiece 0.2.0 and protobuf 4.25.8 in a dedicated small dependency directory. This is not yet proof the selected Qwen converter executes with these versions.

Run only after coordinating a heavy slot, with offline environment and a new (non-existing) destination in the workspace external to repository. No remote conversion option, no arbitrary model code and no paid API:

```bash
cd /path/to/llama.cpp
export PYTHONPATH="/path/to/converter-deps:$PWD/gguf-py"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
test ! -e /path/to/output/Qwen3.5-text-only-Q8_0.gguf
python convert_hf_to_gguf.py /path/to/text-only-checkpoint \
  --outtype q8_0 --no-nextn --outfile /path/to/output/Qwen3.5-text-only-Q8_0.gguf
```

Record conversion exit status and wall time, actual size (must be no greater than 0.9 GB), SHA-256, parsed GGUF architecture/dtypes/tensor count, and verify source digest unchanged. Do not retain partial files as valid output. No model weights or downloaded binaries should be committed.

## Matched deployment checks (only after conversion)

Use the verified executable with `-ngl 0`, fixed CPU thread count, fixed prompt/decode lengths, repetitions and full backend metadata; retain actual JSON output. Example bounded microbenchmark on random synthetic token inputs:

```bash
/path/to/llama-b13747/llama-bench -m /path/to/output/Qwen3.5-text-only-Q8_0.gguf \
  -ngl 0 -t 2 -p 32,128 -n 16 -r 3 -o json
```

This measures native llama.cpp GGUF runtime behavior, not voice latency or chat task quality. Do not compare speed against dissimilar PyTorch prompt/decode protocols. For quality probes, compare exact local tokenizer token IDs for fixed EN/RU prompts between native HF tokenizer and llama.cpp `/tokenize` endpoint, then run prompts as token arrays under deterministic greedy completion (`temperature:-1`, `n_probs` fixed, `cache_prompt:false`). Document top-k agreement or matched18 decision/typed-action results against original with identical prompt IDs and parsing rules. Cached-vs-fresh test must report actual reused-token counts and compare same-token continuation. Differences in logits or probabilities from Q8 quantization are expected; do not claim parity or deployability without tests.

Official pinned [server API documentation](https://github.com/ggml-org/llama.cpp/blob/6a1e889f728c662bff50916d71152465b059c69f/tools/server/README.md) documents token prompts, cache_prompt, tokenize and probability output.

Prepared evaluator: `experiments/llama_cpp_matched18.py`. It uses the prior report's exact 18 case IDs, fixed original system prompt hash and 48-token greedy bound, same local chat template with thinking disabled, compares prompt token IDs against GGUF tokenization before each completion, and strictly parses actual generated token IDs with original scorer. It starts the official server through a temporary **private Unix-domain socket only**, no TCP listener or web UI, and always terminates it; synthetic outputs/logs go to a fresh external directory. Separate bounded cache probes report actual reused-token counters and top returned probabilities, not full-logit parity. This script is syntax/help checked only, awaiting converted model and shared slot.
