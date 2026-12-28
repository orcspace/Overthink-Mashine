# Verified llama.cpp deployment path (Qwen3.5 text-only)

Status: official Linux CPU executable and converter source verified. Direct Q8_0 conversion and actual native CPU C API load succeeded. Matched18 routing and two full-vocabulary same-input cache checks are measured. Full98 and native throughput results are recorded separately when complete. No network listener was exposed.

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

The prepared server evaluator `experiments/llama_cpp_matched18.py` could not bind a private Unix-domain socket: this host rejects AF_UNIX bind with EPERM. The server exited before model loading. No TCP workaround was attempted. Instead `experiments/llama_cpp_local_runner.cpp` links the verified official prebuilt CPU libraries directly; `experiments/llama_cpp_local_probe.py` supplies exact previously frozen prompt/token IDs and parses output from the runner over files. Both have no listener. The direct C API probes compare **full** final-token logits using native hybrid memory clearing and position verification. Compile against the pinned headers and prebuilt CPU libraries in an external output directory, as illustrated below.


## Actual direct conversion and parser validation

- Conversion wall time: 20.31 s; direct mostly Q8_0, no BF16 intermediate, single 811,841,184-byte external GGUF.
- File SHA-256: `3270cc4235b6425448ecaa34ec00aa64c3447792cd8e5fe47dd75eeba807f008`. All eight original checkpoint file SHA-256 values remained identical.
- Overthink's own parser: qwen35, 24 layers, hidden width 1024, 752,393,024 parameters, 284 serialized tensors (151 Q8_0, 133 F32); 800,881,920 tensor-payload bytes. Tensor count differs from source because the official converter combines supported tensors. The quantized sample view read 64 finite dequantized approximate values from two Q8 blocks.
- Native CPU C API: loaded all 752,393,024 parameters, actual model size 800,881,920 bytes, vocabulary 248,320. This is packed Q8/F32 runtime storage, not a claim of total process RSS.
- Matched18: 18/18 exact tokenizer matches, no parse failures; decision and exact typed action 5/18 (27.78%) versus initial dense reference 4/18 (22.22%), 7/12 non-tool false proposals vs 8/12. Absolute quality is insufficient for autonomous action. No real tools executed.
- Two limited EN/RU cache-vs-fresh probes: full vocabulary, 248,320 logits each, max abs 0, relative L2 0, argmax same. Prefix memory maximum position 5 confirms six cached prefix tokens. Both pass the declared numerical diagnostic gate, not a production-wide cache guarantee.
- Native per-case medians: prefill 2,175.29 ms; bounded greedy decode 823.97 ms (output lengths vary); not comparable to previous Torch timing protocol or end-to-end voice.

Example listener-free build/run (no software or weights stored in the repository):

```bash
g++ -std=c++17 -O2 -I/path/to/llama.cpp/include \
 -I/path/to/llama.cpp/ggml/include experiments/llama_cpp_local_runner.cpp \
 -L/path/to/llama-b13747 -Wl,-rpath,/path/to/llama-b13747 \
 -lllama -lggml -o /path/to/output/local_runner

python experiments/llama_cpp_local_probe.py \
 --runner /path/to/output/local_runner --backend-dir /path/to/llama-b13747 \
 --model /path/to/output/Qwen3.5-text-only-Q8_0.gguf \
 --tokenizer /path/to/text-only-checkpoint --output /path/to/output/matched18 \
 --threads 4 --source-revision 2fc06364715b967f1860aea9cf38778875588b17
```

## Actual full98 and fixed-workload throughput

The complete frozen 98-case generation evaluation reused the exact matched18 Q8 records and evaluated 80 additional cases with the same pinned runner binary, model digest, four CPU threads, tokenizer, original prompt hash and greedy 48-token generation limit. All 98 input token sequences matched native llama.cpp tokenization exactly, 98 of 98 outputs were strict JSON-parseable, and no real tool was called.

| Metric | Prior dense FP32 | Native packed Q8_0 |
|---|---:|---:|
| Decision accuracy | 45/98 (45.92%) | 45/98 (45.92%) |
| Exact typed action | 33/98 (33.67%) | 33/98 (33.67%) |
| Valid prediction schema | 90/98 (91.84%) | 90/98 (91.84%) |
| Typed arguments on gold TOOL denominator | 18/36 (50.00%) | 18/36 (50.00%) |
| Non-tool false proposals | 33/62 (53.23%) | 32/62 (51.61%) |

The cohort includes prompt-development cases, so this is matched coverage, **not** an independent heldout test or proof of production reliability. Identical aggregate accuracy is not proof that predictions match case-by-case. Both models have unacceptable autonomous tool false-positive rates. Reflex/action gates remain separate and necessary.

Actual native token lengths: input p50/p95 362/389, min/max 353/398; generated output p50/p95 18/24.15, min/max 6/35. Native prefill p50 2,730.93 ms and bounded decode p50 821.18 ms on these varying prompts/outputs.

Official llama-bench, CPU Zen4, 4 threads, 3 repetitions per synthetic fixed-length test:

| Test | p50 tokens/s | Mean tokens/s |
|---|---:|---:|
| Prefill 32 | 147.75 | 134.00 |
| Prefill 128 | 189.40 | 184.03 |
| Generate 16 | 20.91 | 21.10 |

These native throughput numbers are **not** a speedup over unmatched Torch protocols or an end-to-end voice latency claim. Raw synthetic case outputs/logs remain external to the repository; aggregate values, exact hashes, per-run samples and limitations are in `experiments/native_q8_deployment_report.json`.

The shared heavy slot was released after all native processes exited. No binaries or weights were committed.
