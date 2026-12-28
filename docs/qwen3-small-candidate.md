# Strict whole-stack small text candidate: Qwen3-0.6B

Official model: [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B),
revision `c1899de289a04d12100db370d81485cdf75e47ca`. The publisher describes
multilingual support for 100+ languages/dialects and a non-thinking chat
mode. These are model-card capabilities, not measured local RU/EN task quality.

Pinned official metadata reports `model.safetensors` 1,503,300,328 bytes and
LFS SHA-256 `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`.
The seven selected canonical official weight/config/tokenizer files total
1,519,182,365 bytes (1.415 GiB), within the explicitly approved 1.5 GiB artifact
limit. Note that this exceeds 1.5 GB **decimal**, so these units are not
interchangeable. No model checkpoint is included in the repository.

The model ID is not a parameter-count measurement. Native config declares tied
word embeddings; the stored Safetensors tensor-element count, actual loaded
unique parameters, and alias identity must be reported separately. An apparent
extra stored embedding/output matrix may represent a duplicated tied alias;
only actual byte/alias inspection proves it. Do not infer all-stack fit from
the advertised 0.6B alone.

Reproduce header inventory first, without native model load:

```sh
python benchmarks/qwen3_small_challenger.py --model /local/Qwen3-0.6B \
  --provenance /local/qwen3_provenance.json --inspect-only --output qwen3_inventory.json
```

The native comparison uses the **exact same frozen routing system prompt**,
matched18 case IDs, same strict JSON evaluator, greedy 48 new-token bound,
CPU FP32/eager with four threads as the prior Qwen3.5 comparison. The official
Qwen3 tokenizer's `enable_thinking=False` template is used; its tokenization
need not match Qwen3.5, so input/output token counts are disclosed, and same
text/maximum new-token budget does not imply identical FLOPs. No prompt tuning
or tool execution. Once an exclusive model process slot is available:

```sh
python benchmarks/qwen3_small_challenger.py --model /local/Qwen3-0.6B \
  --provenance /local/qwen3_provenance.json --predictions /local/qwen3_preds.jsonl \
  --output qwen3_report.json --full98
```

Whole-stack ledger uses actual unique text weights after native load plus
GigaAM-v4 RNN-T vendor-rounded 238M ASR candidate and two actual Piper ONNX
serialized tensor inventories, conservatively reserving 2M for extra heads.
It also reports the stored core element-count ledger separately. Additional
learned VAD/endpointing/audio components need explicit counts. Neither a fit
under the nominal parameter ceiling nor a fast CPU text benchmark proves
real-time speech, speech quality, package disk size, GPU throughput or safe
tool execution.

## Actual verified storage inventory (no model load)

`experiments/qwen3_small_inventory.json` records the successful official
artifact download and SHA-256 verification. The 311 stored tensors are all
BF16, with **751,632,384 stored elements** / 1,503,264,768 payload bytes.
The stored token embedding and separate `lm_head.weight` each have shape
151,936 × 1,024; their full streamed tensor SHA-256 is identical
(`8f29acf519434862d95613b2b4f6b9d14933a5e4d16baebf8ac0b33b410acfb6`).
The config declares tied embeddings. Removing the duplicate **for logical
counting only** yields 596,049,920 potential unique parameters; the checkpoint
was not edited, and actual runtime alias/unique count remains a separate
verification before claiming model fit.

| Ledger | Count |
|---|---:|
| Stored core tensors + nominal 238M ASR + two Piper tensor inventories | 1,020,933,610 (exceeds 1B) |
| Potential logically tied core + ASR + Piper | 865,351,146 |
| Potential tied core + ASR + Piper + 2M head reserve | 867,351,146 |
| Remaining under nominal 1B for other learned components | 132,648,854 |

Only the first row is currently measured as a stored-core inventory; the
logical count is conditional on native model loading the declared tied alias.
ASR is vendor-rounded and unmeasured here; TTS serialized inventory includes
constants. The full stack is not yet a single jointly trained model, and
neither ledger is an exact application disk/RAM usage claim.

## Actual alias-only standalone export

`experiments/qwen3_tied_alias_export.py` creates a **new** local unsharded
Qwen3 checkpoint only when both stored aliases have matching shape, dtype,
and full SHA, and config explicitly declares `model_type=qwen3` and
`tie_word_embeddings=true`. It removes only redundant `lm_head.weight`, streams
one staged Safetensors file without a second temporary payload, validates every
retained tensor against the source bytes, copies configuration/tokenizer bytes
exactly, and commits into a newly created destination with no overwrite. A
separate manifest records checks. Four synthetic regression tests passed.

Actual export report `experiments/qwen3_tied_alias_export_report.json`:

- 155,582,464 redundant BF16 elements removed; 596,049,920 stored elements remain.
- 310 retained tensors all byte-identical to original.
- Weight artifact 1,192,135,096 bytes; SHA-256
  `e2c6471fedf92223e6bd28ac296e720f1ab91cecb531bc91c7cfe03b52daff98`.
- Original official source weight SHA unchanged; config and tokenizer files
  copied byte-exactly. No checkpoint weights published.
- Native loader/alias identity and runtime parity pending; stored count is
  measured, but deployability still requires native validation.

The comparison runner's optional `--dedup-model /local/new-dedup` verifies the
manifest against the original official source, loads the original native model
first, verifies tied alias identity and actual unique count; then unloads it,
loads the standalone duplicate-free checkpoint, compares two full prefill and
cached-decode probes at fixed tolerance and requires equal alias/count before
using that standalone model for the same matched18/full98 generation. These
are independent local inference checks, not a training or storage-compression
quality guarantee. Neither model is loaded simultaneously.

Tokenizer-only preflight (`experiments/qwen3_tokenizer_preflight.json`) uses
identical frozen semantic prompt text and matched18 IDs. Both official local
nonthinking templates ended in an empty think block on all prompts. Qwen3-0.6B
uses 6,663 total input tokens (p50 366.5, range 354–402) versus Qwen3.5-0.8B
6,620 (p50 362.5, range 354–396). This small 0.65% input-token difference is
explicit rather than assuming equivalent tokenizers, and no native weights
were loaded or generated text measured in this preflight.

Updated precise local header/serialized audio ledger (separate
`benchmarks/reports/whole_stack_parameter_ledger.json`): GigaAM-v4
239,446,813 + VAD 1,339,777 + both Piper 31,301,226 = 272,087,816 total
serialized audio elements. The actual duplicate-free text checkpoint's
596,049,920 + that audio inventory = **868,137,736**; with 2M head reserve
= **870,137,736**, leaving 129,862,264 under the strict nominal 1B ceiling.
This supersedes the earlier vendor-rounded ASR estimate for the inventory
ledger only. Actual quality, native runtime, memory, licensing and audio
latency remain separate acceptance criteria; no native generation claim yet.
