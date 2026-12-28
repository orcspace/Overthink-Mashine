# Lumi Relay voice model selection: bilingual RU/EN, strict 1B deployment budget

## Recommendation

For a serious local bilingual assistant, benchmark the newer **GigaAM-v4 RNN-T (238M)** as the principal streaming recognizer, rather than assuming a 39M Whisper variant is accurate enough. Pair it with the validated native Full text-only Qwen3.5 reference and two separately licensed Piper voices for the approximately-1B product; for a hard 1B whole-stack ceiling, compact or smaller text alternatives need their own independent quality gates. Preserve a transaction boundary between uncertain partial ASR and committed action intents. The tested Whisper tiny is a useful low-cost fallback or prototype, not a safe standalone intent source. Keep speculative ASR/tool proposals inert until stable endpoint, final words, canonical slots, confidence/risk checks and any owner approval.

### Primary-source comparison (verified current official docs/cards)

| Component | RU/EN coverage and size | License and online behavior | Decision |
|---|---|---|---|
| [OpenAI Whisper tiny](https://github.com/openai/whisper), [model card](https://github.com/openai/whisper/blob/main/model-card.md), [Systran CT2 conversion](https://huggingface.co/Systran/faster-whisper-tiny) | Multilingual ~39M parameters; this pinned CT2 model files 78.206MB | MIT code/weights; offline audio-window encoder/decoder. [Whisper-Streaming](https://github.com/ufal/whisper_streaming) adds overlapping-window local-agreement incremental policy, not a natively causal encoder. | Actually tested below; cheap but substantially imperfect transcription; no assumed live-streaming quality. |
| [GigaAM-v4](https://huggingface.co/ai-sage/GigaAM-v4), [official implementation](https://github.com/salute-developers/GigaAM) | Russian + English; RNN-T 238M, CTC 234M (vendor rounded counts) | MIT model card and repo; native streaming with 160/320/640 ms bounded future context, stateful partial/flush and ONNX streaming export, dual raw and formatted heads. Not zero-lookahead; chunk duration and algorithmic lookahead affect endpoint latency. | Strongest next RU/EN quality candidate inside compact budget. Subsequently staged and measured in the native component continuation below. Prefer reviewed pinned local source/export over unreviewed `trust_remote_code=True` execution. |
| [Vosk small EN/RU model list](https://alphacephei.com/vosk/models), [official API](https://github.com/alphacep/vosk-api) | Separate small US English and Russian models; official archive sizes about 40MB/45MB, not neural parameter counts | Apache-2.0 for both named small models, online Kaldi streaming API; language must be chosen/routed, code-switch behavior requires testing. | Useful lightweight native-streaming baseline. Archive byte size cannot prove a 1B parameter total; count its acoustic parameters/graph assets separately. |
| [GigaAM Multilingual-v2](https://huggingface.co/ai-sage/GigaAM-Multilingual-v2) | 21 languages including Russian, English and Kyrgyz, ~776M | MIT model card, native streaming; excellent potential for CIS language coverage per vendor. | Too large to combine with ~0.7B text core under strict 1B; alternate separate service only if cap relaxed. |
| [Piper current](https://github.com/OHF-Voice/piper1-gpl), [voice licensing](https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/LICENSING.md), [commercial voice list](https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/COMMERCIAL_USE.md) | Two single-language medium voices, EN Joe and RU Denis; actual ONNX inventory **15,650,613 serialized tensor elements per voice**, combined 31,301,226 including constants. Both pinned cards CC0 datasets, CC0 rdh base. | Current engine code GPL-3.0; separately respect voice/training-chain conditions. Default whole-sentence synthesis. [Split streaming option](https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/STREAMING.md) runs full sentence encoder then overlapped decoder chunks, allowing earlier PCM but not arbitrary causal token-by-token synthesis. | Excellent size candidate; evaluate voice quality, code-switch routing and engine distribution obligations before deployment. Actual resident offline whole-sentence benchmark below; true split-decoder streaming and naturalness remain untested. |
| [MMS-TTS Russian](https://huggingface.co/facebook/mms-tts-rus), [English](https://huggingface.co/facebook/mms-tts-eng) | Separate VITS speech models | CC-BY-NC 4.0; noncommercial restriction, whole utterance synthesis | Research only; not default commercial Lumi option. |
| [Silero TTS](https://github.com/snakers4/silero-models) | Separate Russian and English models | Official repo says default model weights CC-NC-BY, except specified CIS base voices MIT; verify exact model and downstream obligations. | Avoid noncommercial voices in commercial plan; no blanket RU/EN permissive assumption. |

Vendor GigaAM-v4 RNN-T reports 5.99% average Russian WER and 7.28% English on its specified full-context benchmark suites, 8.49% English in 640 ms streaming. These are developer-published figures on different corpora, not a direct comparison with our tiny FLEURS demo. GigaAM-v4 remains untested on the target workstation, real human command/audio conditions; subsequent synthetic and public-corpus native component evidence is below. The current project has no validated native multimodal speech model.

### Current Piper licensing is version-sensitive

Pinned revision `b35e8d70c72a6e090b48d2886a80bce91d8a9593` of `rhasspy/piper-voices` was actually downloaded. RU Denis and EN Joe model cards explicitly describe their data as CC0 and fine-tuning from rdh, whose pinned card explicitly states CC0 and training from scratch. Official Piper documentation warns that older copies of the same filenames were based on Lessac and may carry research/noncommercial restrictions; **do not use a historical same-named voice without checking its own card and full training chain.** Repo MIT label alone does not resolve voice-data or engine code licensing. Current GPL engine redistribution/integration obligations need separate review; CC0 voice training data is not a blanket legal guarantee. This is a model selection note, not legal advice.

## Strict parameter ledger

Budget here means deployed distinct model tensor elements, not just active parameters, compressed bytes, or one resident voice. Quantization cannot reduce the parameter count. Include both voices, ASR encoder/decoder heads, optional VAD, retrieval/tool heads, adapters, vision/MTP if deployed, and other learned components. ONNX inventory includes constants (not all trainable weights), a conservative numerical storage count; GigaAM count is rounded official 238M, so do not assert exact strict total until actual ASR/VAD files are inventoried.

| Text-core variant (text-only, unique) | Text count | + 238M GigaAM-v4 + both Piper voices | Margin to 1B before VAD/head |
|---|---:|---:|---:|
| Original dense width3584 | 752,393,024 | 1,021,694,250 | −21,694,250 |
| Hypothetical width3136 in 22 middle layers | 722,115,392 | 991,416,618 | 8,583,382 |
| **Hypothetical width3072 in 22 middle layers** | 717,790,016 | **987,091,242** | **12,908,758** |
| Experimentally tested width2688 text surgery | 691,837,760 | 961,138,986 | 38,861,014 |

Width3072 (or matched heterogeneous average width3072) is a promising **next** architecture hypothesis: it keeps more text channels than width2688 while reserving about 12.9M for other components. It is not a quality-tested winner. Full Switchback stored text ~812.95M plus GigaAM-v4 exceeds 1B even before TTS; a Fast **active** count cannot be used as a stored count. Retaining the full Qwen vision package would add roughly 100.6M loaded weights and violate these GigaAM budgets. Remove it only through an explicitly validated text-only architecture and account for all remaining deployed tensors; do not count only a subset and call the system 1B. A leaner Whisper tiny variant plus original text and both voices would total approximately 822.69M text-only (before VAD/heads), but quality may be unacceptable. A strict budget alternative is Vosk with an explicit non-neural/FST size ledger, not an assumed neural count.

On likely target Windows desktop RTX 3070 8GB VRAM / 16GB RAM, use independent queues and test ASR/TTS on CPU integer/ONNX backends while reserving GPU memory for text core where practical. Rough weight storage alone: compact text ~1.4GB at FP16, GigaAM ~0.48GB at FP16, two Piper ONNX voices ~126.44MB. These exclude runtime allocations, KV/GDN state, caches, activation scratch, allocator overhead, mmap and GPU/CPU duplication; they do not establish target fit or speed. On a 16GB Mac mini/unified-memory target, test actual runtime/architecture compatibility; do not assume CUDA or Apple GPU support. Stream TTS sentence/decoder chunks and bounded-context ASR; instrument actual endpoint truth, committing final transcript, meaningful PCM readiness, audible playback and barge-in cancellation via `voice_latency.py`.

## Actual tiny ASR CPU result

Model `Systran/faster-whisper-tiny` pinned `d90ca5fe260221311c53c58e660288d3deb8d356`, CPU CTranslate2 INT8, 2 threads, beam=1, temperature=0, VAD disabled. Public [FLEURS CC-BY-4 dataset](https://huggingface.co/datasets/google/fleurs) pinned `70bb2e84b976b7e960aa89f1c648e09c59f894dd`, first 3 distinct dev sentence IDs per language in archive order restricted to 2–15 s duration, not selected by model output. Reference strings from dataset normalized transcription. Complete pre-recorded WAV supplied before recognition. No audio files or weights in repository; sample identifiers, hashes, reference/hypothesis and measurement report allow reproduction under the dataset's CC-BY attribution.

| Condition | EN | RU |
|---|---:|---:|
| Known-language mean unique-clip micro WER | 12/46 = 26.09% | 20/55 = 36.36% |
| Known-language warm whole-ASR p50 / p95 (6 runs per language) | 412 / 717 ms | 436 / 872 ms |
| Known-language warm component RTF p50 | 0.083 | 0.045 |
| Auto-language whole-ASR p50 / p95 (3 runs per language) | 693 / 721 ms | 783 / 795 ms |
| Auto-language detected correct clip language | 3/3 | 3/3 |

Auto mode yielded same word errors on these six clips. Resident model load 518 ms (file hashes read first, OS cache not cold), first measured call 445 ms, peak sampled process tree RSS ~298MB (950MiB monitored cap). These are tiny illustrative samples, not representative WER, code-switched or command slot accuracy, real-time endpointing, live streaming or production latency. Low-quality proper noun/number transcriptions motivate conservative tool gating and stronger ASR evaluation. One or two warm runs of a clip count once for WER; sample p95 is unstable. Full report `benchmarks/reports/voice_whisper_tiny.json`.

Piper ONNX inventory report `benchmarks/reports/voice_piper_budget.json` counts initializers and tensor attributes without execution, external data loading or shape inference. Both files each 63,221,984 bytes, FLOAT tensor elements 15,650,521 each plus INT64/INT32 constants. No claim that all 31.3M elements are learned parameters or that this version of the voice has been listened to. Both current cards require Piper ≥1.5.

## Actual current Piper RU/EN component benchmark

Official `piper-tts==1.9.3` Python runtime, ONNXRuntime 1.32.0 CPU execution provider, explicit two intra-op threads, one inter-op thread. The pinned current RU Denis and EN Joe voices were loaded sequentially; 10 benign synthetic single-sentence utterances per language repeated three times after one first-call sample. PCM converted in memory, no audio saved or played. Actual Python `PiperVoice.synthesize` implementation yields a **complete synthesized sentence**; every measured utterance returned one chunk. Thus first PCM readiness here is whole-sentence output, not genuine token/audio streaming or first meaningful audible playback. The optional C/libpiper split-decoder path was not present in the tested Python runtime and was not measured.

| Actual component metric | RU Denis | EN Joe |
|---|---:|---:|
| Resident warm whole-sentence p50 / p95 (30 runs each) | 209.21 / 372.31 ms | 215.86 / 554.53 ms |
| First complete sentence PCM p50 / p95 | 209.15 / 372.24 ms | 215.82 / 554.45 ms |
| Resident warm waveform RTF p50 / p95 | 0.0857 / 0.1260 | 0.0956 / 0.1635 |
| Model/ORT session initialization | 861.37 ms | 331.28 ms |
| First call after load | 261.75 ms | 269.62 ms |

Peak sampled process-tree RSS ~301MB below 950MiB watchdog cap. Files were hashed before load (OS cache not guaranteed cold); both voice sessions were not held resident together. Stochastic voice durations vary. Waveform-energy onset (~249ms RU, ~244ms EN median) is leading acoustic delay inside generated waveform, not measured speaker/device output. No naturalness, intelligibility, streaming continuity, code-switch quality, live cancellation or target hardware claim. Report: `benchmarks/reports/voice_piper_component.json`; script `benchmarks/voice_piper_probe.py`. Additional Piper wheel 34.8MB + pathvalidate 24KB reused ONNXRuntime. Approximate combined payload/wheels for all audio studies ~344MB (HTTP overhead/cache excluded); no large model slot or paid compute used.

## Reproduction

Use an external scratch directory, do not commit audio/weights. Network fetch script pins source revisions and reads only bounded portions of public FLEURS compressed tar files without extracting archive paths. Model download sizes are pinned; reports include SHA256s. On tested run additional packages wheels ~100.8MB, Whisper model files ~78.2MB, FLEURS TSV/tar consumed ~3.7MB, Piper two model/card/config sets ~126.46MB, total application payload/wheel sizes approximately 309MB before the optional Piper runtime wheel (~344MB including the actual synthesis benchmark; HTTP protocol overhead/cache not included; full archives not downloaded). ASR and TTS one process each supervised below 1GB RSS; no paid compute.

```sh
python -m pip install 'faster-whisper==1.2.1' 'ctranslate2==4.9.5' 'av==16.1.0' 'onnxruntime==1.32.0' psutil
python -m benchmarks.prepare_asr_demo --output-dir /tmp/relay-asr-demo --samples-per-language 3
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python -m benchmarks.voice_asr_probe --demo-dir /tmp/relay-asr-demo --output /tmp/relay-asr-report.json --threads 2 --repeats 2
# Separately optional, local storage only; ONNX parser extra installed:
python -m benchmarks.inspect_piper_voice_budget --scratch /tmp/relay-piper-voices --report /tmp/relay-piper-budget.json
python -m pip install piper-tts==1.9.3
python -m benchmarks.voice_piper_probe --voices /tmp/relay-piper-voices --budget-report /tmp/relay-piper-budget.json --output /tmp/relay-piper-component.json --threads 2 --repeats 3
```

Next: use a fresh licensed bilingual/English/Russian/Kyrgyz command corpus with disjoint speakers and code-switch/number/app-name/noisy tests, safe VAD/endpointing, and paired actual loopback playback latency. Train/tune only on calibration/dev, keep a blind deployment acceptance fixture. Measure GigaAM-v4 160/320/640ms stream quality/latency and CPU/ONNX INT8 decoder behavior before selecting it, compare Vosk and Whisper on the same clips, and include exact slots and false/missed tool acceptances. No unreviewed remote code, no unnecessary cloud ASR/TTS dependency, no claims of speech-to-speech reasoning until validated.

## Precise GigaAM staging ledger

Official RNN-T revision `9fe3ebf50c9e0cce5eed60d546938632238b6a96` was subsequently staged under an explicitly approved separate ≤0.6GB download budget, outside this repository. `model.safetensors` (official LFS SHA256 `2c38690c38edbd9dfc2190f1a2dacdcfbea2a692078457fc145a6034c031840a`) is 486,276,070 file bytes and contains **239,446,813 serialized tensor elements**, 235,781,019 F16 + 3,665,794 F32. The VAD assets are a separate 5,378,188-byte Safetensors checkpoint with **1,339,777 F32 elements**. Actual storage count is more conservative than the vendor's 238M rounded model parameter figure, and includes preprocessor/buffer tensors. Both voice ONNX files already counted 31,301,226 serialized elements. Total staged GigaAM files 491,871,655 bytes; no pickle checkpoint or network model execution.

Using the conservative actual ASR+VAD+both TTS storage ledger:

| Text-only variant | Total serialized/estimated deployment elements | Margin to 1B |
|---|---:|---:|
| Original 3584 | 1,024,480,840 | −24,480,840 |
| Hypothetical 3136 | 994,203,208 | 5,796,792 |
| Hypothetical 3072 | **989,877,832** | **10,122,168** |
| Existing 2688 experiment | 963,925,576 | 36,074,424 |

The ≤1B conclusion still needs the real deployed native text derivative and additional tool head/other model tensors counted. GigaAM-VAD files are included in the ledger regardless of whether our short-clip ASR test invokes VAD. No vision/MTP budget assumed. The source model wrapper loads local VAD asset locations even when short-clip VAD is not used; therefore both official assets were staged. On CPU the official wrapper expands its model to FP32, so actual inference RSS is a separate measurement, not 486MB.

Static source review: pinned `modeling_gigaam.py` SHA256 `dc0b2b56e98c55dddcce2ec6400ea8df3958883a700c153a869577bcf4f52db8`, native class and config imported only from explicitly reviewed local file, not `AutoModel` remote dynamic dispatch. `cached_file` usage in wrapper is restricted to pre-staged tokenizer/VAD assets and local-only mode; config dynamic `_target_` names are exactly allowlisted native classes, no interpolation. The source's ffmpeg subprocess helper and ONNX export/write helpers are not used in the benchmark inference path. Benchmark decodes local public WAVs in advance to bounded mono tensors, calls direct native model forward/decode and `create_stream`, buffers actual 160ms packets with 160/640ms future-context settings. It denies outbound Python sockets/DNS during this local-only probe and sets offline HF environment; this is defense in depth, not a C-level process sandbox. Streaming publishes **deltas**, concatenated once per packet and final flush, not repeatedly concatenating a partial cumulative transcript. Config lacks language conditioning, so reference RU/EN labels are used for quality reporting but are not claimed to force the model's language.

Prepared command benchmark uses `benchmarks/voice_synthetic_commands.json` (source text frozen before synthesis/ASR): 24 independent authored toy commands, 12 each RU/EN, plus eight predeclared 10dB additive white-noise variants. Audio generated by the same pinned Piper voices and kept outside repo. These synthetic utterances cover timers/numbers, app names, negation/correction, hypothetical and out-of-scope requests, literal punctuation words. Critical groups are exact ordered lexical alternatives (e.g. digit or spoken number forms), not a semantic slot parser. Clean Whisper tiny EN WER 16.05%, all-critical 8/12; RU WER 63.24%, all-critical 1/12; noise subset EN all-critical 3/4, RU 0/4. Noise matched clean subset separately reported; avoid comparing unmatched full-clean and noisy-subset metrics. This measures TTS→ASR on generated speech with reference text, not natural human ASR quality or executed actions. The poor critical group retention reinforces fail-closed behavior. The same audio hashes are retained for later GigaAM comparison; no execution of commands. Report `benchmarks/reports/voice_whisper_synthetic_commands.json`.

## Actual GigaAM-v4 native offline + stateful streaming evaluation (completed)

The full reviewed native RNN-T model was subsequently **loaded and tested** on the allocated CPU slot. The HF Transformers 5.3 `from_pretrained` meta-init path failed because torchaudio MelSpectrogram performs scalar-valued filterbank validation on meta tensors. This is preserved as a compatibility caveat, not a successful load. The successful path imported the SHA-verified local native class directly, supplied exact local SentencePiece tokenizer paths, constructed real CPU tensors, and strict-checked **every native state key and shape** against the pinned Safetensors checkpoint before copying each weight individually as FP32. No `trust_remote_code`/AutoModel remote dispatch. Actual loaded unique parameters **238,476,189** plus **10,624 buffer elements**; deployed storage ledger remains the conservative ASR+VAD+TTS serialized count above. VAD assets inventoried but not executed. Model initialization/copy 4.42s (file hashes read first; OS not cold), observed worker peak RSS 1.803GB, limit 2.8GiB; complete subprocess wall time 129.85s. CPU cloud, four threads, not target hardware.

Same six public FLEURS waveforms as Whisper tiny (three English and three Russian, reference words 46/55). GigaAM runs both raw and formatted E2E heads, no forced language conditioning in this bilingual checkpoint. Word-error rates below are micro sums (small sample, punctuation-insensitive, no numeral normalization):

| ASR path | EN raw WER | RU raw WER | EN formatted E2E WER | RU formatted E2E WER |
|---|---:|---:|---:|---:|
| Whisper tiny offline, known language | 26.09% | 36.36% | — | — |
| GigaAM-v4 native full context | **8.70%** | **14.55%** | 10.87% | 10.91% |
| GigaAM-v4 native stream, future context160ms | 13.04% | 14.55% | 13.04% | 14.55% |
| GigaAM-v4 native stream, future context640ms | 15.22% | 14.55% | 15.22% | 10.91% |

GigaAM full-context component median EN446ms/RU621ms (four threads); earlier Whisper EN412ms/RU436ms used two threads and INT8 versus GigaAM FP32, so this is **not a matched latency race**. Native streaming used 160ms prerecorded packets delivered at their actual audio-availability schedule and distinct stateful decoder instances; context160/640 controls model lookahead/internal execution geometry rather than pretending each packet is an independent offline utterance. No future packet was submitted early. Partial deltas appended once, followed by flush. Results:

| Paced native stream metric (p50 / p95 across 3 clips per language) | Context160 EN | Context160 RU | Context640 EN | Context640 RU |
|---|---:|---:|---:|---:|
| First nonempty raw partial wall ms from scheduled utterance start | 1823 / 2014 | 2243 / 2627 | 2241 / 2282 | 2275 / 2827 |
| Final flush complete after scheduled end of audio, wall ms | 252 / 453 | 220 / 315 | 255 / 373 | 190 / 236 |
| Compute RTF (sum actual model packet+flush compute / supplied audio duration) | 0.840 / 0.875 | 0.766 / 0.783 | 0.315 / 0.316 | 0.282 / 0.292 |

Context640 used substantially less CPU compute on these sequences, but English first partial arrived later and the raw EN WER was slightly worse. Context selection requires larger matched command and live audio evaluation. These are actual native incremental ASR computations with simulated/paced prerecorded input, not microphone endpoint detection or production streaming service latency. First nonempty partial may be incomplete text, not a stable committed intent. Flush timing excludes real VAD/endpoint detection, caller or audio-device overhead.

### Same synthetic command audio: GigaAM-v4 vs Whisper tiny

All 24 clean command texts plus eight predetermined white-noise 10dB examples were synthesized once with pinned RU/EN Piper voices, hashed and used unchanged for both ASR models. No actual tool or action executed. This is a **synthetic speech/cascade evaluation**, not a natural-human command benchmark; exact ordered lexical critical groups are a transparent proxy, not semantic parser/authorization accuracy.

| Clean 12 clips/language | English WER | English all-critical | Russian WER | Russian all-critical |
|---|---:|---:|---:|---:|
| Whisper tiny | 16.05% | 8/12 | 63.24% | 1/12 |
| GigaAM raw head | **2.47%** | **11/12** | **1.47%** | **12/12** |
| GigaAM formatted E2E | 16.05% | 10/12 | 11.76% | 11/12 |

For matched predeclared noisy subset (four clips/language), GigaAM raw WER changed EN 0→14.29% and RU 0→6.25%; all-critical changed EN4→3/4 and RU4→4/4. Formatted head WER on noisy subsets EN28.57% / RU37.50% partly reflects text normalization differences. Actual GigaAM offline synthetic component p50 EN275ms/RU276ms (4 threads). Raw head retained 29/30 English and 30/30 Russian critical groups on clean generated speech. This is favorable comparative evidence for raw transcript handling under the proposed bilingual compact design, but lexical retention alone is not sufficient for mutating tools, and no generalization to real voices/noise or code-switch quality is assured. Keep formatted transcript for presentation when helpful and use raw/normalized exact slot binding for policy only after trusted final transcript and authorization.

Canonical report `benchmarks/reports/voice_gigaam_component.json` contains all six offline and both six-clip streaming runs, per-packet computation/arrival observations, same 32 synthetic ASR hashes/references/hypotheses, shape/storage ledger, loaded parameters, RSS monitor and compatibility notes. Model process exited after completion, no audio or weights added to repo. Reproduction on local CPU Torch/torchaudio/HF dependencies with staged verified assets:

```sh
python -m benchmarks.prepare_gigaam_demo --output-dir /tmp/gigaam-model
# Optional synth command set generated with current pinned Piper assets:
python -m benchmarks.voice_command_probe generate --voices /tmp/relay-piper-voices --budget-report /tmp/relay-piper-budget.json --output-dir /tmp/relay-commands
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python -m benchmarks.voice_gigaam_probe --model-dir /tmp/gigaam-model --demo-dir /tmp/relay-asr-demo --commands-dir /tmp/relay-commands --output /tmp/gigaam-actual.json --threads 4 --rss-limit-mib 2800
```
