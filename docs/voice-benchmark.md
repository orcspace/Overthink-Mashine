# Voice-stack benchmark and integration contract

## What is actually measured

The current experimental system validates a text model and a deterministic turn/controller, not an end-to-end speech model. This harness allows a real microphone/streaming ASR → endpoint → commit → LM → TTS → device pipeline to provide observed timing data without mixing stages or claiming simulated speech performance. It does not itself listen, call providers, execute actions, or emit speech.

`benchmarks/voice_latency.py` defines a monotonic-time event recorder, interruption epochs, strict JSONL replay validation, stage reduction, percentile aggregation and quality metrics. It uses only timestamps, generation identities, provenance and semantic roles. Raw microphone audio, transcripts and credentials should not be stored in generic latency traces. Audio quality studies can use separate consented or public evaluation corpora.

### Local offline TTS component (actual)

Existing system Flite CMU English SLT voice on the cloud Linux CPU, 10 harmless assistant utterances repeated three times. No network model download, no audio files retained. The 30 fresh FFmpeg process measurements (OS page cache not flushed) and 30 warm resident in-process calls are grouped separately.

| Observed metric | p50 | p95 |
|---|---:|---:|
| Fresh FFmpeg process → first PCM byte pair on pipe | 138.34 ms | 214.47 ms |
| Fresh FFmpeg process → whole waveform received | 144.67 ms | 225.05 ms |
| Resident Flite request → whole waveform generated | 29.00 ms | 49.35 ms |
| Resident Flite request → waveform serialized/read | 29.22 ms | 49.74 ms |
| Fresh process waveform RTF | 0.0551 | 0.0948 |
| Resident waveform RTF | 0.0126 | 0.0143 |

Resident library/voice initialization took 2.19 ms on this run; first synthesis (excluded from warm sample) took 21.78 ms. Fresh-process and resident frontends produced different waveform durations and leading silence for the same texts; the speed comparison is indicative rather than a strictly identical-output experiment. Acoustic onset in the waveform was detected with a 10 ms RMS window above -40 dBFS; this is only a proxy for non-silence, not semantic comprehension. Full report: `benchmarks/reports/voice_flite_component.json`.

**Important:** this is whole-utterance synthesis, not streaming synthesis, and a pipe byte is not audible playback. It is an available local English-only smoke component, not a recommendation for final voice naturalness or Russian speech. No Russian voice or local ASR acoustic/language assets were found on this machine, so Russian TTS and ASR WER, endpointing, actual playback and cancellation latency are **unmeasured**. No hardware-target latency/VRAM claim follows from this run. Real-time factor is wall time / audio duration, not first-response latency.

For the subsequently measured actual RU/EN neural Piper voices and public bilingual Whisper tiny ASR component, see [voice-model-budget.md](voice-model-budget.md). Those results are still offline components, not end-to-end live streaming.

## Real event integration

Use a common monotonic nanosecond clock for process-local events. For an external device/provider, align event clocks or timestamp callback arrival with explicit provenance; do not subtract raw server wall clocks from local monotonic values. The recorder enforces monotonic ordering. Speech-end truth should be an independently annotated audio timestamp in an offline benchmark or a clock-aligned source marker; if it is known retrospectively, merge it in timestamp order during replay rather than stamping it with callback arrival. Missing ground truth means end-of-speech latency is unavailable, not zero.

| Event | What must actually occur |
|---|---|
| `speech_start`, `speech_end_truth` | Ground-truth user speech boundaries (not endpoint callbacks). |
| `asr_first_partial`, `asr_final` | First partial and finalized ASR result availability. Log hypothesis content separately only when needed for consented WER evaluation. |
| `endpoint_detected` | VAD/endpoint commits boundary; signed truth-to-endpoint lag reveals early cuts. |
| `intent_committed` | Final authoritative intent and slots accepted by controller; not provisional partial or speculative tool work. |
| `lm_start`, `lm_first_token` | Language-model call starts and first token delivered. |
| `lm_first_meaningful_text` | First complete answer/clarification/confirmation segment safe for synthesis; not hidden thought, empty filler, or an unfinished command. |
| `tts_requested`, `tts_first_pcm`, `tts_pcm_chunk` | Synthesis request, first ready PCM and further PCM deliveries. Set semantic role for each segment. |
| `playback_first_pcm`, `playback_pcm_chunk`, `playback_end` | Actual device/rendered output boundaries, preferably hardware/loopback aligned. First sample scheduling/queue insertion is not device playback. Account for leading silence and label audible output accordingly. |
| `interrupt_detected`, `cancel_dispatched`, `playback_stopped` | Barge-in detection, cancellation signal emission, output actually stopped/drained. Increment epoch atomically on interruption and pass original epoch to every async callback. |
| `turn_end` | Final normal/cancelled turn boundary. Interrupted cases are not successful normal completions. |

Roles distinguish `backchannel` from meaningful `answer`, `clarification`, `confirmation`, `tool_result`. An early acknowledgment does not reduce first meaningful answer latency. `tts_first_pcm` represents answer-tagged data readiness, while `playback_first_pcm` is intended to be actual audible-onset evidence for that role, not first queued bytes. For multiple simultaneous semantic response streams, introduce explicit segment IDs and pair each request to its matching callbacks; the current reducer assumes one primary meaningful response per turn. Mark every relevant late PCM chunk (`tts_pcm_chunk` / `playback_pcm_chunk`) to expose stale callbacks; recorder flags them but does not stop sound itself. The playback layer must reject stale generation before rendering and flush/drain accepted in-flight audio. Test external effects separately; mutating tool calls may not be launched from a partial transcript or unauthorized intent.

Example usage (the callbacks shown below are schematic, not measured):

```python
from benchmarks.voice_latency import Recorder, reduce_trace
r = Recorder('turn-42', 'my-device-asr-lm-tts', 'warm', 'observed_device')
generation = r.epoch
# On actual callbacks in the pipeline:
# r.mark('asr_first_partial', epoch=generation)
# r.mark('endpoint_detected', epoch=generation)
# r.mark('asr_final', epoch=generation)
# r.mark('tts_requested', epoch=generation, role='answer')
# r.mark('tts_first_pcm', epoch=generation, role='answer')
# r.mark('playback_first_pcm', epoch=generation, role='answer')
# On barge-in:
# new_generation = r.interrupt()
# r.mark('cancel_dispatched', epoch=new_generation)
# old_generation callbacks are retained as stale markers but must never render.
# r.mark('playback_stopped', epoch=new_generation)
report = reduce_trace(r.snapshot())
```

`observed_component` excludes device-output metrics, even if playback markers are accidentally passed. `simulated_replay` is explicitly separate from observed measurements. Never aggregate these provenances together. Cold process, resident warm, and unknown state are also grouped separately. P50/P95 are computed within the same condition, phase and provenance, with sample/missing counts. Include failed, interrupted and missing stages in the denominator; do not hide them by sampling only successful cases.

## Latency-budget targets to test, not results

A practical **initial target** for ordinary short conversational responses might be p95 of ≤1,000 ms from true user speech end to meaningful audible answer onset, with a separate p95 barge-in-to-silence goal ≤100 ms. Those are proposed usability goals, not observed performance or promised service levels. Break down endpoint lag, final-ASR tail, commit overhead, LM first meaningful text, TTS first ready PCM, and PCM-ready-to-audible-device time. Stage timing overlaps in a genuine streaming pipeline, so summing stage p95 values is not a valid end-to-end p95; compute per-turn end-to-end from paired timestamps. Measure actual chunk arrival vs playback consumption and underruns, sustained real-time factor, TTS synthesis cancellation and stale output. A provider that generates full speech then chunks the stored waveform does **not** qualify as true streaming; genuine streaming means initial answer PCM is produced while later text/audio is still being generated, with independently recorded text and PCM progress.

Before optimizing to a single number, collect at least 100 representative turns per language/condition when practical, report cold/warm separately, repeated utterance vs new utterance, short/long cases, quiet/noisy and code-switched audio, speech overlap and mid-answer interruption. WER = summed word Levenshtein errors / summed reference words, reported by language. The provided scorer does Unicode NFKC/casefold and punctuation-insensitive tokens; it does not normalize Russian `ё`/`е`, spoken numerals or semantic synonyms. Define those rules explicitly before test runs. Slot accuracy compares canonical exact slot keys/values, penalizes missing and extra slots; also report exact-all-slots per case, false tool acceptance, clarification, and interrupted side-effect safety. Use known disjoint speaker/utterance splits and report corpus/license, audio conditions, sample counts, model revision, device, threads, dtype, backend and power environment.

## Reproducible commands

```sh
# Deterministic trace fixture only: this output is labeled simulated, not measured.
python -m benchmarks.voice_latency benchmarks/voice_trace_fixture.jsonl --output /tmp/replay.json
python -m unittest discover -s tests -p test_voice_latency.py -v
# Optional installed local Linux Flite component, English only:
python -m benchmarks.voice_flite_component --output /tmp/flite.json --repeats 3
```

The native text checkpoints and controller experiments are complementary: model quality, tool correctness and actual audio latency are separate acceptance gates. No paid models, pretrained speech downloads or claimed real voice deployment are part of these measurements.
