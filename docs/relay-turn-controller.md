# Lumi Switchboard / Voice Reflex — transactional turn controller

## Scope and result

A real **pure-Python local state machine**, not a speech recognizer, LLM, TTS
engine or external tool executor. It never performs a user action. Its job is
to keep those independently timed components from racing each other.

Implementation: `experiments/relay_turn_controller.py`. Unit tests exercise
partial ASR correction, immutable finalized transcript, explicit policy flags,
mutating-action confirmation, concurrent duplicate commits and claims,
cancellation, late side effects, and ordered/lost/duplicate audio callbacks.

## Protocol

1. **Begin:** `generation = begin_turn()`. Every new turn invalidates previously
   pending work and gets a monotonically increasing generation ID.
2. **ASR updates:** `update_transcript(generation, revision, stable_prefix,
   provisional_suffix, final=False)` returns an immutable
   `TranscriptTicket(generation, revision, digest, final)`.
   Revisions must increase; exact retries are idempotent. Old generations and
   older revisions are dropped. Stable text is append-only. The provisional
   suffix may be revised or removed as recognition improves. If a recognizer
   explicitly retracts stable text, use `restart_with_correction` to invalidate
   provisional caches/decisions and create a new generation.
3. **Speculative compute:** a classifier/LLM may start computation from stable
   text and tag results with its ticket. It may **not** call external tools,
   publish action results, or enter the dispatch queue. A partial transcript
   cannot commit. There is no audio continuation from partial text in this
   conservative prototype.
4. **Final:** finish ASR with the entire text as the stable prefix and an empty
   provisional suffix. The controller accepts one typed `Decision` for the
   exact current final ticket. Repeated identical commit is idempotent;
   conflicting repeats are rejected.
5. **Policy:**
   - Explicit negation is resolved **before** semantic STOP: “не
     останавливай” / “don't stop” is NO_ACTION, not cancellation. Ambiguous
     or low-confidence intents, including STOP, are clarification only. An
     empty transcript cannot become semantic STOP. A final, unambiguous,
     high-confidence STOP emits a STOP disposition immediately; the trusted
     application uses that disposition to cancel its current work. No tool
     execution is queued for any of these cases.
   - Tools are identified by an allowlisted name and canonical, bounded JSON
     arguments. The **application** owns each tool's effect policy; the model
     cannot downgrade a mutating operation to read-only.
   - Mutating actions and policy-marked sensitive reads require explicit owner
     confirmation bound to an opaque token and active generation. Only the
     trusted approval receiver may call `approve`; this token is **not**
     authentication. Model output, website content, tool result text, and
     arbitrary callers must not be treated as approval.
   - A numeric confidence flag is only an interface; the production classifier
     must establish calibration, distinguish negation/ambiguity reliably, and
     validate tool arguments against the actual schema.
6. **Dispatch:** `claim_tool(generation)` atomically removes one allowed work
   descriptor from the queue. The descriptor has an idempotency key and
   separately typed application effect. Repeated claims cannot duplicate it.
   Nothing is executed by the controller.
7. **Results:** the actual, separately authorized executor returns a typed
   `ToolResult` with generation, idempotency key, status, and whether an effect
   occurred (true/false/unknown). Only a matching, previously claimed key is
   accepted. Matching duplicates are ignored. Conflicts are audited. Results
   from a retired generation are recorded in a separate audit stream, never in
   the new conversational context.
8. **Audio:** `enqueue_speech` accepts only a current committed turn with a
   purpose appropriate to that decision. A tool-result speech chunk additionally
   needs the key of a current accepted tool completion. No speculative success
   claim before tool completion. Confirmation prompts queued before approval
   are discarded after approval. Chunks are deduplicated by identity, claimed
   one at a time in order, and enter the per-turn heard-speech record only after
   an explicit `finish_speech(..., played=True)`. Stale playback callbacks
   cannot populate new-turn history.
9. **Interrupt:** a trusted application event (e.g. explicit Stop button or
   confirmed semantic STOP) calls `cancel(observed_generation)` (not an
   unqualified global cancellation), fences both queues, invalidates approval,
   and cancels local decoder/audio work through the application's own cancellation
   mechanism. A stale cancellation cannot stop a newer turn. Speech-onset
   barge-in is not proof of semantic STOP: the audio layer may reversibly pause
   playback while listening, but must not treat partial or uncertain speech as
   definitive cancellation. This prototype has no automatic speech-onset pause;
   ambiguous STOP is side-effect-free clarification.

```text
ASR revision -> current ticket -> speculative model work (no effects)
                        |
                  final ASR ticket
                        |
                 atomic COMMIT
                        |
       clarify / speak / no-op / handoff proposal
                        |
                 approved tool intent -> CLAIM (idempotency key)
                        |
             matching result or separate late-effect AUDIT

All arrows carry generation IDs; interrupt retires the generation and clears
unclaimed work. Audio output also carries commit/chunk/result identifiers.
```

## Cancellation boundary and guarantees

The lock provides a linearizable, process-local commit/claim boundary. If
cancel wins before claim, the descriptor is removed and can never be claimed.
If claim wins first, an external worker might already have initiated an effect.
The state machine cannot undo a completed send, booking, or filesystem action.
A real worker needs a durable idempotency journal (including effect unknown
states), an independently verified authorization/context, last-moment revocation
checks where feasible, and truthful effect reconciliation. Identical in-memory
retries are safe; **exactly-once external side effects across process crashes,
network retries or multiple workers are not guaranteed** by this prototype.

The application must stop actual PCM playback and cancel model decoding
independently; controller queues alone cannot stop a sound card already playing.
For long-lived deployment, persist/reconcile audit events and unacknowledged
claims before pruning process-local dedupe state. The prototype stores only
hash signatures for completed historical callback dedupe, not their full text.
An audio chunk completion is all-or-nothing here; production should track actual
played PCM offsets/timestamps for partial spoken-fragment history.

## Tests and local measurement

```bash
python -m unittest discover -s tests -p 'test_relay_turn_controller.py' -v
python -m experiments.relay_turn_bench
```

19 tests passed. 5,000 warmed repetitions measured the Python state-machine
transitions of a full **synthetic** turn (ASR revision objects, commit/claim,
synthetic result, speech queue bookkeeping, retirement), not model latency,
GPU throughput, speech recognition, PCM playback, network latency, or voice
first-audio timing. See `experiments/relay_turn_bench_report.json` for the
actual measured environment and p50/p95. Any real-world voice latency figure
requires native audio+model measurement under noise, interruptions and
cold/warm device configurations.
