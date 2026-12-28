# Relay durable tool-intent journal (local research prototype)

`experiments/relay_tool_journal.py` adds a SQLite durability layer to the existing transactional turn controller. It never invokes an external tool, authenticates a user or generates speech. It is separate from the model-lab API/MCP service. The broker and owner-confirmation channel remain trusted application components; model output, ASR text, web content, or an untrusted external service cannot authorize `register`, `claim`, `complete`, or `reconcile` calls.

## Identity and persistence

- One durable monotonic generation allocator (`allocate_generation`) is shared by fresh controller instances using the same database, with **one active assistant generation per journal**. Every allocation atomically cancels older PENDING/unclaimed intents; stale register/claim is rejected even if a separate controller still believes its local generation is current. Claimed old effects remain preserved and can receive durably recorded late completions, but those callbacks are not forwarded into old controller context. Independent sessions require separate journals or an explicit session-scoped future design. The controller's optional `generation_allocator=journal.allocate_generation` advances on new turns, trusted cancellation and explicit stable-prefix correction, and fails closed on allocator failure/nonmonotonic values. Default controller behavior remains the existing in-memory mode. Do not use a fresh empty journal as recovery from a previous active one.
- A `ToolWork` carries generation, committed transcript key, idempotency key, canonical `ToolIntent` and effect class. Idempotency key is recomputed from commit key, exact tool name and canonical JSON args. Journal stores the SHA256 of args, generation, commit key, tool name and effect class; one immutable intent row per generation. The actual args remain in the trusted controller/broker work descriptor, not reconstructed from the journal after a restart.
- SQLite `BEGIN IMMEDIATE` serializes state transitions across processes, WAL and `synchronous=FULL` are requested on local filesystem, new DB is mode 0600 where supported. Atomic claim generates one unpredictable capability token, stores only its SHA256, and returns the raw token to the winning broker. No repeat claim returns a capability. Audit events are append-only, identities are protected by SQL triggers. Result summaries and reconciliation evidence references are hashed, not stored raw. These hashes are **not encryption** and low-entropy strings can be guessed; restrict DB permissions, WAL/backups and retention in a production app. Do not use an untrusted/shared directory or remote filesystem with uncertain SQLite lock/durability behavior.

## State machine and meaning

```
PENDING ── atomic claim ──> CLAIMED ── verified completion ──> CONFIRMED / FAILED / CANCELLED
   │                             │
   └── cancel-before-claim ─> CANCELLED    └── timeout/crash/unknown ─> EFFECT_UNKNOWN
                                                                      │
                               explicit trusted verification only ────┘
                                     CONFIRMED / FAILED / CANCELLED
```

Terminal and unknown states **never** become pending or grant another claim for the same idempotency key. `confirmed` means trusted executor reported success with known effect disposition; a no-op success can have effect=false. `failed` may still have effect=true (the effect happened before the operation failed); never retry merely based on failure. A timeout, unknown status or unknown effect disposition records `effect_unknown`; no success speech is justified by an unknown outcome. For read-only tools, claiming effect=true is rejected as conflicting with the declared policy. Recovery also conservatively blocks read-only claimed work; a future separate policy could safely re-run selected verified read-only requests, not implicitly retry mutations.

Duplicate identical registrations/completions are inert; conflicting identities or result callbacks are rejected/audited without overwriting accepted state. Cancel-before-claim is terminal with effect=false. Cancel after claim is not rollback. If the application can verify it had not yet sent/executed the authorized work, it may submit `CANCELLED_BEFORE_EXECUTION` with the exact claim token; otherwise mark unknown and reconcile.

## Trusted execution boundary

```python
from experiments.relay_turn_controller import TurnController
from experiments.relay_tool_journal import IntentJournal, claim_current, complete_current

journal = IntentJournal('/trusted-local-data/relay.sqlite')
controller = TurnController(trusted_tool_allowlist, generation_allocator=journal.allocate_generation)
# Existing controller receives final authoritative transcript/decision and exact
# trusted owner approval where required. Only its approved ToolWork is eligible.
claim = claim_current(controller, journal, generation)
if claim is not None:
    # NO execution is implemented here. A trusted broker must recheck current
    # generation, authorization, canonical args, target and effect class, then
    # perform the specific authorized action with provider idempotency if possible.
    # If cancelled before actual dispatch, record verified no-execution instead.
    pass
# On trusted executor callback, complete_current(controller, journal, claim, result)
```

`claim_current` first obtains the controller's local atomic claim, registers exact immutable work, then takes a durable claim. It checks both controller-local and durable current generation before and after the durable claim; if the journal epoch advances during claim, it records verified cancellation before dispatch and grants no execution capability. The caller must check `journal.is_current_generation(generation)` and controller authorization again immediately before dispatch. There is no external action in this path. If journaling fails, fail closed (do not execute). The controller already fences older generations and requires real owner approval before release; a local token does not authenticate the owner by itself.

`complete_current` persists the result before notifying current controller. An uncertain result is translated to a typed UNKNOWN completion rather than a claimed success. Duplicate callbacks may deliver the accepted signature to the controller's own dedupe; conflicting/late-unknown results require reconciliation. The durable generation fence and controller's own generation fence prevent an old result becoming current turn context, even if another controller instance has advanced the journal. If durable persistence fails, the system must not speak confirmed success merely on a transient callback.

## Restart and reconciliation

On new process start, opening the journal does not assume every previous worker is dead. New claim attempts for existing CLAIMED or UNKNOWN rows are already blocked. Once exclusive broker ownership is established and old executors are known halted, explicitly call `recover_abandoned_claims()`: all abandoned CLAIMED rows become EFFECT_UNKNOWN and receive an audit record. No timeout lease, automatic requeue, or guessed retry. Pending old-generation rows have no external dispatch authority; the fresh controller allocates new generations and never reconstructs old work automatically from stored hashes.

An authorized reconciler checks durable provider idempotency receipts, transaction history or direct read-back of the actual external object. Submit a typed known `ToolResult` and bounded trusted `evidence_ref` to `reconcile`. The journal stores evidence reference hash and records known outcome. It cannot verify the truth of external evidence or authenticate the reconciler: those must be enforced by the broker. Even if known not applied, the old key is not retried. A user deciding to attempt an action again must create a new authorized intent/generation; consider whether it is safe after observing a previous uncertain/failed effect. An unknown effect is not resolved by generating a plausible model answer.

## Measured tests and limits

`python -m unittest discover -s tests -p test_relay_tool_journal.py -v` uses real SQLite files in temporary directories and synthetic toy intent payloads. Eleven tests passed: multi-threaded claims, independent subprocess claim race (one winner), actual child process abrupt exit immediately after durable claim and reopen, monotonic generations across fresh controllers, duplicate/conflict/audit immutability, privacy of raw args/results/claim token, unknown/no-retry/reconciliation, bridge approval/unknown semantics, cross-process stale pending generation fence, and late old-generation result withheld from stale local controller, and allocator advancement during a durable claim denied by the bridge. Existing controller regression 19/19 passed. No external action or user record was accessed.

This prototype gives one durable **local claim** per idempotency key. It cannot make external side effects exactly-once: crash after provider effect but before acknowledgement creates uncertainty. Stronger provider-side idempotency, durable transaction receipts, authenticated broker ownership/leadership, failover policy and reconciliation are still required. SQLite files and WAL must remain intact across restart, be protected against tampering/loss, and be migrated/backed up safely. Explicit recovery assumes previous executor ownership was revoked; SQLite alone cannot prove a remote operation did not occur. These are acceptance requirements, not tested production guarantees.
