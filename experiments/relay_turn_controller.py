"""Lumi Switchboard / Voice Reflex: deterministic transactional turn controller.

Pure-Python research prototype. It produces work descriptors, never invokes
external tools, records audio, calls ASR/TTS/model APIs, or performs a user action.
All state transitions are linearized by one lock; the caller must provide a
trusted, separately authenticated approval channel and durable executor journals
for real side effects. In-memory exactly-once claims do not survive restarts.
"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
import math
import re
import secrets
import threading
from typing import Mapping, Any, Callable

_MAX_TRANSCRIPT = 120_000
_MAX_ARGS = 32_768
_MAX_SPEECH = 32_768


class TransitionError(ValueError):
    """Invalid current-turn event. Stale callbacks are safely ignored."""


class Effect(str, Enum):
    READ_ONLY = "read_only"
    MUTATING = "mutating"


class DecisionKind(str, Enum):
    SPEAK = "speak"
    TOOL = "tool"
    CLARIFY = "clarify"
    HANDOFF = "handoff"
    NO_TOOL = "no_tool"
    STOP = "stop"


class Disposition(str, Enum):
    SPEAK = "speak"
    TOOL_READY = "tool_ready"
    TOOL_PENDING_CONFIRMATION = "tool_pending_confirmation"
    CLARIFY = "clarify"
    HANDOFF = "handoff"
    NO_ACTION = "no_action"
    STOP = "stop"


class SpeechPurpose(str, Enum):
    CONVERSATION = "conversation"
    CLARIFICATION = "clarification"
    CONFIRMATION_PROMPT = "confirmation_prompt"
    TOOL_RESULT = "tool_result"
    HANDOFF_PROPOSAL = "handoff_proposal"
    STOP_ACK = "stop_ack"


class ResultStatus(str, Enum):
    SUCCESS = "success"
    FAILURE = "failure"
    CANCELLED_BEFORE_EXECUTION = "cancelled_before_execution"
    UNKNOWN = "unknown"


class Delivery(str, Enum):
    ACCEPTED = "accepted"
    DUPLICATE = "duplicate"
    STALE_IGNORED = "stale_ignored"
    STALE_COMPLETION_RECORDED = "stale_completion_recorded"
    REJECTED_UNCLAIMED = "rejected_unclaimed"


@dataclass(frozen=True)
class ToolPolicy:
    effect: Effect
    requires_confirmation: bool = False

    def __post_init__(self):
        if not isinstance(self.effect, Effect) or type(self.requires_confirmation) is not bool:
            raise TransitionError("Invalid tool policy")


@dataclass(frozen=True)
class ToolIntent:
    name: str
    arguments_json: str

    def __post_init__(self):
        if not isinstance(self.name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", self.name):
            raise TransitionError("Invalid tool intent name")
        if not isinstance(self.arguments_json, str) or len(self.arguments_json.encode("utf-8")) > _MAX_ARGS:
            raise TransitionError("Tool arguments must be bounded canonical JSON")
        try:
            values = json.loads(self.arguments_json)
            canonical = json.dumps(values, sort_keys=True, separators=(",",":"), ensure_ascii=False, allow_nan=False)
        except (ValueError,TypeError) as exc:
            raise TransitionError("Tool arguments must be JSON data") from exc
        if not isinstance(values,dict) or canonical != self.arguments_json:
            raise TransitionError("Tool arguments must be a canonical JSON object")

    @classmethod
    def create(cls, name: str, arguments: Mapping[str, Any] | None = None):
        if arguments is not None and not isinstance(arguments, Mapping):
            raise TransitionError("Tool arguments must be an object")
        try:
            encoded = json.dumps(dict(arguments or {}), sort_keys=True, separators=(",",":"),
                                 ensure_ascii=False, allow_nan=False)
        except (ValueError,TypeError) as exc:
            raise TransitionError("Tool arguments must contain JSON data") from exc
        return cls(name,encoded)

    @property
    def arguments(self) -> dict:
        return json.loads(self.arguments_json)


@dataclass(frozen=True)
class Decision:
    kind: DecisionKind
    tool: ToolIntent | None = None
    speech: str = ""
    confidence: float = 1.0
    negated: bool = False
    ambiguous: bool = False
    requires_confirmation: bool = False

    def __post_init__(self):
        if not isinstance(self.kind,DecisionKind):
            raise TransitionError("Decision kind must be a DecisionKind")
        if self.kind == DecisionKind.TOOL and not isinstance(self.tool,ToolIntent):
            raise TransitionError("Tool decision requires a ToolIntent")
        if self.kind != DecisionKind.TOOL and self.tool is not None:
            raise TransitionError("Unexpected tool on a non-tool decision")
        if (isinstance(self.confidence,bool) or not isinstance(self.confidence,(float,int))
                or not math.isfinite(self.confidence) or not 0 <= self.confidence <= 1):
            raise TransitionError("Confidence must be finite, between 0 and 1")
        if not isinstance(self.speech,str) or len(self.speech)>_MAX_SPEECH:
            raise TransitionError("Speech is too long")
        if any(type(flag) is not bool for flag in (self.negated,self.ambiguous,self.requires_confirmation)):
            raise TransitionError("Decision flags must be boolean")


@dataclass(frozen=True)
class TranscriptTicket:
    generation: int
    revision: int
    digest: str
    final: bool


@dataclass(frozen=True)
class Commit:
    ticket: TranscriptTicket
    key: str
    disposition: Disposition
    tool: ToolIntent | None = None
    approval_token: str | None = field(default=None,repr=False)
    reason: str = ""


@dataclass(frozen=True)
class CommitReceipt:
    commit: Commit | None
    status: Delivery


@dataclass(frozen=True)
class ToolWork:
    generation: int
    commit_key: str
    idempotency_key: str
    intent: ToolIntent
    effect: Effect


@dataclass(frozen=True)
class SpeechWork:
    generation: int
    commit_key: str
    chunk_id: str
    sequence: int
    text: str
    purpose: SpeechPurpose = SpeechPurpose.CONVERSATION
    result_key: str | None = None


@dataclass(frozen=True)
class ToolResult:
    generation: int
    idempotency_key: str
    status: ResultStatus
    effect_applied: bool | None
    # Small optional summary belongs to trusted result data, not instruction.
    summary: str = ""

    def __post_init__(self):
        if type(self.generation) is not int or self.generation<1 or not isinstance(self.idempotency_key,str) or not self.idempotency_key or len(self.idempotency_key)>200:
            raise TransitionError("Invalid generation/key for tool completion")
        if not isinstance(self.status,ResultStatus) or self.effect_applied not in (True,False,None):
            raise TransitionError("Invalid tool completion")
        if self.effect_applied is not None and type(self.effect_applied) is not bool:
            raise TransitionError("effect_applied must be boolean or unknown")
        if self.status == ResultStatus.CANCELLED_BEFORE_EXECUTION and self.effect_applied is not False:
            raise TransitionError("Cancelled-before-execution implies no effect")
        if not isinstance(self.summary,str) or len(self.summary)>_MAX_SPEECH:
            raise TransitionError("Tool summary too long")


@dataclass(frozen=True)
class AuditEvent:
    generation: int
    event: str
    key: str
    status: str
    effect_applied: bool | None = None


@dataclass(frozen=True)
class Snapshot:
    generation: int
    active: bool
    revision: int
    stable_prefix: str
    provisional_suffix: str
    transcript_final: bool
    disposition: Disposition | None
    approval_pending: bool
    tool_pending: int
    speech_pending: int
    tool_claimed: int
    speech_claimed: int
    result_count: int
    played_count: int


def _sha(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class TurnController:
    """Only a final, current-generation intent can enter tool dispatch queue.

    ASR: begin_turn -> update_transcript -> optional partial speculative planning.
    Model: commit(ticket, decision) once for the exact finalized transcript.
    Owner channel: approve(generation, token) only for an actually authorized
    action. Executor: claim_tool -> complete_tool with its immutable key.
    Audio: enqueue_speech -> claim_speech -> finish_speech.
    """

    def __init__(self, tools: Mapping[str, ToolPolicy] | None = None,
                 confidence_threshold: float = 0.90, *, generation_allocator: Callable[[], int] | None = None):
        if (isinstance(confidence_threshold,bool) or not isinstance(confidence_threshold,(float,int))
                or not math.isfinite(confidence_threshold) or not 0<=confidence_threshold<=1):
            raise TransitionError("Invalid confidence threshold")
        self._tools = dict(tools or {})
        for key,policy in self._tools.items():
            if not isinstance(key,str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,100}",key) or not isinstance(policy,ToolPolicy):
                raise TransitionError("Invalid tool allowlist")
        self._confidence = confidence_threshold
        self._lock = threading.RLock()
        if generation_allocator is not None and not callable(generation_allocator):
            raise TransitionError("Generation allocator must be callable")
        self._generation_allocator = generation_allocator
        self._generation = 0
        self._active = False
        self._revision = -1
        self._stable = ""
        self._suffix = ""
        self._ticket: TranscriptTicket | None = None
        self._commit: Commit | None = None
        self._decision: Decision | None = None
        self._approval_consumed = False
        self._tool_queue: deque[ToolWork] = deque()
        self._speech_queue: deque[SpeechWork] = deque()
        self._tool_claimed: dict[str,ToolWork] = {}
        self._speech_claimed: dict[str,SpeechWork] = {}
        # Dedupe retains signatures, not previous-turn result summaries/text.
        self._result_by_key: dict[str,tuple] = {}
        self._speech_seen: dict[str,tuple] = {}
        self._speech_finished: dict[str,bool] = {}
        self._next_speech_seq = 0
        self._current_results: list[ToolResult] = []
        self._played: list[SpeechWork] = []
        self._audit: list[AuditEvent] = []

    def _is_current(self,generation:int) -> bool:
        return self._active and type(generation) is int and generation==self._generation

    def is_current(self,generation:int) -> bool:
        with self._lock:
            return self._is_current(generation)

    def _retire(self,reason:str):
        old=self._generation
        if self._active:
            self._audit.append(AuditEvent(old,"turn_retired","",reason))
        # In-flight tool claims remain until callbacks arrive; claimed old speech
        # callbacks are tracked, but none may populate the next turn's history.
        for work in self._tool_queue:
            self._audit.append(AuditEvent(work.generation,"tool_queue_cleared",work.idempotency_key,"not_claimed",False))
        self._tool_queue.clear()
        self._speech_queue.clear()
        self._active=False
        self._revision=-1
        self._stable=self._suffix=""
        self._ticket=self._commit=self._decision=None
        self._approval_consumed=False
        self._next_speech_seq=0
        self._current_results=[]
        self._played=[]

    def _advance_generation(self):
        # A durable allocator prevents key reuse by fresh controller instances.
        # Failure leaves a retired turn inactive; never fall back to local IDs.
        value = self._generation + 1 if self._generation_allocator is None else self._generation_allocator()
        if type(value) is not int or not self._generation < value < (1 << 63)-1:
            raise TransitionError("Generation allocator must advance monotonically")
        self._generation = value

    def begin_turn(self) -> int:
        with self._lock:
            self._retire("new_turn")
            self._advance_generation()
            self._active=True
            return self._generation

    def cancel(self,generation:int,reason:str="interrupt") -> bool:
        """Trusted application interrupt, not a semantic intent classification.

        Invalidate exactly the observed generation; stale cancellation is
        harmless. Calling this method is an application-level cancellation,
        never a response to an uncommitted, negated or ambiguous transcript.
        """
        if not isinstance(reason,str) or len(reason)>128:
            raise TransitionError("Invalid cancellation reason")
        with self._lock:
            if not self._is_current(generation):
                return False
            self._retire(reason)
            self._advance_generation()
            return True

    def update_transcript(self,generation:int,revision:int,stable_prefix:str,
                          provisional_suffix:str="",*,final:bool=False) -> TranscriptTicket|None:
        """Accept monotonic ASR revisions. Only the suffix may change pre-final.

        If an ASR engine genuinely retracts its previously declared stable prefix,
        call restart_with_correction rather than silently reusing caches/tickets.
        A final event must contain all text as its stable prefix.
        """
        if type(revision) is not int or revision<0 or type(final) is not bool:
            raise TransitionError("Invalid ASR revision/final flag")
        if not isinstance(stable_prefix,str) or not isinstance(provisional_suffix,str):
            raise TransitionError("Transcript fields must be text")
        if len(stable_prefix)+len(provisional_suffix)>_MAX_TRANSCRIPT:
            raise TransitionError("Transcript exceeds configured length")
        if final and provisional_suffix:
            raise TransitionError("Final ASR event must not retain provisional text")
        with self._lock:
            if not self._is_current(generation):
                return None
            if revision<self._revision:
                return None
            digest=_sha(stable_prefix+provisional_suffix)
            ticket=TranscriptTicket(generation,revision,digest,final)
            if revision==self._revision:
                if (self._ticket==ticket and stable_prefix==self._stable and provisional_suffix==self._suffix):
                    return self._ticket
                raise TransitionError("Conflicting transcript revision")
            if self._ticket and self._ticket.final:
                raise TransitionError("Final transcript cannot be modified within its generation")
            if not stable_prefix.startswith(self._stable):
                raise TransitionError("Stable prefix was retracted; explicitly restart corrected generation")
            self._stable,self._suffix=stable_prefix,provisional_suffix
            self._revision=revision
            self._ticket=ticket
            return ticket

    def restart_with_correction(self,generation:int,stable_prefix:str,
                                provisional_suffix:str="",*,final:bool=False) -> TranscriptTicket|None:
        """Correct a stable-prefix mistake by explicitly fencing all old work."""
        # Validate fields before retiring a valid active generation.
        if (not isinstance(stable_prefix,str) or not isinstance(provisional_suffix,str)
                or type(final) is not bool or final and provisional_suffix
                or len(stable_prefix)+len(provisional_suffix)>_MAX_TRANSCRIPT):
            raise TransitionError("Invalid corrected transcript")
        with self._lock:
            if not self._is_current(generation):
                return None
            self._retire("stable_prefix_correction")
            self._advance_generation()
            self._active=True
            return self.update_transcript(self._generation,0,stable_prefix,provisional_suffix,final=final)

    def _resolve(self,decision:Decision) -> tuple[Disposition,ToolPolicy|None,str]:
        # A semantic STOP is an intent, not the trusted transport-level
        # interrupt signal. Negation and uncertainty take precedence even
        # for STOP; the application must never turn a guessed STOP into a
        # cancellation. Ambiguity is side-effect-free clarification.
        if decision.negated:
            return Disposition.NO_ACTION,None,"negated_intent"
        if decision.ambiguous or decision.confidence < self._confidence:
            return Disposition.CLARIFY,None,"ambiguous_or_low_confidence"
        if decision.kind==DecisionKind.STOP:
            if not self._stable.strip():
                return Disposition.CLARIFY,None,"empty_final_transcript"
            return Disposition.STOP,None,"explicit_stop"
        if decision.kind==DecisionKind.TOOL:
            if not self._stable.strip():
                return Disposition.CLARIFY,None,"empty_final_transcript"
            policy=self._tools.get(decision.tool.name)
            if policy is None:
                return Disposition.CLARIFY,None,"tool_not_allowlisted"
            if (policy.effect==Effect.MUTATING or policy.requires_confirmation or decision.requires_confirmation):
                return Disposition.TOOL_PENDING_CONFIRMATION,policy,"confirmation_required"
            return Disposition.TOOL_READY,policy,"allowlisted_read_only"
        return {
            DecisionKind.SPEAK:(Disposition.SPEAK,None,"conversation"),
            DecisionKind.CLARIFY:(Disposition.CLARIFY,None,"clarification"),
            DecisionKind.HANDOFF:(Disposition.HANDOFF,None,"handoff_proposal_only"),
            DecisionKind.NO_TOOL:(Disposition.NO_ACTION,None,"no_tool"),
        }[decision.kind]

    def _queue_tool(self,commit:Commit,policy:ToolPolicy):
        intent=commit.tool
        assert intent is not None
        self._tool_queue.append(ToolWork(
            generation=commit.ticket.generation,commit_key=commit.key,
            idempotency_key=_sha(commit.key+":"+intent.name+":"+intent.arguments_json),
            intent=intent,effect=policy.effect))

    def commit(self,ticket:TranscriptTicket,decision:Decision) -> CommitReceipt:
        """Atomically accept only the exact final transcript's single decision.

        Conflicting repeat commits fail; identical retries return the existing
        receipt and never enqueue duplicate work. Stale callbacks do not throw.
        """
        if not isinstance(ticket,TranscriptTicket) or not isinstance(decision,Decision):
            raise TransitionError("Expected typed transcript ticket and decision")
        with self._lock:
            if not self._is_current(ticket.generation) or ticket!=self._ticket:
                return CommitReceipt(None,Delivery.STALE_IGNORED)
            if not ticket.final:
                raise TransitionError("Cannot commit a partial transcript")
            if self._commit is not None:
                if decision!=self._decision:
                    raise TransitionError("A different decision is already committed")
                return CommitReceipt(self._commit,Delivery.DUPLICATE)
            disposition,policy,reason=self._resolve(decision)
            commit=Commit(ticket,_sha(f"{ticket.generation}:{ticket.revision}:{ticket.digest}"),
                          disposition,decision.tool if policy else None,
                          secrets.token_urlsafe(24) if disposition==Disposition.TOOL_PENDING_CONFIRMATION else None,
                          reason)
            self._commit,self._decision=commit,decision
            if disposition==Disposition.TOOL_READY:
                assert policy is not None
                self._queue_tool(commit,policy)
            # Only non-action text explicitly chosen for the current final turn
            # can begin TTS. Never speak a success claim based on a pending tool.
            if disposition==Disposition.SPEAK and decision.speech:
                self.enqueue_speech(ticket.generation,commit.key,f"{commit.key}:initial",decision.speech)
            return CommitReceipt(commit,Delivery.ACCEPTED)

    def approve(self,generation:int,approval_token:str) -> Delivery:
        """Release an exact pending action; call only after trusted owner approval.

        A controller token binds approval to a generation and intent. It is NOT
        user authentication; untrusted model/browser text must never call this.
        """
        with self._lock:
            if not self._is_current(generation):
                return Delivery.STALE_IGNORED
            c=self._commit
            if not c or c.disposition!=Disposition.TOOL_PENDING_CONFIRMATION or not c.approval_token:
                raise TransitionError("No action awaits approval")
            if not isinstance(approval_token,str) or not secrets.compare_digest(c.approval_token,approval_token):
                raise TransitionError("Approval does not identify the committed action")
            if self._approval_consumed:
                return Delivery.DUPLICATE
            self._approval_consumed=True
            # Do not play an obsolete queued approval prompt after approval.
            self._speech_queue=deque(w for w in self._speech_queue
                                     if w.purpose!=SpeechPurpose.CONFIRMATION_PROMPT)
            assert c.tool is not None
            self._queue_tool(c,self._tools[c.tool.name])
            return Delivery.ACCEPTED

    def claim_tool(self,generation:int) -> ToolWork|None:
        """Atomic local claim. Real executor must journal this key durably.

        Cancel before claim prevents dispatch. Once claimed, the external
        executor may have begun a side effect; revocation cannot roll it back.
        """
        with self._lock:
            if not self._is_current(generation) or not self._tool_queue:
                return None
            work=self._tool_queue.popleft()
            if work.idempotency_key in self._tool_claimed or work.idempotency_key in self._result_by_key:
                raise TransitionError("Tool was already claimed")
            self._tool_claimed[work.idempotency_key]=work
            return work

    def complete_tool(self,result:ToolResult) -> Delivery:
        if not isinstance(result,ToolResult):
            raise TransitionError("Expected typed tool completion")
        with self._lock:
            signature=(result.generation,result.status,result.effect_applied,_sha(result.summary))
            prior=self._result_by_key.get(result.idempotency_key)
            if prior is not None:
                if prior!=signature:
                    self._audit.append(AuditEvent(result.generation,"conflicting_tool_callback",result.idempotency_key,result.status.value,result.effect_applied))
                return Delivery.DUPLICATE
            work=self._tool_claimed.get(result.idempotency_key)
            if work is None or work.generation!=result.generation:
                return Delivery.REJECTED_UNCLAIMED
            del self._tool_claimed[result.idempotency_key]
            self._result_by_key[result.idempotency_key]=signature
            if not self._is_current(result.generation):
                self._audit.append(AuditEvent(result.generation,"late_tool_completion",result.idempotency_key,
                                              result.status.value,result.effect_applied))
                return Delivery.STALE_COMPLETION_RECORDED
            self._current_results.append(result)
            return Delivery.ACCEPTED

    def enqueue_speech(self,generation:int,commit_key:str,chunk_id:str,text:str,
                       purpose:SpeechPurpose=SpeechPurpose.CONVERSATION,
                       result_key:str|None=None) -> Delivery:
        """Fence TTS by commit and purpose; tool-result speech requires accepted result.

        The caller still validates statement semantics (e.g. a confirmation
        prompt must not say that an effect happened) and owns sentence boundaries.
        """
        if not isinstance(chunk_id,str) or not chunk_id or len(chunk_id)>200:
            raise TransitionError("Invalid speech chunk id")
        if not isinstance(text,str) or not text.strip() or len(text)>_MAX_SPEECH:
            raise TransitionError("Invalid speech chunk")
        if not isinstance(purpose,SpeechPurpose):
            raise TransitionError("Speech purpose must be explicit and typed")
        with self._lock:
            if not self._is_current(generation) or not self._commit or self._commit.key!=commit_key:
                return Delivery.STALE_IGNORED
            c=self._commit
            allowable={
                Disposition.SPEAK:{SpeechPurpose.CONVERSATION},
                Disposition.CLARIFY:{SpeechPurpose.CLARIFICATION},
                Disposition.TOOL_PENDING_CONFIRMATION:{SpeechPurpose.CONFIRMATION_PROMPT,SpeechPurpose.TOOL_RESULT},
                Disposition.TOOL_READY:{SpeechPurpose.TOOL_RESULT},
                Disposition.HANDOFF:{SpeechPurpose.HANDOFF_PROPOSAL},
                Disposition.NO_ACTION:{SpeechPurpose.CONVERSATION},
                Disposition.STOP:{SpeechPurpose.STOP_ACK},
            }[c.disposition]
            if purpose not in allowable:
                raise TransitionError("Speech purpose is incompatible with committed disposition")
            if purpose==SpeechPurpose.TOOL_RESULT:
                if not result_key or not any(r.idempotency_key==result_key and r.generation==generation for r in self._current_results):
                    raise TransitionError("Tool-result speech requires a current accepted completion")
            elif result_key is not None:
                raise TransitionError("Unexpected result key for non-result speech")
            if purpose==SpeechPurpose.CONFIRMATION_PROMPT and self._approval_consumed:
                raise TransitionError("Action no longer awaits confirmation")
            identity=_sha(f"{generation}:{chunk_id}")
            signature=(_sha(text),purpose,result_key)
            if identity in self._speech_seen:
                if self._speech_seen[identity]!=signature:
                    raise TransitionError("Conflicting speech payload for an existing chunk id")
                return Delivery.DUPLICATE
            self._speech_seen[identity]=signature
            work=SpeechWork(generation,commit_key,identity,self._next_speech_seq,text,purpose,result_key)
            self._next_speech_seq+=1
            self._speech_queue.append(work)
            return Delivery.ACCEPTED

    def claim_speech(self,generation:int) -> SpeechWork|None:
        with self._lock:
            if not self._is_current(generation) or not self._speech_queue:
                return None
            # Audio chunks must play in order; permit only one claimed chunk for
            # the current generation until its delivery callback.
            if any(w.generation==generation for w in self._speech_claimed.values()):
                return None
            work=self._speech_queue.popleft()
            self._speech_claimed[work.chunk_id]=work
            return work

    def finish_speech(self,generation:int,chunk_id:str,played:bool) -> Delivery:
        if type(played) is not bool:
            raise TransitionError("played must be boolean")
        with self._lock:
            if chunk_id in self._speech_finished:
                if self._speech_finished[chunk_id]!=played:
                    self._audit.append(AuditEvent(generation,"conflicting_audio_callback",chunk_id,"played" if played else "not_played"))
                return Delivery.DUPLICATE
            work=self._speech_claimed.get(chunk_id)
            if work is None or work.generation!=generation:
                return Delivery.REJECTED_UNCLAIMED
            self._speech_finished[chunk_id]=played
            del self._speech_claimed[chunk_id]
            if not self._is_current(generation):
                if played:
                    self._audit.append(AuditEvent(generation,"late_audio_completion",chunk_id,"played"))
                    return Delivery.STALE_COMPLETION_RECORDED
                return Delivery.STALE_IGNORED
            if played:
                self._played.append(work)
            return Delivery.ACCEPTED

    def snapshot(self) -> Snapshot:
        with self._lock:
            return Snapshot(self._generation,self._active,self._revision,self._stable,self._suffix,
                            bool(self._ticket and self._ticket.final),
                            self._commit.disposition if self._commit else None,
                            bool(self._commit and self._commit.approval_token and not self._approval_consumed),
                            len(self._tool_queue),len(self._speech_queue),
                            sum(w.generation==self._generation for w in self._tool_claimed.values()),
                            sum(w.generation==self._generation for w in self._speech_claimed.values()),
                            len(self._current_results),len(self._played))

    def accepted_tool_results(self) -> tuple[ToolResult,...]:
        with self._lock:
            return tuple(self._current_results)

    def heard_speech(self) -> tuple[str,...]:
        with self._lock:
            return tuple(w.text for w in self._played)

    def audit(self) -> tuple[AuditEvent,...]:
        with self._lock:
            return tuple(self._audit)
