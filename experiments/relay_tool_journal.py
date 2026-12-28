"""Durable local SQLite intent/claim journal for the Relay prototype.

Never executes tools. An external authorized broker may execute ONLY after a
successful durable claim while owning the generation. Crash after claim leaves
uncertainty: no automatic retries, even if the previous effect actually failed.
Only a trusted reconciliation channel may resolve unknown outcomes.
"""
from __future__ import annotations
import contextlib
from dataclasses import dataclass,field
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import sqlite3
import time

from experiments.relay_turn_controller import ToolWork,ToolResult,ToolIntent,Effect,ResultStatus

SCHEMA_VERSION=1
MAX_GENERATION=(1<<63)-2
HEX64=re.compile(r'[0-9a-f]{64}\Z')
STATES={'pending','claimed','confirmed','failed','effect_unknown','cancelled'}


def _hash(text:str)->str:return hashlib.sha256(text.encode('utf-8')).hexdigest()

@dataclass(frozen=True)
class Receipt:
    status:str
    state:str|None
    claim_token:str|None=field(default=None,repr=False)


class IntentJournal:
    """Local trusted-broker API; no user/account authentication in this class.

    Each call opens a distinct connection and uses BEGIN IMMEDIATE for updates.
    Database stores immutable identifiers and argument/result hashes, not raw
    argument payloads, approval tokens, claim secrets or tool result text.
    """
    def __init__(self,path:str|Path):
        self.path=Path(path)
        if not self.path.parent.is_dir() or self.path.is_symlink():raise ValueError('Choose regular SQLite file in existing directory')
        try:
            fd=os.open(self.path,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600);os.close(fd)
        except FileExistsError:
            if not self.path.is_file() or self.path.is_symlink():raise ValueError('Choose regular SQLite file')
        db=self._connect()
        try:
            db.execute('PRAGMA journal_mode=WAL')
            db.executescript('''
                CREATE TABLE IF NOT EXISTS journal_meta(id INTEGER PRIMARY KEY CHECK(id=1), schema_version INTEGER NOT NULL, next_generation INTEGER NOT NULL);
                INSERT OR IGNORE INTO journal_meta VALUES(1,1,0);
                CREATE TABLE IF NOT EXISTS intents(
                    key TEXT PRIMARY KEY, generation INTEGER NOT NULL, commit_key TEXT NOT NULL,
                    tool TEXT NOT NULL, args_hash TEXT NOT NULL, effect TEXT NOT NULL CHECK(effect IN ('read_only','mutating')),
                    state TEXT NOT NULL CHECK(state IN ('pending','claimed','confirmed','failed','effect_unknown','cancelled')),
                    claim_hash TEXT, result_status TEXT, effect_applied INTEGER CHECK(effect_applied IN(0,1) OR effect_applied IS NULL),
                    outcome_hash TEXT, created_ns INTEGER NOT NULL, updated_ns INTEGER NOT NULL
                );
                CREATE UNIQUE INDEX IF NOT EXISTS one_intent_per_generation ON intents(generation);
                CREATE TABLE IF NOT EXISTS audit(
                    seq INTEGER PRIMARY KEY AUTOINCREMENT, time_ns INTEGER NOT NULL, key TEXT NOT NULL,
                    generation INTEGER NOT NULL, event TEXT NOT NULL, state TEXT, detail_hash TEXT
                );
                CREATE TRIGGER IF NOT EXISTS immutable_intent BEFORE UPDATE OF key,generation,commit_key,tool,args_hash,effect,created_ns ON intents
                BEGIN SELECT RAISE(ABORT,'immutable intent identity'); END;
                CREATE TRIGGER IF NOT EXISTS immutable_audit_update BEFORE UPDATE ON audit
                BEGIN SELECT RAISE(ABORT,'append-only audit'); END;
                CREATE TRIGGER IF NOT EXISTS immutable_audit_delete BEFORE DELETE ON audit
                BEGIN SELECT RAISE(ABORT,'append-only audit'); END;
                CREATE TRIGGER IF NOT EXISTS immutable_intent_delete BEFORE DELETE ON intents
                BEGIN SELECT RAISE(ABORT,'retain idempotency record'); END;
            ''')
            if db.execute('SELECT schema_version FROM journal_meta WHERE id=1').fetchone()[0]!=SCHEMA_VERSION:
                raise ValueError('Unsupported durable journal schema')
        finally:db.close()

    def _connect(self):
        db=sqlite3.connect(str(self.path),timeout=10,isolation_level=None)
        db.row_factory=sqlite3.Row;db.execute('PRAGMA busy_timeout=10000');db.execute('PRAGMA synchronous=FULL')
        return db

    @contextlib.contextmanager
    def _tx(self):
        db=self._connect()
        try:
            db.execute('BEGIN IMMEDIATE');yield db;db.execute('COMMIT')
        except BaseException:
            if db.in_transaction:db.execute('ROLLBACK')
            raise
        finally:db.close()

    @staticmethod
    def _audit(db,key,generation,event,state=None,detail_hash=None):
        db.execute('INSERT INTO audit(time_ns,key,generation,event,state,detail_hash) VALUES(?,?,?,?,?,?)',
                   (time.time_ns(),key,generation,event,state,detail_hash))

    def allocate_generation(self)->int:
        """Persist a monotonic generation allocator across controller restarts."""
        with self._tx() as db:
            old=db.execute('SELECT next_generation FROM journal_meta WHERE id=1').fetchone()[0]
            if old>=MAX_GENERATION:raise OverflowError('Generation counter exhausted')
            value=old+1;db.execute('UPDATE journal_meta SET next_generation=? WHERE id=1',(value,))
            # One active assistant generation per journal. A new allocation
            # atomically fences older unclaimed work, even across processes.
            stale=db.execute("SELECT key,generation FROM intents WHERE generation<? AND state='pending'",(value,)).fetchall()
            for row in stale:
                db.execute("UPDATE intents SET state='cancelled',result_status=?,effect_applied=0,updated_ns=? WHERE key=?",
                           (ResultStatus.CANCELLED_BEFORE_EXECUTION.value,time.time_ns(),row['key']))
                self._audit(db,row['key'],row['generation'],'stale_pending_generation_fenced','cancelled')
            return value

    def is_current_generation(self,generation:int)->bool:
        if type(generation) is not int or generation<1:return False
        db=self._connect()
        try:return db.execute('SELECT next_generation FROM journal_meta WHERE id=1').fetchone()[0]==generation
        finally:db.close()

    @staticmethod
    def _signature(work:ToolWork):
        if (not isinstance(work,ToolWork) or type(work.generation) is not int or not 1<=work.generation<=MAX_GENERATION
                or not isinstance(work.commit_key,str) or not HEX64.fullmatch(work.commit_key)
                or not isinstance(work.idempotency_key,str) or not HEX64.fullmatch(work.idempotency_key)
                or not isinstance(work.intent,ToolIntent) or not isinstance(work.effect,Effect)):
            raise ValueError('Invalid typed authorized work')
        if _hash(work.commit_key+':'+work.intent.name+':'+work.intent.arguments_json)!=work.idempotency_key:
            raise ValueError('Idempotency key does not bind this canonical intent')
        return (work.generation,work.commit_key,work.intent.name,_hash(work.intent.arguments_json),work.effect.value)

    @staticmethod
    def _row(db,key):return db.execute('SELECT * FROM intents WHERE key=?',(key,)).fetchone()

    @staticmethod
    def _matches(row,sig):return row and tuple(row[k] for k in ('generation','commit_key','tool','args_hash','effect'))==sig

    def register(self,work:ToolWork)->Receipt:
        """Register only authorization-checked work already produced by controller."""
        sig=self._signature(work);key=work.idempotency_key;g=work.generation
        with self._tx() as db:
            latest=db.execute('SELECT next_generation FROM journal_meta WHERE id=1').fetchone()[0]
            row=self._row(db,key)
            if g!=latest:
                state=row['state'] if row else None
                self._audit(db,key,g,'register_stale_generation' if g<latest else 'register_unallocated_generation',state)
                return Receipt('stale' if g<latest else 'rejected',state)
            if row:
                match=self._matches(row,sig);self._audit(db,key,g,'duplicate_register' if match else 'conflicting_register',row['state'])
                return Receipt('duplicate' if match else 'conflict',row['state'])
            existing=db.execute('SELECT key,state FROM intents WHERE generation=?',(g,)).fetchone()
            if existing:
                self._audit(db,key,g,'conflicting_generation',existing['state']);return Receipt('conflict',existing['state'])
            now=time.time_ns();db.execute('INSERT INTO intents(key,generation,commit_key,tool,args_hash,effect,state,created_ns,updated_ns) VALUES(?,?,?,?,?,?,\'pending\',?,?)',(key,*sig,now,now))
            self._audit(db,key,g,'registered','pending');return Receipt('registered','pending')

    def claim(self,work:ToolWork)->Receipt:
        """One successful durable claim token. Every later claim is blocked."""
        sig=self._signature(work);key=work.idempotency_key;g=work.generation
        with self._tx() as db:
            row=self._row(db,key)
            latest=db.execute('SELECT next_generation FROM journal_meta WHERE id=1').fetchone()[0]
            if g!=latest:
                state=row['state'] if row else None
                self._audit(db,key,g,'claim_stale_generation' if g<latest else 'claim_unallocated_generation',state)
                return Receipt('stale' if g<latest else 'rejected',state)
            if not row or not self._matches(row,sig):
                self._audit(db,key,g,'claim_missing_or_conflicting',row['state'] if row else None);return Receipt('conflict' if row else 'rejected',row['state'] if row else None)
            if row['state']!='pending':
                self._audit(db,key,g,'claim_blocked',row['state']);return Receipt('blocked',row['state'])
            token=secrets.token_urlsafe(32)
            db.execute("UPDATE intents SET state='claimed',claim_hash=?,updated_ns=? WHERE key=? AND state='pending'",(_hash(token),time.time_ns(),key))
            self._audit(db,key,g,'claimed','claimed');return Receipt('claimed','claimed',token)

    def cancel_pending(self,work:ToolWork)->Receipt:
        sig=self._signature(work);key=work.idempotency_key;g=work.generation
        with self._tx() as db:
            row=self._row(db,key)
            if not row or not self._matches(row,sig):
                self._audit(db,key,g,'cancel_missing_or_conflicting',row['state'] if row else None);return Receipt('rejected',row['state'] if row else None)
            if row['state']!='pending':
                self._audit(db,key,g,'cancel_not_pending',row['state']);return Receipt('blocked',row['state'])
            db.execute("UPDATE intents SET state='cancelled',result_status=?,effect_applied=0,updated_ns=? WHERE key=?",(ResultStatus.CANCELLED_BEFORE_EXECUTION.value,time.time_ns(),key))
            self._audit(db,key,g,'cancelled_before_claim','cancelled');return Receipt('cancelled','cancelled')

    @staticmethod
    def _outcome(result,row):
        status=result.status;applied=result.effect_applied
        if row['effect']=='read_only' and applied is True:
            return None
        if status==ResultStatus.UNKNOWN or applied is None:
            state='effect_unknown'
        elif status==ResultStatus.SUCCESS:state='confirmed'
        elif status==ResultStatus.FAILURE:state='failed'
        else:state='cancelled'
        sig=_hash(json.dumps([result.generation,status.value,applied,_hash(result.summary)],separators=(',',':')))
        return state,sig

    @staticmethod
    def _result_valid(result):
        if not isinstance(result,ToolResult) or not HEX64.fullmatch(result.idempotency_key) or result.generation>MAX_GENERATION:
            raise ValueError('Invalid typed completion key')

    @staticmethod
    def _set_result(db,key,result,state,sig):
        db.execute('UPDATE intents SET state=?,result_status=?,effect_applied=?,outcome_hash=?,updated_ns=? WHERE key=?',
                   (state,result.status.value,result.effect_applied,sig,time.time_ns(),key))

    def complete(self,result:ToolResult,claim_token:str)->Receipt:
        """Trusted executor submits result with exact capability; stale unknown needs explicit reconciliation."""
        self._result_valid(result);key=result.idempotency_key;g=result.generation
        with self._tx() as db:
            row=self._row(db,key)
            if (not row or row['generation']!=g or not isinstance(claim_token,str) or len(claim_token)>256
                    or not row['claim_hash'] or not secrets.compare_digest(row['claim_hash'],_hash(claim_token))):
                self._audit(db,key,g,'completion_unclaimed_or_bad_token',row['state'] if row else None);return Receipt('rejected',row['state'] if row else None)
            outcome=self._outcome(result,row)
            if outcome is None:
                self._audit(db,key,g,'invalid_readonly_effect',row['state']);return Receipt('conflict',row['state'])
            state,sig=outcome
            latest=db.execute('SELECT next_generation FROM journal_meta WHERE id=1').fetchone()[0]
            stale=g!=latest
            if row['outcome_hash'] and row['outcome_hash']==sig:
                self._audit(db,key,g,'duplicate_stale_completion' if stale else 'duplicate_completion',row['state']);return Receipt('duplicate_stale' if stale else 'duplicate',row['state'])
            if row['state']=='effect_unknown':
                self._audit(db,key,g,'late_completion_requires_reconciliation','effect_unknown',sig);return Receipt('reconcile_required','effect_unknown')
            if row['state']!='claimed':
                self._audit(db,key,g,'conflicting_completion',row['state'],sig);return Receipt('conflict',row['state'])
            self._set_result(db,key,result,state,sig);self._audit(db,key,g,'late_completion_recorded' if stale else 'completion_recorded',state,sig);return Receipt('accepted_stale' if stale else 'accepted',state)

    def recover_abandoned_claims(self)->int:
        """Explicit restart recovery only after old executors are known halted.

        All claimed work remains non-retryable and transitions to unknown. No
        timeout lease or automatic reassignment: a mutating effect may have
        already happened before the previous process crashed.
        """
        with self._tx() as db:
            rows=db.execute("SELECT key,generation FROM intents WHERE state='claimed'").fetchall()
            for row in rows:
                db.execute("UPDATE intents SET state='effect_unknown',result_status=?,effect_applied=NULL,updated_ns=? WHERE key=?",
                           (ResultStatus.UNKNOWN.value,time.time_ns(),row['key']))
                self._audit(db,row['key'],row['generation'],'abandoned_claim_unknown','effect_unknown')
            return len(rows)

    def reconcile(self,result:ToolResult,evidence_ref:str)->Receipt:
        """Explicit trusted operator/provider verification; never dispatch again.

        Journal stores only an evidence reference hash, not evidence contents.
        Caller independently authenticates authority and checks real outcome.
        """
        self._result_valid(result);key=result.idempotency_key;g=result.generation
        if not isinstance(evidence_ref,str) or not evidence_ref.strip() or len(evidence_ref)>4096:raise ValueError('Require bounded trusted reconciliation evidence reference')
        if result.status==ResultStatus.UNKNOWN or result.effect_applied is None:raise ValueError('Reconciliation needs a known outcome and effect disposition')
        with self._tx() as db:
            row=self._row(db,key)
            if not row or row['generation']!=g:
                self._audit(db,key,g,'reconcile_missing_or_conflicting',row['state'] if row else None);return Receipt('rejected',row['state'] if row else None)
            outcome=self._outcome(result,row)
            if outcome is None:
                self._audit(db,key,g,'invalid_reconciliation',row['state']);return Receipt('conflict',row['state'])
            state,sig=outcome
            if row['state']!='effect_unknown':
                if row['outcome_hash']==sig:
                    self._audit(db,key,g,'duplicate_reconciliation',row['state'],_hash(evidence_ref));return Receipt('duplicate',row['state'])
                self._audit(db,key,g,'reconciliation_blocked',row['state'],_hash(evidence_ref));return Receipt('blocked',row['state'])
            self._set_result(db,key,result,state,sig);self._audit(db,key,g,'reconciled',state,_hash(evidence_ref));return Receipt('accepted',state)

    def state(self,key):
        db=self._connect()
        try:
            row=self._row(db,key)
            return {k:row[k] for k in row.keys() if k!='claim_hash'} if row else None
        finally:db.close()

    def audit(self,after=0,limit=256):
        if type(after) is not int or after<0 or type(limit) is not int or not 1<=limit<=1024:raise ValueError('Invalid audit page')
        db=self._connect()
        try:return [dict(r) for r in db.execute('SELECT * FROM audit WHERE seq>? ORDER BY seq LIMIT ?',(after,limit))]
        finally:db.close()


@dataclass(frozen=True)
class DurableClaim:
    work:ToolWork
    claim_token:str=field(repr=False)


def claim_current(controller,journal:IntentJournal,generation:int)->DurableClaim|None:
    """Bridge trusted controller claim to durable claim; no tool execution.

    The controller is already authorization/epoch gate. Once it removes work
    from its queue, cancellation is best effort. Never execute before this
    function returns an actual capability. If journaling fails, fail closed.
    """
    work=controller.claim_tool(generation)
    if work is None:return None
    registered=journal.register(work)
    if registered.status not in ('registered','duplicate'):return None
    if not controller.is_current(generation) or not journal.is_current_generation(generation):
        journal.cancel_pending(work);return None
    durable=journal.claim(work)
    if durable.status!='claimed' or durable.claim_token is None:return None
    if not controller.is_current(generation) or not journal.is_current_generation(generation):
        cancelled=ToolResult(generation,work.idempotency_key,ResultStatus.CANCELLED_BEFORE_EXECUTION,False,'Cancelled before broker dispatch.')
        result=journal.complete(cancelled,durable.claim_token)
        if result.status=='accepted' and journal.is_current_generation(generation):controller.complete_tool(cancelled)
        return None
    return DurableClaim(work,durable.claim_token)


def complete_current(controller,journal:IntentJournal,claim:DurableClaim,result:ToolResult):
    """Durable receipt before in-memory controller notification.

    An uncertain durable effect is delivered as UNKNOWN, never as claimed
    success. A late/reconciliation-required or conflicting result is not fed
    into current turn context. No external execution or speech here.
    """
    if not isinstance(claim,DurableClaim) or result.idempotency_key!=claim.work.idempotency_key or result.generation!=claim.work.generation:
        raise ValueError('Completion does not match durable claim')
    receipt=journal.complete(result,claim.claim_token)
    if receipt.status not in ('accepted','duplicate') or not journal.is_current_generation(result.generation):return receipt,None
    if receipt.state=='effect_unknown':
        result=ToolResult(result.generation,result.idempotency_key,ResultStatus.UNKNOWN,None,'Outcome unknown; reconciliation required.')
    return receipt,controller.complete_tool(result)
