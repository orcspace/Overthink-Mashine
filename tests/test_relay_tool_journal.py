import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from unittest.mock import patch
from experiments.relay_turn_controller import (TurnController, ToolPolicy, ToolIntent, ToolWork, ToolResult,
    Decision,DecisionKind,Effect,ResultStatus,Delivery,TransitionError)
from experiments.relay_tool_journal import IntentJournal,claim_current,complete_current


def controller(journal):
    return TurnController({'demo_mutation':ToolPolicy(Effect.MUTATING),'demo_read':ToolPolicy(Effect.READ_ONLY)},generation_allocator=journal.allocate_generation)


def prepare(c,tool='demo_mutation',text='synthetic demo action'):
    g=c.begin_turn();ticket=c.update_transcript(g,1,text,final=True)
    decision=Decision(DecisionKind.TOOL,ToolIntent.create(tool,{'value':'synthetic private payload'}),confidence=1.)
    commit=c.commit(ticket,decision).commit
    if commit.approval_token:c.approve(g,commit.approval_token)
    return g

class JournalTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.path=Path(self.tmp.name)/'journal.sqlite';self.j=IntentJournal(self.path)
    def work(self):
        c=controller(self.j);g=prepare(c);return c,c.claim_tool(g)
    def test_concurrent_atomic_claim_and_no_raw_payload(self):
        c,w=self.work();self.assertEqual(self.j.register(w).status,'registered')
        with ThreadPoolExecutor(max_workers=12) as pool:
            claims=list(pool.map(lambda _:self.j.claim(w),range(24)))
        winners=[x for x in claims if x.status=='claimed'];self.assertEqual(len(winners),1)
        self.assertTrue(all(x.claim_token is None for x in claims if x.status!='claimed'))
        token=winners[0].claim_token;self.assertNotIn(token,repr(winners[0]));self.assertEqual(self.j.state(w.idempotency_key)['state'],'claimed')
        result=ToolResult(w.generation,w.idempotency_key,ResultStatus.SUCCESS,True,'synthetic secret result')
        self.assertEqual(self.j.complete(result,'bad token').status,'rejected');self.assertEqual(self.j.complete(result,token).status,'accepted')
        self.assertEqual(self.j.complete(result,token).status,'duplicate');self.assertEqual(self.j.claim(w).status,'blocked')
        conflict=replace(result,summary='different');self.assertEqual(self.j.complete(conflict,token).status,'conflict')
        self.assertEqual(self.j.state(w.idempotency_key)['state'],'confirmed')
        for p in self.path.parent.glob('journal.sqlite*'):
            raw=p.read_bytes();self.assertNotIn(b'synthetic private payload',raw);self.assertNotIn(b'synthetic secret result',raw);self.assertNotIn(token.encode(),raw)
    def test_concurrent_generations_and_controller_restart_key(self):
        with ThreadPoolExecutor(max_workers=8) as pool:
            values=list(pool.map(lambda _:self.j.allocate_generation(),range(40)))
        self.assertEqual(sorted(values),list(range(1,41)))
        c1=controller(self.j);g1=prepare(c1);w1=c1.claim_tool(g1)
        c2=controller(IntentJournal(self.path));g2=prepare(c2);w2=c2.claim_tool(g2)
        self.assertGreater(g2,g1);self.assertNotEqual(w1.idempotency_key,w2.idempotency_key)
        self.assertEqual(self.j.register(w1).status,'stale');self.assertEqual(self.j.register(w2).status,'registered')
    def test_identity_conflict_cancel_and_audit_triggers(self):
        c,w=self.work();self.j.register(w)
        self.assertEqual(self.j.register(replace(w,effect=Effect.READ_ONLY)).status,'conflict')
        self.assertEqual(self.j.cancel_pending(w).status,'cancelled');self.assertEqual(self.j.claim(w).state,'cancelled')
        with sqlite3.connect(self.path) as db:
            with self.assertRaises(sqlite3.IntegrityError):db.execute('UPDATE intents SET args_hash=\'changed\'')
            with self.assertRaises(sqlite3.IntegrityError):db.execute('DELETE FROM audit')
            with self.assertRaises(sqlite3.IntegrityError):db.execute('DELETE FROM intents')
        self.assertIn('conflicting_register',[x['event'] for x in self.j.audit()])
    def test_known_failed_effect_and_unknown_reconcile(self):
        c,w=self.work();self.j.register(w);claim=self.j.claim(w)
        unknown=ToolResult(w.generation,w.idempotency_key,ResultStatus.FAILURE,None,'timeout')
        self.assertEqual(self.j.complete(unknown,claim.claim_token).state,'effect_unknown')
        exact=ToolResult(w.generation,w.idempotency_key,ResultStatus.FAILURE,False,'verified no effect')
        self.assertEqual(self.j.complete(exact,claim.claim_token).status,'reconcile_required')
        self.assertEqual(self.j.reconcile(exact,'trusted simulated provider evidence 42').state,'failed')
        self.assertEqual(self.j.claim(w).status,'blocked');self.assertEqual(self.j.reconcile(exact,'same evidence').status,'duplicate')
        c,w=self.work();self.j.register(w);claim=self.j.claim(w)
        failed_effect=ToolResult(w.generation,w.idempotency_key,ResultStatus.FAILURE,True,'effect happened then failed')
        self.assertEqual(self.j.complete(failed_effect,claim.claim_token).state,'failed')
        self.assertEqual(self.j.state(w.idempotency_key)['effect_applied'],1)
        self.assertEqual(self.j.claim(w).status,'blocked')
    def test_actual_process_crash_restart_no_retry(self):
        code='''
import json,os,sys
from experiments.relay_turn_controller import TurnController,ToolPolicy,Effect,ToolIntent,Decision,DecisionKind
from experiments.relay_tool_journal import IntentJournal
j=IntentJournal(sys.argv[1]);c=TurnController({'demo_mutation':ToolPolicy(Effect.MUTATING)},generation_allocator=j.allocate_generation)
g=c.begin_turn();t=c.update_transcript(g,1,'synthetic demo',final=True);commit=c.commit(t,Decision(DecisionKind.TOOL,ToolIntent.create('demo_mutation',{'value':'synthetic private payload'}),confidence=1.)).commit
c.approve(g,commit.approval_token);w=c.claim_tool(g);assert j.register(w).status=='registered';assert j.claim(w).status=='claimed'
print(json.dumps({'generation':g,'key':w.idempotency_key,'commit':w.commit_key}),flush=True)
os._exit(0)
'''
        out=subprocess.check_output([sys.executable,'-c',code,str(self.path)],cwd=Path(__file__).resolve().parents[1],text=True,timeout=20)
        saved=json.loads(out);work=ToolWork(saved['generation'],saved['commit'],saved['key'],ToolIntent.create('demo_mutation',{'value':'synthetic private payload'}),Effect.MUTATING)
        restarted=IntentJournal(self.path)
        self.assertEqual(restarted.state(work.idempotency_key)['state'],'claimed');self.assertEqual(restarted.claim(work).status,'blocked')
        self.assertEqual(restarted.recover_abandoned_claims(),1);self.assertEqual(restarted.recover_abandoned_claims(),0)
        self.assertEqual(restarted.state(work.idempotency_key)['state'],'effect_unknown');self.assertEqual(restarted.claim(work).status,'blocked')
        known=ToolResult(work.generation,work.idempotency_key,ResultStatus.SUCCESS,True,'confirmed by mock provider')
        self.assertEqual(restarted.reconcile(known,'mock reconciliation reference').state,'confirmed');self.assertEqual(restarted.claim(work).status,'blocked')
        self.assertGreater(prepare(controller(restarted)),work.generation)
    def test_cross_process_claim_race(self):
        c,w=self.work();self.j.register(w)
        code="""
import sys
from experiments.relay_turn_controller import ToolIntent,ToolWork,Effect
from experiments.relay_tool_journal import IntentJournal
j=IntentJournal(sys.argv[1]);w=ToolWork(int(sys.argv[2]),sys.argv[3],sys.argv[4],ToolIntent.create('demo_mutation',{'value':'synthetic private payload'}),Effect.MUTATING)
print(j.claim(w).status,flush=True)
"""
        cmd=[sys.executable,'-c',code,str(self.path),str(w.generation),w.commit_key,w.idempotency_key]
        processes=[subprocess.Popen(cmd,cwd=Path(__file__).resolve().parents[1],stdout=subprocess.PIPE,text=True) for _ in range(4)]
        statuses=[]
        try:
            for proc in processes:
                out,_=proc.communicate(timeout=20);self.assertEqual(proc.returncode,0);statuses.append(out.strip())
        finally:
            for proc in processes:
                if proc.poll() is None:proc.kill();proc.wait()
        self.assertEqual(statuses.count('claimed'),1);self.assertEqual(statuses.count('blocked'),3)
    def test_stale_generation_fenced_by_independent_process(self):
        c,w=self.work();self.assertEqual(self.j.register(w).status,'registered')
        code="from experiments.relay_tool_journal import IntentJournal; import sys; print(IntentJournal(sys.argv[1]).allocate_generation())"
        newer=int(subprocess.check_output([sys.executable,'-c',code,str(self.path)],cwd=Path(__file__).resolve().parents[1],text=True,timeout=20))
        self.assertGreater(newer,w.generation);self.assertTrue(c.is_current(w.generation)) # stale local view
        self.assertEqual(self.j.state(w.idempotency_key)['state'],'cancelled');self.assertEqual(self.j.claim(w).status,'stale');self.assertEqual(self.j.register(w).status,'stale')
        self.assertIn('stale_pending_generation_fenced',[a['event'] for a in self.j.audit()])
    def test_claimed_old_generation_late_result_not_current_context(self):
        c=controller(self.j);g=prepare(c);claim=claim_current(c,self.j,g);self.assertIsNotNone(claim)
        newer=self.j.allocate_generation();self.assertGreater(newer,g);self.assertTrue(c.is_current(g))
        result=ToolResult(g,claim.work.idempotency_key,ResultStatus.SUCCESS,True,'late trusted result')
        receipt,delivery=complete_current(c,self.j,claim,result)
        self.assertEqual(receipt.status,'accepted_stale');self.assertEqual(receipt.state,'confirmed');self.assertIsNone(delivery);self.assertEqual(c.accepted_tool_results(),())
        self.assertEqual(self.j.claim(claim.work).status,'stale')
    def test_bridge_rechecks_durable_epoch_after_claim(self):
        c=controller(self.j);g=prepare(c);original=self.j.claim
        def racing_claim(work):
            receipt=original(work);self.j.allocate_generation();return receipt
        with patch.object(self.j,'claim',side_effect=racing_claim):
            self.assertIsNone(claim_current(c,self.j,g))
        self.assertTrue(c.is_current(g));self.assertFalse(self.j.is_current_generation(g))
        self.assertEqual(c.accepted_tool_results(),())
        self.assertIn('late_completion_recorded',[a['event'] for a in self.j.audit()])
    def test_generation_allocator_failure_does_not_fall_back(self):
        c=TurnController(generation_allocator=lambda:1)
        self.assertEqual(c.begin_turn(),1)
        with self.assertRaises(TransitionError):c.begin_turn()
        self.assertFalse(c.snapshot().active)
    def test_bridge_requires_approval_and_unknown_notification(self):
        c=controller(self.j);g=c.begin_turn();t=c.update_transcript(g,1,'synthetic',final=True)
        commit=c.commit(t,Decision(DecisionKind.TOOL,ToolIntent.create('demo_mutation',{'x':1}),confidence=1.)).commit
        self.assertIsNone(claim_current(c,self.j,g));c.approve(g,commit.approval_token)
        claim=claim_current(c,self.j,g);self.assertIsNotNone(claim)
        result=ToolResult(g,claim.work.idempotency_key,ResultStatus.SUCCESS,None,'cannot prove effect')
        receipt,delivery=complete_current(c,self.j,claim,result)
        self.assertEqual(receipt.state,'effect_unknown');self.assertEqual(delivery,Delivery.ACCEPTED)
        self.assertEqual(c.accepted_tool_results()[0].status,ResultStatus.UNKNOWN)
        receipt,delivery=complete_current(c,self.j,claim,result);self.assertEqual(receipt.status,'duplicate');self.assertEqual(delivery,Delivery.DUPLICATE)
