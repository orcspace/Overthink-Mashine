import threading
import unittest
from concurrent.futures import ThreadPoolExecutor

from experiments.relay_turn_controller import (
    CommitReceipt, Decision, DecisionKind, Delivery, Disposition, Effect,
    ResultStatus, SpeechPurpose, ToolIntent, ToolPolicy, ToolResult, TransitionError,
    TurnController,
)


class TurnControllerTests(unittest.TestCase):
    def setUp(self):
        self.c=TurnController({"weather":ToolPolicy(Effect.READ_ONLY),
                               "delete_file":ToolPolicy(Effect.MUTATING),
                               "sensitive_read":ToolPolicy(Effect.READ_ONLY,True)})

    def tool_decision(self,name="weather",**kw):
        return Decision(DecisionKind.TOOL,ToolIntent.create(name,{"city":"Bishkek"}),**kw)

    def final(self,text="weather"):
        generation=self.c.begin_turn()
        return generation,self.c.update_transcript(generation,1,text,final=True)

    def commit_tool(self,name="weather"):
        g,t=self.final()
        c=self.c.commit(t,self.tool_decision(name)).commit
        return g,c

    def test_partial_and_correction_before_final(self):
        g=self.c.begin_turn()
        partial=self.c.update_transcript(g,1,"please ","delete this")
        with self.assertRaises(TransitionError):
            self.c.commit(partial,self.tool_decision("delete_file"))
        self.assertIsNone(self.c.claim_tool(g))
        self.assertEqual(self.c.enqueue_speech(g,"not-committed","chunk","text"),Delivery.STALE_IGNORED)
        revised=self.c.update_transcript(g,2,"please ","check weather")
        self.assertEqual(self.c.commit(partial,self.tool_decision("delete_file")).status,Delivery.STALE_IGNORED)
        self.assertFalse(revised.final)
        final=self.c.update_transcript(g,3,"please check weather",final=True)
        c=self.c.commit(final,self.tool_decision()).commit
        self.assertEqual(c.disposition,Disposition.TOOL_READY)
        self.assertEqual(self.c.claim_tool(g).intent.name,"weather")

    def test_retracting_stable_prefix_requires_new_generation(self):
        g=self.c.begin_turn()
        old=self.c.update_transcript(g,1,"delete it")
        with self.assertRaises(TransitionError):
            self.c.update_transcript(g,2,"don't delete it",final=True)
        corrected=self.c.restart_with_correction(g,"don't delete it",final=True)
        self.assertGreater(corrected.generation,g)
        self.assertEqual(self.c.commit(old,self.tool_decision("delete_file")).status,Delivery.STALE_IGNORED)
        result=self.c.commit(corrected,self.tool_decision("delete_file",negated=True))
        self.assertEqual(result.commit.disposition,Disposition.NO_ACTION)
        self.assertIsNone(self.c.claim_tool(corrected.generation))

    def test_negation_ambiguity_and_unknown_tools_fail_closed(self):
        cases=[
            (self.tool_decision("delete_file",negated=True),Disposition.NO_ACTION),
            (self.tool_decision("weather",ambiguous=True),Disposition.CLARIFY),
            (self.tool_decision("weather",confidence=.3),Disposition.CLARIFY),
            (self.tool_decision("undeclared"),Disposition.CLARIFY),
        ]
        for d,expected in cases:
            with self.subTest(d=d.kind,expected=expected):
                g,t=self.final("negated or unclear")
                self.assertEqual(self.c.commit(t,d).commit.disposition,expected)
                self.assertIsNone(self.c.claim_tool(g))

    def test_mutation_needs_exact_owner_approval_and_idempotence(self):
        g,c=self.commit_tool("delete_file")
        self.assertEqual(c.disposition,Disposition.TOOL_PENDING_CONFIRMATION)
        self.assertIsNone(self.c.claim_tool(g))
        with self.assertRaises(TransitionError):
            self.c.approve(g,"wrong")
        self.assertEqual(self.c.approve(g,c.approval_token),Delivery.ACCEPTED)
        self.assertEqual(self.c.approve(g,c.approval_token),Delivery.DUPLICATE)
        w=self.c.claim_tool(g)
        self.assertEqual(w.effect,Effect.MUTATING)
        self.assertIsNone(self.c.claim_tool(g))
        r=ToolResult(g,w.idempotency_key,ResultStatus.SUCCESS,True,"completed")
        self.assertEqual(self.c.complete_tool(r),Delivery.ACCEPTED)
        self.assertEqual(self.c.complete_tool(r),Delivery.DUPLICATE)
        self.assertEqual(len(self.c.accepted_tool_results()),1)

    def test_policy_can_require_confirmation_for_read(self):
        g,c=self.commit_tool("sensitive_read")
        self.assertTrue(self.c.snapshot().approval_pending)
        self.assertEqual(c.disposition,Disposition.TOOL_PENDING_CONFIRMATION)
        self.c.approve(g,c.approval_token)
        self.assertEqual(self.c.claim_tool(g).effect,Effect.READ_ONLY)

    def test_duplicate_commit_and_conflicting_repeat(self):
        g,t=self.final()
        first=self.c.commit(t,self.tool_decision())
        repeat=self.c.commit(t,self.tool_decision())
        self.assertEqual(first.commit,repeat.commit)
        self.assertEqual(repeat.status,Delivery.DUPLICATE)
        with self.assertRaises(TransitionError):
            self.c.commit(t,Decision(DecisionKind.SPEAK,speech="contradiction"))
        self.assertEqual(self.c.snapshot().tool_pending,1)
        self.assertIsNotNone(self.c.claim_tool(g))
        self.assertIsNone(self.c.claim_tool(g))

    def test_duplicate_conflicting_revision_and_final_immutable(self):
        g=self.c.begin_turn()
        t=self.c.update_transcript(g,1,"abc","d")
        self.assertEqual(t,self.c.update_transcript(g,1,"abc","d"))
        with self.assertRaises(TransitionError):
            self.c.update_transcript(g,1,"abc","e")
        self.assertIsNone(self.c.update_transcript(g,0,"abc"))
        self.c.update_transcript(g,2,"abcde",final=True)
        with self.assertRaises(TransitionError):
            self.c.update_transcript(g,3,"abcdef",final=True)

    def test_cancel_clears_queues_and_old_approval(self):
        g,c=self.commit_tool("delete_file")
        self.c.enqueue_speech(g,c.key,"ask","Confirm deletion",SpeechPurpose.CONFIRMATION_PROMPT)
        self.assertEqual(self.c.snapshot().speech_pending,1)
        self.c.approve(g,c.approval_token)
        self.assertEqual(self.c.snapshot().speech_pending,0)
        self.assertEqual(self.c.snapshot().tool_pending,1)
        self.assertTrue(self.c.cancel(g))
        self.assertEqual(self.c.snapshot().speech_pending,0)
        self.assertEqual(self.c.snapshot().tool_pending,0)
        self.assertIsNone(self.c.claim_tool(g))
        self.assertEqual(self.c.approve(g,c.approval_token),Delivery.STALE_IGNORED)
        self.assertEqual(self.c.enqueue_speech(g,c.key,"late","late"),Delivery.STALE_IGNORED)
        self.assertFalse(self.c.cancel(g))
        self.assertTrue(any(a.event=="tool_queue_cleared" for a in self.c.audit()))

    def test_interrupt_discards_unclaimed_audio_queue(self):
        g,t=self.final("hi")
        c=self.c.commit(t,Decision(DecisionKind.SPEAK,speech="a")).commit
        self.c.enqueue_speech(g,c.key,"next","b")
        self.assertEqual(self.c.snapshot().speech_pending,2)
        self.assertTrue(self.c.cancel(g))
        self.assertEqual(self.c.snapshot().speech_pending,0)
        self.assertIsNone(self.c.claim_speech(g))

    def test_late_claimed_tool_effect_never_becomes_new_turn_context(self):
        g,c=self.commit_tool("delete_file")
        self.c.approve(g,c.approval_token)
        w=self.c.claim_tool(g)
        self.c.cancel(g)
        new,newticket=self.final("new utterance")
        nc=self.c.commit(newticket,Decision(DecisionKind.SPEAK,speech="new reply")).commit
        result=ToolResult(g,w.idempotency_key,ResultStatus.SUCCESS,True,"old external effect")
        self.assertEqual(self.c.complete_tool(result),Delivery.STALE_COMPLETION_RECORDED)
        self.assertEqual(self.c.complete_tool(result),Delivery.DUPLICATE)
        self.assertEqual(self.c.accepted_tool_results(),())
        self.assertEqual(self.c.snapshot().result_count,0)
        self.assertTrue(any(a.event=="late_tool_completion" and a.effect_applied is True for a in self.c.audit()))
        self.assertNotIn("old external effect",[str(x) for x in self.c.audit()])
        with self.assertRaises(TransitionError):
            self.c.enqueue_speech(new,nc.key,"old","old result",SpeechPurpose.TOOL_RESULT,w.idempotency_key)

    def test_unclaimed_or_forged_callback_does_not_consume_work(self):
        g,c=self.commit_tool()
        nope=ToolResult(g,"fabricated",ResultStatus.SUCCESS,False)
        self.assertEqual(self.c.complete_tool(nope),Delivery.REJECTED_UNCLAIMED)
        w=self.c.claim_tool(g)
        self.assertEqual(self.c.complete_tool(ToolResult(g+1,w.idempotency_key,ResultStatus.SUCCESS,False)),Delivery.REJECTED_UNCLAIMED)
        self.assertEqual(self.c.complete_tool(ToolResult(g,w.idempotency_key,ResultStatus.SUCCESS,False)),Delivery.ACCEPTED)

    def test_tool_result_speech_requires_current_completion(self):
        g,c=self.commit_tool()
        with self.assertRaises(TransitionError):
            self.c.enqueue_speech(g,c.key,"x","said done")
        w=self.c.claim_tool(g)
        with self.assertRaises(TransitionError):
            self.c.enqueue_speech(g,c.key,"x","said done",SpeechPurpose.TOOL_RESULT,w.idempotency_key)
        self.c.complete_tool(ToolResult(g,w.idempotency_key,ResultStatus.SUCCESS,False))
        self.assertEqual(self.c.enqueue_speech(g,c.key,"x","weather result",SpeechPurpose.TOOL_RESULT,w.idempotency_key),Delivery.ACCEPTED)
        a=self.c.claim_speech(g)
        self.assertEqual(a.result_key,w.idempotency_key)

    def test_audio_order_dedupe_and_late_callback(self):
        g,t=self.final("hi")
        c=self.c.commit(t,Decision(DecisionKind.SPEAK,speech="Hello.")).commit
        self.c.enqueue_speech(g,c.key,"next"," How are you?")
        self.assertEqual(self.c.enqueue_speech(g,c.key,"next"," How are you?"),Delivery.DUPLICATE)
        with self.assertRaises(TransitionError):
            self.c.enqueue_speech(g,c.key,"next","Different")
        first=self.c.claim_speech(g)
        self.assertEqual(first.sequence,0)
        self.assertIsNone(self.c.claim_speech(g))
        self.assertEqual(self.c.finish_speech(g,first.chunk_id,True),Delivery.ACCEPTED)
        self.assertEqual(self.c.heard_speech(),("Hello.",))
        second=self.c.claim_speech(g)
        self.assertEqual(second.sequence,1)
        self.c.cancel(g)
        self.c.begin_turn()
        self.assertEqual(self.c.finish_speech(g,second.chunk_id,True),Delivery.STALE_COMPLETION_RECORDED)
        self.assertEqual(self.c.heard_speech(),())
        self.assertEqual(self.c.finish_speech(g,second.chunk_id,False),Delivery.DUPLICATE)

    def test_cancel_before_claim_race_is_linearizable(self):
        g,c=self.commit_tool()
        gate=threading.Event()
        observed=[]
        def interrupter():
            observed.append(self.c.cancel(g))
            gate.set()
        def dispatcher():
            self.assertTrue(gate.wait(2))
            observed.append(self.c.claim_tool(g))
        a=threading.Thread(target=interrupter);b=threading.Thread(target=dispatcher)
        b.start();a.start();a.join(2);b.join(2)
        self.assertEqual(observed,[True,None])

    def test_simultaneous_commit_and_claim_produce_one_work(self):
        g,t=self.final("weather")
        barrier=threading.Barrier(8)
        def parallel_commit(_):
            barrier.wait(timeout=3)
            return self.c.commit(t,self.tool_decision())
        with ThreadPoolExecutor(max_workers=8) as pool:
            results=list(pool.map(parallel_commit,range(8)))
        self.assertEqual(sum(r.status==Delivery.ACCEPTED for r in results),1)
        self.assertEqual(sum(r.status==Delivery.DUPLICATE for r in results),7)
        barrier=threading.Barrier(8)
        def parallel_claim(_):
            barrier.wait(timeout=3)
            return self.c.claim_tool(g)
        with ThreadPoolExecutor(max_workers=8) as pool:
            claims=list(pool.map(parallel_claim,range(8)))
        self.assertEqual(sum(x is not None for x in claims),1)

    def test_stop_and_handoff_never_execute_tool(self):
        for kind,disposition in ((DecisionKind.STOP,Disposition.STOP),(DecisionKind.HANDOFF,Disposition.HANDOFF)):
            g,t=self.final()
            c=self.c.commit(t,Decision(kind)).commit
            self.assertEqual(c.disposition,disposition)
            self.assertIsNone(self.c.claim_tool(g))

    def test_semantic_stop_respects_negation_and_uncertainty(self):
        cases=[
            ("Не останавливай.", {"negated":True}, Disposition.NO_ACTION),
            ("Do not stop.", {"negated":True,"ambiguous":True}, Disposition.NO_ACTION),
            ("Может, остановись?", {"ambiguous":True}, Disposition.CLARIFY),
            ("Stop?", {"confidence":.4}, Disposition.CLARIFY),
            ("", {}, Disposition.CLARIFY),
            ("Остановись.", {}, Disposition.STOP),
        ]
        for text,flags,expected in cases:
            with self.subTest(text=text,expected=expected):
                g,t=self.final(text)
                before=self.c.snapshot()
                receipt=self.c.commit(t,Decision(DecisionKind.STOP,**flags))
                self.assertEqual(receipt.commit.disposition,expected)
                self.assertEqual(self.c.snapshot().generation,before.generation)
                self.assertTrue(self.c.is_current(g))
                self.assertIsNone(self.c.claim_tool(g))
                self.assertEqual(self.c.snapshot().speech_pending,0)
                if expected==Disposition.STOP:
                    # Accepted semantic intent is the trusted application's
                    # trigger to invoke its cancellation primitive.
                    self.assertTrue(self.c.cancel(g,"confirmed_semantic_stop"))
                    self.assertFalse(self.c.is_current(g))
                else:
                    self.assertEqual(self.c.commit(t,Decision(DecisionKind.STOP,**flags)).status,Delivery.DUPLICATE)

    def test_trusted_barge_in_is_not_partial_semantic_stop(self):
        g=self.c.begin_turn()
        partial=self.c.update_transcript(g,0,"do ","not stop")
        with self.assertRaises(TransitionError):
            self.c.commit(partial,Decision(DecisionKind.STOP))
        self.assertTrue(self.c.is_current(g))
        self.assertTrue(self.c.cancel(g,"trusted_audio_interrupt"))
        self.assertFalse(self.c.is_current(g))
        self.assertFalse(self.c.cancel(g,"late_event"))

    def test_canonical_arguments_detached_from_mutable_input(self):
        args={"city":"Bishkek","nested":{"a":1}}
        i=ToolIntent.create("weather",args)
        args["nested"]["a"]=9
        self.assertEqual(i.arguments["nested"]["a"],1)
        with self.assertRaises(TransitionError):
            ToolIntent.create("weather",{"value":float("nan")})

if __name__=="__main__":
    unittest.main()
