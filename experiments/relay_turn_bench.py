"""Microbenchmark of Python controller transitions only (no audio or model)."""
import argparse
import json
import platform
import statistics
from time import perf_counter_ns

from experiments.relay_turn_controller import (TurnController,ToolPolicy,Effect,Decision,
    DecisionKind,ToolIntent,ToolResult,ResultStatus,SpeechPurpose)

def one():
    c=TurnController({"lookup":ToolPolicy(Effect.READ_ONLY)})
    t0=perf_counter_ns()
    g=c.begin_turn()
    c.update_transcript(g,1,"please ","delete")
    c.update_transcript(g,2,"please ","look up")
    final=c.update_transcript(g,3,"please look up",final=True)
    commit=c.commit(final,Decision(DecisionKind.TOOL,ToolIntent.create("lookup",{"query":"local"}))).commit
    work=c.claim_tool(g)
    c.complete_tool(ToolResult(g,work.idempotency_key,ResultStatus.SUCCESS,False))
    c.enqueue_speech(g,commit.key,"one","Result ready",SpeechPurpose.TOOL_RESULT,work.idempotency_key)
    chunk=c.claim_speech(g)
    c.finish_speech(g,chunk.chunk_id,True)
    c.cancel(g)
    return (perf_counter_ns()-t0)/1000

def run(n=5000):
    for _ in range(300): one()
    values=sorted(one() for _ in range(n))
    return {"scope":"Python state-machine overhead only: full synthetic turn, no external tools/ASR/LLM/TTS/GPU/audio playback",
            "python":platform.python_version(),"machine":platform.machine(),
            "repetitions":n,"warmup":300,"unit":"microseconds",
            "p50":statistics.median(values),"p95":values[min(n-1,int(.95*n))],
            "min":values[0],"max":values[-1]}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repetitions",type=int,default=5000)
    a=p.parse_args()
    if a.repetitions<100: p.error("at least 100 repetitions")
    print(json.dumps(run(a.repetitions),indent=2))
