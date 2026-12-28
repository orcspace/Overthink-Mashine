"""Listener-free matched routing/cache test using llama_cpp_local_runner.cpp."""
from __future__ import annotations
import argparse, hashlib, json, os, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"benchmarks"))
from run_relay_baseline import system_prompt,_parse_output
from evaluate_relay import load_jsonl,evaluate,validate_cases


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(8*1024*1024),b""):h.update(b)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("runner","backend-dir","model","tokenizer","output"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--scope",choices=("matched18","full98"),default="matched18")
    p.add_argument("--threads",type=int,default=4,choices=range(1,9))
    p.add_argument("--timeout",type=int,default=360)
    p.add_argument("--reuse",type=Path,help="Validated matched18 report directory for full98")
    p.add_argument("--source-revision",required=True)
    a=p.parse_args()
    if a.model.stat().st_size>900_000_000:p.error("GGUF exceeds cap")
    if len(a.source_revision)!=40 or any(c not in "0123456789abcdef" for c in a.source_revision):p.error("Full source SHA required")
    if not 1<=a.timeout<=360:p.error("Timeout must be 1..360 seconds")
    a.output.mkdir(parents=True,exist_ok=False)
    prior=json.loads((ROOT/"experiments/qwen35_phaseweave_routing_report.json").read_text())
    full=json.loads((ROOT/"experiments/qwen35_full98_baseline_report.json").read_text())
    spec=json.loads((ROOT/"benchmarks/relay_tools.json").read_text())
    allcases=load_jsonl(ROOT/"benchmarks/relay_live_cases.jsonl")
    indexed={c["id"]:c for c in allcases}
    chosen=[indexed[k] for k in prior["case_ids"]] if a.scope=="matched18" else allcases
    validate_cases(chosen,spec)
    prompt_sha=hashlib.sha256(system_prompt(spec).encode()).hexdigest()
    assert prompt_sha==prior["prompt_sha256"]==full["metadata"]["prompt_sha256"]
    assert prior["max_new_tokens"]==full["metadata"]["max_new_tokens"]==48
    model_hash=sha(a.model)
    reused=[]
    old_token_checks=[]; old_cache=[]
    if a.reuse:
        old=json.loads((a.reuse/"report.json").read_text())
        assert a.scope=="full98" and old["scope"]=="matched18" and old["complete"]
        assert old["model_sha256"]==model_hash and old["threads"]==a.threads and old["prompt_sha256"]==prompt_sha and old["runner_sha256"]==sha(a.runner)
        assert old["case_ids"]==prior["case_ids"]
        reused=load_jsonl(a.reuse/"predictions.jsonl")
        old_token_checks=old["tokenizer_checks"];old_cache=old["cache_checks"]
        assert len(reused)==18
    seen={r["id"] for r in reused}
    pending=[r for r in chosen if r["id"] not in seen]
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(str(a.tokenizer),local_files_only=True,trust_remote_code=False)
    mf=a.output/"manifest.tsv"
    with mf.open("x",encoding="utf-8") as f:
        def row(id,mode,text):
            ids=tok(text,add_special_tokens=False)["input_ids"]
            assert 1<=len(ids)<=976
            f.write(id+"\t"+mode+"\t"+text.encode().hex()+"\t"+",".join(map(str,ids))+"\n")
        for c in pending:
            user=json.dumps({"stage":c["stage"],"transcript":c["conversation"]},ensure_ascii=False,separators=(",",":"))
            prompt=tok.apply_chat_template([{"role":"system","content":system_prompt(spec)},{"role":"user","content":user}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            row(c["id"],"gen",prompt)
        if not a.reuse:
            row("cache-en","cache","A short test: the weather is")
            row("cache-ru","cache","Простой тест: сегодня погода")
    env=dict(os.environ,HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",OMP_NUM_THREADS=str(a.threads),MKL_NUM_THREADS=str(a.threads))
    raw=a.output/"native.jsonl"
    returncode=None;timed_out=False
    with mf.open("rb") as inf,raw.open("xb") as out,(a.output/"runtime.log").open("xb") as log:
        try:
            result=subprocess.run([str(a.runner.resolve()),str(a.model.resolve()),str(a.backend_dir.resolve()),str(a.threads)],stdin=inf,stdout=out,stderr=log,env=env,timeout=a.timeout)
            returncode=result.returncode
        except subprocess.TimeoutExpired:timed_out=True
    # External raw events preserve only synthetic fixture IDs and generated token IDs.
    events=load_jsonl(raw)
    parsed=list(reused);checks=list(old_token_checks);cache=list(old_cache);load=None
    for event in events:
        kind=event["event"]
        if kind=="load":load=event
        elif kind=="tokenizer":checks.append(event)
        elif kind=="cache":cache.append(event)
        elif kind=="generation":
            answer=tok.decode(event["generated"],skip_special_tokens=True).strip()
            parsed.append({"id":event["id"],**_parse_output(answer),"raw_output":answer,"input_tokens":event["input_tokens"],"output_tokens":len(event["generated"]),"latency_ms":event["prefill_ms"]+event["decode_ms"],"native_prefill_ms":event["prefill_ms"],"native_decode_ms":event["decode_ms"]})
    with (a.output/"predictions.jsonl").open("x") as f:
        for r in parsed:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+"\n")
    complete=returncode==0 and len(parsed)==len(chosen) and all(c["match"] for c in checks)
    score=evaluate(chosen,parsed,spec)
    baseline=prior["variants"]["dense"]["metrics"] if a.scope=="matched18" else full["metrics"]
    report={"scope":a.scope,"source_revision":a.source_revision,"llama_cpp_commit":"6a1e889f728c662bff50916d71152465b059c69f","runner_sha256":sha(a.runner),"model_sha256":model_hash,"threads":a.threads,"backend":"native llama.cpp Q8_0 CPU C API, no listener", "case_ids":[c["id"] for c in chosen],"case_count":len(chosen),"generated_count":len(parsed),"reused_count":len(reused),"max_new_tokens":48,"prompt_sha256":prompt_sha,"tokenizer_checks":checks,"tokenizer_matches":sum(c["match"] and not c["id"].startswith("cache-") for c in checks),"cache_checks":cache,"cache_gate_passed":bool(len(cache)==2 and all(c["argmax_same"] and c["max_abs"]<=5e-4 and c["prefix_pos_max"]==c["prefix_tokens"]-1 for c in cache)),"cache_gate_criterion":"full final logits max abs <=5e-4, same argmax, prefix memory position confirmed, both benign probes; diagnostic gate only", "load":load,"complete":complete,"returncode":returncode,"timed_out":timed_out,"candidate_metrics":score["metrics"],"baseline_metrics":baseline,"parse_failures":sum("parse_error" in r for r in parsed),"limitations":["Synthetic closed fixture; no real action authorization or inference quality generalization.","No speed comparison across unlike native C API and Python/Torch protocols.","Full98 includes prior prompt-development cases, not a blind heldout test.","Cache probe two benign token sequences; not broad cache proof."]}
    (a.output/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
    print(json.dumps({k:report[k] for k in ("complete","generated_count","tokenizer_matches","cache_gate_passed","candidate_metrics","parse_failures","returncode")},indent=2))
    return 0 if complete else 1
if __name__=="__main__":sys.exit(main())
