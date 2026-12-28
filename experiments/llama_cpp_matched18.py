"""Opt-in actual GGUF deployment probe. Synthetic routing only; no tools execute.

Starts a temporary llama-server on a private Unix socket, never a TCP listener.
Uses the exact prior matched18 case IDs/system prompt/max tokens, local HF
tokenizer with remote code disabled, and sends exact token IDs to llama.cpp.
Do not run concurrently with other full-model experiments.
"""
from __future__ import annotations
import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
from run_relay_baseline import system_prompt, _parse_output
from evaluate_relay import evaluate, load_jsonl, validate_cases


class UnixHTTP(http.client.HTTPConnection):
    def __init__(self, path: Path, timeout=90):
        super().__init__("localhost", timeout=timeout)
        self.path = str(path)

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


def call(path: Path, method: str, route: str, payload=None):
    connection = UnixHTTP(path)
    try:
        connection.request(method, route, None if payload is None else json.dumps(payload).encode("utf-8"),
                           {"Content-Type": "application/json", "Connection": "close"})
        response = connection.getresponse()
        body = response.read(16 * 1024 * 1024 + 1)
        if len(body) > 16 * 1024 * 1024:
            raise RuntimeError("Unexpected oversized diagnostic response")
        if response.status != 200:
            raise RuntimeError(f"Local server {route}: HTTP {response.status} {body[:512]!r}")
        return json.loads(body)
    finally:
        connection.close()


def sha(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def run(args):
    prior = json.loads((ROOT/"experiments/qwen35_phaseweave_routing_report.json").read_text())
    cases_all = load_jsonl(ROOT/"benchmarks/relay_live_cases.jsonl")
    lookup = {r["id"]:r for r in cases_all}
    cases = [lookup[x] for x in prior["case_ids"]]
    spec=json.loads((ROOT/"benchmarks/relay_tools.json").read_text())
    validate_cases(cases, spec)
    prompt_sha=hashlib.sha256(system_prompt(spec).encode()).hexdigest()
    assert prompt_sha == prior["prompt_sha256"], "Prompt changed since original matched18"
    assert len(cases)==18 and prior["max_new_tokens"]==48
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(args.tokenizer),local_files_only=True,trust_remote_code=False)
    args.output.mkdir(parents=True, exist_ok=False)
    log_path = args.output/"server.log"
    predictions = []
    token_checks = []
    cache_checks = []
    with tempfile.TemporaryDirectory(prefix="om-llama-") as temporary, log_path.open("w",encoding="utf-8") as log:
        private = Path(temporary)
        assert private.stat().st_mode & 0o077 == 0
        sock = private/"probe.sock"
        cmd=[str(args.server.resolve()),"-m",str(args.model.resolve()),"--host",str(sock),
             "--no-webui","-ngl","0","-t",str(args.threads),"-tb",str(args.threads),"-np","1",
             "-c","1024","-b","512","-ub","512"]
        env=dict(os.environ,HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",OMP_NUM_THREADS=str(args.threads))
        process=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
        try:
            for _ in range(120):
                if process.poll() is not None:raise RuntimeError("Native loader exited; inspect external log")
                try:
                    if call(sock,"GET","/health").get("status")=="ok":break
                except (OSError,RuntimeError):pass
                time.sleep(.5)
            else:raise TimeoutError("Native server health deadline")
            with (args.output/"predictions.jsonl").open("x",encoding="utf-8") as rows:
                for case in cases:
                    user=json.dumps({"stage":case["stage"],"transcript":case["conversation"]},ensure_ascii=False,separators=(",",":"))
                    messages=[{"role":"system","content":system_prompt(spec)},{"role":"user","content":user}]
                    prompt=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
                    ids=tok(prompt,add_special_tokens=False)["input_ids"]
                    server_ids=call(sock,"POST","/tokenize",{"content":prompt,"add_special":False,"parse_special":True})["tokens"]
                    token_checks.append({"id":case["id"],"match":ids==server_ids,"hf_tokens":len(ids),"gguf_tokens":len(server_ids)})
                    if ids!=server_ids:raise RuntimeError("Tokenizer mismatch; no quality comparison claimed")
                    if len(ids)+48>1024:raise RuntimeError("Matched prompt exceeds fixed context")
                    req={"prompt":ids,"n_predict":48,"temperature":-1.0,"top_k":0,"top_p":1.0,"min_p":0.0,
                         "seed":2026,"cache_prompt":False,"stream":False,"return_tokens":True}
                    start=time.perf_counter()
                    response=call(sock,"POST","/completion",req)
                    wall=(time.perf_counter()-start)*1000
                    output_ids=response.get("tokens")
                    if not isinstance(output_ids,list) or any(type(x) is not int for x in output_ids):
                        raise RuntimeError("Completion did not return actual generated token IDs")
                    if response.get("truncated"):raise RuntimeError("Unexpected truncated completion")
                    raw=tok.decode(output_ids,skip_special_tokens=True).strip()
                    pred={"id":case["id"],**_parse_output(raw),"raw_output":raw,"latency_ms":wall,
                          "input_tokens":len(ids),"output_tokens":len(output_ids),"native_timings":response.get("timings")}
                    predictions.append(pred)
                    rows.write(json.dumps(pred,ensure_ascii=False,allow_nan=False)+"\n");rows.flush()
                    print(case["id"],pred.get("decision"),round(wall,1),flush=True)
            # Two benign exact-token prefix continuations. Verify actual cache reuse;
            # compare top-token output and probabilities, not full-logit parity.
            for text in ("A short test: the weather is", "Простой тест: сегодня погода"):
                ids=tok(text,add_special_tokens=False)["input_ids"]
                prefix=ids[:-1]; assert prefix
                base={"n_predict":1,"temperature":-1.0,"top_k":0,"top_p":1.0,"min_p":0.0,"seed":2026,
                      "return_tokens":True,"n_probs":5,"stream":False}
                call(sock,"POST","/completion",{**base,"prompt":prefix,"cache_prompt":False})
                cached=call(sock,"POST","/completion",{**base,"prompt":ids,"cache_prompt":True})
                fresh=call(sock,"POST","/completion",{**base,"prompt":ids,"cache_prompt":False})
                cached_tokens=cached.get("tokens",[])
                fresh_tokens=fresh.get("tokens",[])
                cache_checks.append({"prompt_sha256":hashlib.sha256(text.encode()).hexdigest(),"prompt_tokens":len(ids),"cached":cached.get("tokens_cached"),"fresh":fresh.get("tokens_cached"),
                                     "cached_top1":cached_tokens,"fresh_top1":fresh_tokens,"top1_match":cached_tokens==fresh_tokens and bool(cached_tokens),
                                     "cached_top5":cached.get("completion_probabilities"),"fresh_top5":fresh.get("completion_probabilities"),
                                     "scope":"reported top probabilities only; not full logits or cache consistency gate"})
        finally:
            process.terminate()
            try:process.wait(timeout=10)
            except subprocess.TimeoutExpired:process.kill();process.wait(timeout=10)
    score=evaluate(cases,predictions,spec)
    report={"scope":"Matched18 synthetic decision/typed JSON, no real actions. Native CPU Q8_0 vs prior dense reference; latency protocols differ.",
            "source_revision":args.source_revision,"llama_cpp_commit":args.llama_commit,"model_sha256":sha(args.model),"threads":args.threads,
            "device":"CPU","backend":"llama.cpp native Q8_0","case_ids":prior["case_ids"],"case_count":len(cases),
            "max_new_tokens":48,"prompt_sha256":prompt_sha,"tokenizer_matches":sum(c["match"] for c in token_checks),
            "tokenizer_checks":token_checks,"cache_checks":cache_checks,
            "baseline_metrics":prior["variants"]["dense"]["metrics"],"candidate_metrics":score["metrics"],
            "limitations":["Greedy decoding of exact prompt token IDs; fixed 18 synthetic cases only.","Latency includes different HTTP/native runtime overhead; do not claim speedup over PyTorch.","Cache tests compare top-1/returned top probabilities only, not full logits."]}
    (args.output/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("server","model","tokenizer","output"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--threads",type=int,default=4,choices=range(1,9))
    p.add_argument("--source-revision",required=True)
    p.add_argument("--llama-commit",default="6a1e889f728c662bff50916d71152465b059c69f")
    a=p.parse_args()
    for v in (a.source_revision,a.llama_commit):
        if len(v)!=40 or any(c not in "0123456789abcdef" for c in v):p.error("Full pinned revision required")
    if a.model.stat().st_size>900_000_000:p.error("GGUF exceeds 0.9 GB cap")
    print(json.dumps(run(a)["candidate_metrics"],indent=2))

if __name__=="__main__":main()
