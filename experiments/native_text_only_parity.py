"""Sequential full conditional-vs-text-only native Qwen parity, no weight export.

Both models are local checkpoints; never hold both full parameter sets in RAM.
The original must be the conditional Qwen3.5, derivative standalone text config.
"""
from __future__ import annotations
import argparse,gc,json,time
import hashlib
from pathlib import Path
from overthink import runtime

PROMPTS=("Tell me why stopping a task is different from pausing it.",
         "Объясни коротко, чем таймер отличается от будильника.")

def fingerprint(path):
    result={}
    for p in sorted([path/"config.json",*path.glob("*.safetensors")]):
        h=hashlib.sha256()
        with p.open("rb") as f:
            while b:=f.read(4*1024**2):h.update(b)
        result[p.name]={"sha256":h.hexdigest(),"bytes":p.stat().st_size}
    return result

def native_summary(model):
    named=list(model.named_parameters())
    vision=sum(p.numel() for n,p in named if n.startswith(("model.visual.","visual.")))
    mtp=sum(p.numel() for n,p in named if n.startswith("mtp.") or ".mtp." in n)
    inp=model.get_input_embeddings();out=model.get_output_embeddings()
    if inp is None or out is None:raise RuntimeError("Expected native language embeddings")
    tied=inp.weight.data_ptr()==out.weight.data_ptr()
    return {"model_class":type(model).__name__,"model_type":model.config.model_type,
            "loaded_unique_parameters":sum(p.numel() for _,p in named),
            "vision_parameters":int(vision),"mtp_parameters":int(mtp),"tied_embeddings":bool(tied),
            "text_layers":len(runtime.text_layers(model))}

def run_checkpoint(path,ids):
    model,info=runtime.load_runtime(path,device="cpu",dtype="float32")
    try:
        summary=native_summary(model)
        logits=[runtime.probe_logits(model,[tokens])[0] for tokens in ids]
        return summary,logits
    finally:
        del model
        gc.collect()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source",type=Path,required=True);ap.add_argument("--text-only",type=Path,required=True)
    ap.add_argument("--report",type=Path,required=True);ap.add_argument("--revision")
    ap.add_argument("--threads",type=int,default=4)
    a=ap.parse_args()
    if not 1<=a.threads<=16:raise ValueError("Invalid thread count")
    import torch
    from transformers import AutoTokenizer
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);torch.manual_seed(2026)
    start=time.perf_counter()
    sf=fingerprint(a.source);tf=fingerprint(a.text_only)
    tok=AutoTokenizer.from_pretrained(str(a.source),local_files_only=True,trust_remote_code=False)
    text_tok=AutoTokenizer.from_pretrained(str(a.text_only),local_files_only=True,trust_remote_code=False)
    ids=[tok(p,add_special_tokens=False).input_ids for p in PROMPTS]
    if ids != [text_tok(p,add_special_tokens=False).input_ids for p in PROMPTS]:
        raise RuntimeError("Text tokenizer differs on fixed benchmark prompts")
    del tok,text_tok
    source,baseline=run_checkpoint(a.source,ids)
    print("SOURCE",json.dumps(source),flush=True)
    candidate,output=run_checkpoint(a.text_only,ids)
    print("TEXT_ONLY",json.dumps(candidate),flush=True)
    if source["model_class"]!="Qwen3_5ForConditionalGeneration" or candidate["model_class"]!="Qwen3_5ForCausalLM":
        raise RuntimeError("Expected native conditional→standalone text class")
    if not source["tied_embeddings"] or not candidate["tied_embeddings"] or candidate["vision_parameters"] or candidate["mtp_parameters"]:
        raise RuntimeError("Expected text-only graph and tied embeddings")
    comparison=runtime.compare_logits(baseline,output)
    report={"scope":"Native CPU float32 text-only numerical parity on two fixed EN/RU prompts and one cached decode each. Sequential model loading.",
            "source_revision":a.revision,"source_files":sf,"text_only_files":tf,
            "device":"cpu","dtype":"float32","threads":torch.get_num_threads(),"torch":torch.__version__,
            "identical_tokenizer_ids":True,"token_lengths":[len(t) for t in ids],"source":source,"text_only":candidate,
            "loaded_parameter_delta":candidate["loaded_unique_parameters"]-source["loaded_unique_parameters"],
            "comparison":comparison,"elapsed_seconds":time.perf_counter()-start,
            "limitations":["Fixed numerical probes only, not multilingual generation quality, image compatibility, MTP training or performance.",
                           "Vision and MTP intentionally removed in standalone derivative. Source loaded parameter counts exclude unused MTP serialization."]}
    a.report.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("PARITY",json.dumps({k:v for k,v in comparison.items() if k not in ("checks","measurements")}),flush=True)
    if not comparison["passed"]:raise SystemExit("Native text-only parity did not pass")
if __name__=="__main__":main()
