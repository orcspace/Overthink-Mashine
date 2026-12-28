"""Opt-in official-Qwen PhaseWeave prototype, no training or weight exports.

Requires a local Qwen3.5-0.8B safetensors checkpoint. Run from repo root:
  python -m experiments.phaseweave_native_probe --model /path/to/qwen \
    --report /path/to/results.json --activations /private/path/activations.npz

All calibration prompts are written here, not private user text. Optional
activation arrays must be saved *outside* the project; do not commit weights.
"""
from __future__ import annotations
import argparse
import gc
import json
from pathlib import Path
import platform
import statistics
import time
from overthink import runtime

TRAIN_PROMPTS=[
    "Open the calculator and multiply seven by eight.",
    "What is the time in Bishkek?",
    "Find a folder named project on my computer.",
    "Don't open anything; just explain how a timer works.",
    "Please cancel the current action.",
    "Tell me one short interesting fact about birds.",
    "Открой калькулятор и посчитай двадцать плюс семь.",
    "Поставь таймер на пять минут.",
    "Не запускай приложение, просто объясни как оно работает.",
    "Скажи, какая столица Кыргызстана.",
    "Остановись и дождись моего следующего сообщения.",
    "Найди документ с названием план, но ничего не удаляй.",
]
TEST_PROMPTS=[
    "Could you explain the difference between a file and a folder?",
    "Stop the current operation and do not retry.",
    "Скажи коротко, зачем нужна оперативная память.",
    "Покажи список задач, но пока не изменяй его.",
]


def extract_activations(model, tokenizer, layer, destination):
    import numpy as np
    import torch
    native=runtime.text_layers(model)[layer][1].mlp
    device=next(model.parameters()).device
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token=tokenizer.eos_token

    class ReachedLayer(Exception):
        pass

    def capture(prompts):
        encoded=tokenizer(prompts,padding=True,return_tensors="pt").to(device)
        mask=encoded["attention_mask"].bool()
        captured=[]
        def hook(module,args):
            h=args[0]
            # Real layer inputs only, without padded rows.
            captured.append(h[mask].detach().float().cpu().numpy())
            raise ReachedLayer()
        handle=native.register_forward_pre_hook(hook)
        try:
            with torch.inference_mode():
                model(**encoded,use_cache=False,return_dict=True)
        except ReachedLayer:
            pass
        finally:
            handle.remove()
        if len(captured)!=1:
            raise RuntimeError("Native layer activation capture failed")
        return captured[0]

    train,test=capture(TRAIN_PROMPTS),capture(TEST_PROMPTS)
    x=np.concatenate((train,test),axis=0)
    gate,up,down=[getattr(native,k+"_proj").weight.detach().float().cpu().numpy()
                  for k in ("gate","up","down")]
    if len(train)<80 or len(test)<20:
        raise RuntimeError(f"Insufficient calibration activation rows: {len(train)}/{len(test)}")
    destination=Path(destination)
    repo=Path(__file__).resolve().parents[1]
    if repo==destination.resolve() or repo in destination.resolve().parents:
        raise ValueError("Real weight/activation artifact must be outside public project")
    if destination.exists():
        raise FileExistsError("Refusing to overwrite real activation artifact")
    np.savez(destination,x=x,gate=gate,up=up,down=down,
             train_count=np.array(len(train)),train_idx=np.arange(len(train)),
             test_idx=np.arange(len(train),len(x)))
    return {"layer":layer,"train_rows":len(train),"heldout_rows":len(test),
            "hidden_width":x.shape[1],"source":"benign fixed synthetic RU/EN prompts",
            "prompt_split":True,"file":str(destination)}


def timing(model,ids,repeats):
    # This measures two forward calls + copy of logits to CPU. Do not equate
    # it with a GPU target, user-perceived latency, end-to-end voice or throughput.
    samples=[]
    for _ in range(repeats):
        start=time.perf_counter()
        runtime.probe_logits(model,[ids])
        samples.append((time.perf_counter()-start)*1000)
    return {"operation":"one short prefill plus one cached decode (including CPU logits copy)",
            "samples_ms":samples,"p50_ms":statistics.median(samples),
            "samples":repeats}


def ffns(model):
    return [module for _,module in runtime.text_layers(model).values()]


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",required=True)
    p.add_argument("--revision",default=None)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--activations",type=Path,default=None)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--device",choices=["cpu"],default="cpu")
    a=p.parse_args()
    if a.repeats<1 or a.threads<1:
        raise ValueError("Positive repeats/threads are required")

    import torch
    from transformers import AutoTokenizer
    torch.manual_seed(2026)
    torch.set_num_threads(a.threads)
    model,info=runtime.load_runtime(a.model,device=a.device,dtype="float32")
    tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True,trust_remote_code=False)
    prompts=["Hi Lumi. What time is it?","Люми, открой калькулятор."]
    ids=[tok(x,add_special_tokens=False)["input_ids"] for x in prompts]
    report={"source": "Qwen/Qwen3.5-0.8B (local official checkpoint)",
            "source_revision":a.revision,"runtime":"PyTorch/Transformers eager native CPU fallback",
            "torch":torch.__version__,"device":a.device,"dtype":"float32",
            "platform":platform.platform(),"threads":a.threads,
            "prompts":prompts,"grouping":{"groups":8,"copies":2,"experts":16,
            "active_at_parity":8,"group_width":448},
            "limitations":["No GPU Flash kernel, training, quantization or voice pipeline measurement",
               "Timing is a CPU micro-run, not production latency or throughput",
               "Fixed input numerical parity is not task quality","Reduced group count is experimental and non-preserving"]}
    if a.activations:
        report["activation_fixture"]=extract_activations(model,tok,11,a.activations)
        print("ACTIVATIONS",json.dumps(report["activation_fixture"],ensure_ascii=False),flush=True)
    baseline=runtime.probe_logits(model,ids)
    base_params=runtime._parameter_count(model)
    report["baseline"]={"loaded_parameter_count":base_params,"timing":timing(model,ids[0],a.repeats)}
    print("BASELINE",json.dumps(report["baseline"]),flush=True)
    layers=runtime.text_layers(model)
    # Pilot 12: native full attention + first linear mixer of each block.
    pilot=[0,3,4,7,8,11,12,15,16,19,20,23]
    # Retain only originals for edges restored after pilot; no full model copy.
    dense_edges={i:layers[i][1].mlp for i in (0,23)}
    runtime.convert_runtime_model(model,pilot,groups=8,copies=2)
    result=runtime.compare_logits(baseline,runtime.probe_logits(model,ids))
    report["pilot_12"]={**result,"converted_layers":pilot,
         "loaded_parameter_count":runtime._parameter_count(model),
         "added_params":runtime._parameter_count(model)-base_params,
         "timing":timing(model,ids[0],a.repeats)}
    print("PILOT",json.dumps(report["pilot_12"]),flush=True)
    if not result["passed"]:
        a.report.write_text(json.dumps(report,indent=2,ensure_ascii=False))
        raise SystemExit("Pilot parity gate failed")
    # Final 22: preserve first and last dense, patch all 1..22.
    for i,dense in dense_edges.items():
        layers[i][1].mlp=dense
    dense_edges.clear()
    gc.collect()
    final=list(range(1,23))
    runtime.convert_runtime_model(model,[i for i in final if i not in pilot],groups=8,copies=2)
    result=runtime.compare_logits(baseline,runtime.probe_logits(model,ids))
    report["final_22"]={**result,"converted_layers":final,
         "loaded_parameter_count":runtime._parameter_count(model),
         "added_params":runtime._parameter_count(model)-base_params,
         "timing":timing(model,ids[0],a.repeats)}
    print("FINAL",json.dumps(report["final_22"]),flush=True)
    if not result["passed"]:
        a.report.write_text(json.dumps(report,indent=2,ensure_ascii=False))
        raise SystemExit("Final parity gate failed")
    a.report.write_text(json.dumps(report,indent=2,ensure_ascii=False))
    for k in (6,4):
        for i in final:
            layers[i][1].mlp.active_groups=k
        output=runtime.probe_logits(model,ids)
        result=runtime.compare_logits(baseline,output)
        report[f"experimental_drop_to_{k}"]={**result,
            "selection":"uncalibrated zero router ties -> deterministic earliest groups",
            "active_groups":k,"timing":timing(model,ids[0],a.repeats)}
        print("DROP",k,json.dumps(report[f"experimental_drop_to_{k}"]),flush=True)
        a.report.write_text(json.dumps(report,indent=2,ensure_ascii=False))
    for i in final:
        layers[i][1].mlp.active_groups=8
    # Ensure later active-group experiments did not mutate weights.
    report["restored_8"] = runtime.compare_logits(baseline,runtime.probe_logits(model,ids))
    a.report.write_text(json.dumps(report,indent=2,ensure_ascii=False))


if __name__=="__main__":
    main()
