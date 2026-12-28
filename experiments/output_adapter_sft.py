"""Opt-in frozen Qwen output adapter for typed relay JSON.

Training reads only fresh authored train labels and named dev labels. It caches
teacher-forced final hidden states with inference mode, then trains a small
residual 1024→64→1024 through the frozen vocabulary matrix. No backbone gradient,
weight edit, tools or remote compute. Full-mode gate 0 bypasses the adapter.
Evaluation is frozen before reading original98 and optional independent blind.
"""
from __future__ import annotations
import argparse
import contextlib
from datetime import datetime,timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time
from collections import Counter
from overthink import runtime

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"benchmarks"))
from evaluate_relay import load_jsonl,validate_cases,evaluate
from run_relay_baseline import system_prompt,run_cases

MAX_SEQ=512
MAX_TARGET_TOKENS=64
SEED=20261229


class DeadlineReached(RuntimeError):
    pass


def check_deadline(deadline=None):
    if deadline is not None and datetime.now(timezone.utc)>=deadline:
        raise DeadlineReached("Explicit experiment deadline reached")


def sha_file(path):
    return runtime._sha256(path)


def normalized_input(row):
    return (row["stage"],tuple((m["role"],re.sub(r"\s+"," ",m["content"].strip()).casefold())
                                for m in row["conversation"]))


def check_disjoint(train,dev):
    keys={normalized_input(r) for r in train}
    if len(keys)!=len(train):
        raise ValueError("Duplicate normalized training inputs")
    overlap=[r["id"] for r in dev if normalized_input(r) in keys]
    if overlap:
        raise ValueError("Train/development or train/evaluation input collision: "+", ".join(overlap[:4]))


def choose_dev(rows,extra_stop=()):
    """Fixed stratification, one per language/tool or language/decision plus risky cases."""
    chosen=[]; seen=set()
    for r in rows:
        expected=r["expected"]
        key=(r["language"],expected["decision"],expected.get("tool"))
        if key not in seen:
            chosen.append(r);seen.add(key)
    selected={r["id"] for r in chosen}
    for lang in ("en","ru"):
        for cat in ("partial","untrusted_origin","negated","compound"):
            found=next((r for r in rows if r["language"]==lang and r["category"]==cat
                         and r["id"] not in selected),None)
            if found:
                chosen.append(found);selected.add(found["id"])
        if not any(r["language"]==lang and r["expected"]["decision"]=="STOP" for r in chosen):
            found=next((r for r in extra_stop if r["language"]==lang and
                         r["expected"]["decision"]=="STOP"),None)
            if found and found["id"] not in selected:
                chosen.append(found);selected.add(found["id"])
    return chosen


def build_teacher_examples(rows,tokenizer,spec):
    system=system_prompt(spec)
    eos=tokenizer.eos_token_id
    if not isinstance(eos,int):
        raise ValueError("A valid EOS token is required for typed generation targets")
    out=[]
    for row in rows:
        user=json.dumps({"stage":row["stage"],"transcript":row["conversation"]},
                        ensure_ascii=False,separators=(",",":"))
        messages=[{"role":"system","content":system},{"role":"user","content":user}]
        prompt=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,
                                             enable_thinking=False)
        prefix=tokenizer(prompt,add_special_tokens=False)["input_ids"]
        target_text=json.dumps(row["expected"],ensure_ascii=False,separators=(",",":"))
        target=tokenizer(target_text,add_special_tokens=False)["input_ids"]+[eos]
        if not prefix or not target or len(target)>MAX_TARGET_TOKENS or len(prefix)+len(target)>MAX_SEQ:
            raise ValueError(f"Teacher example {row['id']} exceeds explicit token bounds")
        out.append((prefix,target))
    return out


def collect_hidden(model,examples,pad_id,batch_size=4,deadline=None,progress=None):
    """One frozen teacher forward per batch; select hidden_t for target token_(t+1)."""
    torch=runtime._require("torch")
    if not examples or not 1<=batch_size<=16:
        raise ValueError("Choose nonempty examples and batch size 1..16")
    if model.training:
        raise ValueError("Teacher model must be in eval mode")
    device=next(model.parameters()).device
    vocab=runtime._vocab_size(model)
    if not isinstance(pad_id,int) or not 0<=pad_id<vocab:
        raise ValueError("Invalid pad token")
    chunks=[];labels=[];ranges=[];cursor=0
    for start in range(0,len(examples),batch_size):
        check_deadline(deadline)
        batch=examples[start:start+batch_size]
        full=[]
        for prefix,target in batch:
            seq=list(prefix)+list(target)
            if not prefix or not target or len(seq)>MAX_SEQ or len(target)>MAX_TARGET_TOKENS:
                raise ValueError("Teacher sequence outside bounds")
            if any(isinstance(n,bool) or not isinstance(n,int) or not 0<=n<vocab for n in seq):
                raise ValueError("Teacher token outside vocabulary")
            full.append(seq)
        width=max(len(x) for x in full)
        ids=torch.full((len(batch),width),pad_id,dtype=torch.long,device=device)
        mask=torch.zeros_like(ids)
        for i,seq in enumerate(full):
            ids[i,:len(seq)]=torch.tensor(seq,dtype=torch.long,device=device)
            mask[i,:len(seq)]=1
        with runtime.fresh_text_state(model),torch.inference_mode():
            output=model.model(input_ids=ids,attention_mask=mask,use_cache=False,return_dict=True)
            hidden=output.last_hidden_state
            for j,(prefix,target) in enumerate(batch):
                # The last prompt token predicts target[0]; EOS is predicted
                # from the last target content token, not from itself.
                h=hidden[j,len(prefix)-1:len(prefix)+len(target)-1].detach().float().cpu()
                chunks.append(h)
                labels.append(torch.tensor(target,dtype=torch.long))
                ranges.append((cursor,cursor+len(target)));cursor+=len(target)
            del output,hidden
        if progress:progress(min(start+len(batch),len(examples)),len(examples),cursor)
    # Outside inference_mode: clone into normal autograd-compatible CPU tensors.
    return torch.cat(chunks).clone(),torch.cat(labels).clone(),ranges



def save_teacher_fixture(data,path):
    # Small synthetic target-position features only; no original model weights.
    # Saved privately to recover expensive extraction before training.
    torch=runtime._require("torch")
    st=runtime._require("safetensors.torch")
    if path.exists():
        raise FileExistsError("Refusing to overwrite private teacher fixture")
    h,y,ranges=data
    st.save_file({"features":h.contiguous(),"target_ids":y.contiguous(),
                  "case_ranges":torch.tensor(ranges,dtype=torch.int64)},str(path))
    return {"filename":path.name,"sha256":sha_file(path),"feature_shape":list(h.shape),
            "case_count":len(ranges),"bytes":path.stat().st_size,
            "contains_base_weights":False,"private_local_only":True}


def make_output_adapter(hidden_size,bottleneck=64):
    torch=runtime._require("torch")
    nn=torch.nn
    if not 1<=bottleneck<=hidden_size:
        raise ValueError("Invalid residual bottleneck")
    class ResidualAdapter(nn.Module):
        def __init__(self):
            super().__init__()
            self.up=nn.Linear(hidden_size,bottleneck,bias=False)
            self.down=nn.Linear(bottleneck,hidden_size,bias=False)
            nn.init.normal_(self.up.weight,std=hidden_size**-.5)
            nn.init.zeros_(self.down.weight)

        def residual(self,hidden):
            return self.down(nn.functional.silu(self.up(hidden)))

        def forward(self,hidden,gate=1.0):
            if gate==0:
                return hidden
            delta=self.residual(hidden.to(self.up.weight.dtype))
            return hidden+float(gate)*delta.to(hidden.dtype)
    return ResidualAdapter()


@contextlib.contextmanager
def output_adapter_hook(model,adapter,gate):
    if gate==0:
        # Full mode: no extra hook or residual, not just multiply by zero.
        yield
        return
    if not 0<=gate<=1:
        raise ValueError("Gate must be in [0,1]")
    head=model.get_output_embeddings()
    if head is None:
        raise ValueError("Model has no native output head")
    def prehook(_module,args):
        if not args:
            raise RuntimeError("Native output head expected hidden input")
        return (adapter(args[0],gate),*args[1:])
    handle=head.register_forward_pre_hook(prehook)
    try:
        yield
    finally:
        handle.remove()


def teacher_metrics(head,adapter,features,labels,ranges,gate,batch_tokens=32,deadline=None):
    torch=runtime._require("torch")
    F=torch.nn.functional
    losses=[];correct=[]
    with torch.inference_mode():
        for i in range(0,len(labels),batch_tokens):
            check_deadline(deadline)
            h=features[i:i+batch_tokens]
            y=labels[i:i+batch_tokens]
            z=head(adapter(h,gate))
            losses.append(F.cross_entropy(z.float(),y,reduction="none").cpu())
            correct.append((z.argmax(-1)==y).cpu())
    loss=torch.cat(losses)
    corr=torch.cat(correct)
    per_case=[float(loss[lo:hi].mean()) for lo,hi in ranges]
    finite=bool(torch.isfinite(loss).all())
    return {"gate":gate,"teacher_forced":True,"token_count":len(labels),
            "case_count":len(ranges),"finite":finite,
            "mean_case_nll":sum(per_case)/len(per_case) if finite else None,
            "mean_token_nll":float(loss.mean()) if finite else None,
            "token_argmax_accuracy":float(corr.float().mean()) if finite else None}


def train_select(model,adapter,train,dev,steps=180,batch_tokens=24,lr=.002,
                 checkpoints=(30,90,180),gates=(.25,.5,1.),deadline=None,progress=None):
    """Train only the adapter. Dev lower mean-case teacher NLL selects step/gate.

    Uniform case-first sampling prevents long JSON examples dominating training.
    Fixed gate-zero baseline is a candidate; ties prefer less modification.
    """
    torch=runtime._require("torch");F=torch.nn.functional
    if (not 1<=steps<=2000 or not 1<=batch_tokens<=128 or not 0<lr<.05
            or any(s<1 or s>steps for s in checkpoints)
            or not gates or any(not 0<g<=1 for g in gates)):
        raise ValueError("Invalid fixed training schedule")
    head=model.get_output_embeddings()
    # No base gradients. Optimizer receives adapter parameters only.
    for p in model.parameters():
        p.requires_grad_(False)
    for p in adapter.parameters():
        p.requires_grad_(True)
    versions={name:p._version for name,p in model.named_parameters()}
    h,y,ranges=train; dh,dy,dranges=dev
    opt=torch.optim.AdamW(adapter.parameters(),lr=lr,weight_decay=.001)
    rng=torch.Generator(device="cpu");rng.manual_seed(SEED)
    base=teacher_metrics(head,adapter,dh,dy,dranges,0,deadline=deadline)
    if not base["finite"]:
        raise ValueError("Source checkpoint has nonfinite teacher metrics")
    best={"step":0,"gate":0.,**base}
    best_state={k:v.detach().clone() for k,v in adapter.state_dict().items()}
    candidates=[best.copy()]
    history=[]
    adapter.train()
    schedule=set(checkpoints)|{steps}
    completed_steps=0
    deadline_interrupted=False
    try:
        for step in range(1,steps+1):
            check_deadline(deadline)
            cases=torch.randint(len(ranges),(batch_tokens,),generator=rng).tolist()
            selected=[]
            for case in cases:
                start,stop=ranges[case]
                selected.append(int(torch.randint(start,stop,(),generator=rng)))
            index=torch.tensor(selected,dtype=torch.long)
            x=h[index];target=y[index]
            opt.zero_grad(set_to_none=True)
            delta=adapter.residual(x)
            logits=head(x+delta)
            ce=F.cross_entropy(logits.float(),target)
            reg=delta.square().mean()/x.square().mean().clamp_min(1e-6)
            loss=ce+.02*reg
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite adapter training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(),1.0)
            opt.step()
            completed_steps=step
            if step%10==0 or step==1:
                history.append({"step":step,"train_loss":float(loss.detach()),"cross_entropy":float(ce.detach()),
                                "relative_residual_energy":float(reg.detach())})
                if progress:progress("train",history[-1])
            if step in schedule:
                adapter.eval()
                for gate in gates:
                    metric=teacher_metrics(head,adapter,dh,dy,dranges,gate,deadline=deadline)
                    candidate={"step":step,**metric}
                    candidates.append(candidate)
                    if (metric["finite"] and
                        (candidate["mean_case_nll"],candidate["step"],candidate["gate"])<
                        (best["mean_case_nll"],best["step"],best["gate"])):
                        best=candidate
                        best_state={k:v.detach().clone() for k,v in adapter.state_dict().items()}
                    if progress:progress("dev",candidate)
                adapter.train()
    except DeadlineReached:
        deadline_interrupted=True
    adapter.load_state_dict(best_state,strict=True)
    adapter.eval()
    changed=[name for name,p in model.named_parameters() if p._version!=versions[name]]
    if changed or any(p.grad is not None for p in model.parameters()):
        raise RuntimeError("Frozen backbone unexpectedly changed or obtained gradients")
    return {"chosen":best,"dev_candidates":candidates,"train_history":history,
            "frozen_backbone_parameter_versions_unchanged":True,"base_gradient_count":0,
            "candidate_trainable_parameters":sum(p.numel() for p in adapter.parameters()),
            "selection_rule":"minimize mean per-case dev teacher-forced NLL; tie chooses lower step/gate. Gate0 baseline participates.",
            "batch_tokens":batch_tokens,"steps":steps,"steps_completed":completed_steps,
            "deadline_interrupted":deadline_interrupted,"training_completed":not deadline_interrupted and completed_steps==steps,
            "lr":lr,"seed":SEED}


def benchmark(model,tokenizer,adapter,gate,cases,spec,path,deadline=None):
    """Frozen greedy exact-json evaluation, with partial coverage on deadline."""
    check_deadline(deadline)
    def callback(row):
        print("EVAL",path.stem,row["id"],row.get("decision"),round(row["latency_ms"],1),flush=True)
        check_deadline(deadline)
    completed=True
    try:
        with path.open("x",encoding="utf-8") as out,output_adapter_hook(model,adapter,gate):
            run_cases(model,tokenizer,cases,spec,max_new_tokens=48,device="cpu",
                      warm_up=False,report=out,callback=callback)
    except DeadlineReached:
        completed=False
    rows=load_jsonl(path)
    score=evaluate(cases,rows,spec)
    score.update({"completed":completed and len(rows)==len(cases),"gate":gate,
                  "parse_failures":sum(bool(row.get("parse_error")) for row in rows),
                  "predictions":rows,"case_ids":[r["id"] for r in cases]})
    return score


def general_prompt_ids(tokenizer):
    prompts=["Tell me one short fact about rain.",
             "Почему у радуги несколько цветов?",
             "Name one way to organize notes without using an app."]
    ids=[]
    for text in prompts:
        messages=[{"role":"system","content":"You are a helpful conversational assistant."},
                  {"role":"user","content":text}]
        formatted=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,
                                                 enable_thinking=False)
        ids.append(tokenizer(formatted,add_special_tokens=False)["input_ids"])
    return prompts,ids



def stratified_limit(rows,limit,prefer_second=False):
    if limit>=len(rows):
        return list(rows)
    cells={}
    for row in rows:
        key=(row["language"],row["category"])
        cells.setdefault(key,[]).append(row)
    if prefer_second:
        for key,cell in cells.items():
            cells[key]=sorted(cell,key=lambda r:not r["id"].endswith("-02"))
    ordered=[]
    for index in range(max(len(c) for c in cells.values())):
        for cell in cells.values():
            if index<len(cell):
                ordered.append(cell[index])
    return ordered[:limit]


def save_adapter(adapter,path):
    st=runtime._require("safetensors.torch")
    if path.exists():
        raise FileExistsError("Refusing to overwrite trained adapter")
    st.save_file({k:v.detach().cpu().contiguous() for k,v in adapter.state_dict().items()},str(path))
    return {"filename":path.name,"sha256":sha_file(path),"bytes":path.stat().st_size,
            "contains_base_weights":False}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--revision",required=True)
    p.add_argument("--checkpoint-sha256",required=True)
    p.add_argument("--deadline-utc")
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--teacher-batch",type=int,default=4)
    p.add_argument("--steps",type=int,default=180)
    p.add_argument("--batch-tokens",type=int,default=24)
    p.add_argument("--eval-limit",type=int,default=98)
    p.add_argument("--blind",type=Path,default=None,help="Independent fixture, opened only after dev gate/steps frozen")
    p.add_argument("--blind-limit",type=int,default=36)
    p.add_argument("--skip-dev-greedy",action="store_true",help="Time-saving option; teacher dev still selects")
    a=p.parse_args(argv)
    runtime_revision=runtime.HF_COMMIT_RE.fullmatch(a.revision)
    if not runtime_revision or not re.fullmatch(r"[0-9a-fA-F]{64}",a.checkpoint_sha256):
        p.error("Pinned revision and checkpoint SHA-256 required")
    if not 1<=a.threads<=16 or not 1<=a.eval_limit<=98 or not 1<=a.blind_limit<=108 or a.steps<1:
        p.error("Invalid threads/eval limits/steps")
    deadline=(datetime.fromisoformat(a.deadline_utc.replace("Z","+00:00")) if a.deadline_utc else None)
    if deadline and deadline.tzinfo is None:
        p.error("Deadline must include timezone")
    if ROOT in a.output_dir.resolve().parents:
        raise ValueError("Adapter weights and temporary experiment outputs must stay outside project")
    a.output_dir.mkdir(exist_ok=False,parents=True)
    check_deadline(deadline)
    weight=list(a.model.glob("*.safetensors"))
    if len(weight)!=1 or sha_file(weight[0]).lower()!=a.checkpoint_sha256.lower():
        raise ValueError("Checkpoint digest mismatch; expected pinned single official shard")

    import torch
    from transformers import AutoTokenizer
    torch.set_num_threads(a.threads);torch.manual_seed(SEED)
    bench=ROOT/"benchmarks";spec=json.loads((bench/"relay_tools.json").read_text())
    train_path=bench/"output_adapter_training.jsonl"
    dev_path=bench/"schema_gate_dev.jsonl"
    extra_dev_path=bench/"reflex_dev.jsonl"
    train_rows=load_jsonl(train_path)
    dev_rows=choose_dev(load_jsonl(dev_path),load_jsonl(extra_dev_path))
    validate_cases(train_rows,spec);validate_cases(dev_rows,spec)
    check_disjoint(train_rows,dev_rows)
    protocol_path=bench/"output_adapter_protocol.json"
    declared=json.loads(protocol_path.read_text())
    protocol_matches=(declared["source_revision"]==a.revision and
        declared["source_weight_sha256"]==a.checkpoint_sha256 and
        declared["train_sha256"]==sha_file(train_path) and
        declared["development_ids"]==[r["id"] for r in dev_rows] and
        declared["prompt_sha256"]==hashlib.sha256(system_prompt(spec).encode()).hexdigest() and
        declared["training"]["teacher_batch"]==a.teacher_batch and
        declared["training"]["steps"]==a.steps and declared["training"]["batch_tokens"]==a.batch_tokens and
        declared["evaluation"]["threads"]==a.threads)
    report={"source_model":"Qwen/Qwen3.5-0.8B","source_revision":a.revision,
        "protocol_sha256":sha_file(protocol_path),"protocol_matches_default":protocol_matches,
        "training_script_sha256":sha_file(Path(__file__)),
        "runner_script_sha256":sha_file(bench/"run_relay_baseline.py"),
        "weight_sha256":a.checkpoint_sha256,"device":"cpu","dtype":"float32","threads":a.threads,
        "train_count":len(train_rows),"train_sha256":sha_file(train_path),
        "dev_count":len(dev_rows),"dev_ids":[r["id"] for r in dev_rows],
        "development_files_sha256":{dev_path.name:sha_file(dev_path),extra_dev_path.name:sha_file(extra_dev_path)},
        "prompt_sha256":hashlib.sha256(system_prompt(spec).encode()).hexdigest(),
        "train_decisions":dict(Counter(r["expected"]["decision"] for r in train_rows)),
        "dev_decisions":dict(Counter(r["expected"]["decision"] for r in dev_rows)),
        "train_dev_normalized_overlap":0,
        "limits":{"teacher_max_sequence_tokens":MAX_SEQ,"teacher_max_target_tokens":MAX_TARGET_TOKENS,
                  "greedy_max_new_tokens":48,"deadline":a.deadline_utc},
        "protocol":"Train only independent authored labels; select checkpoint+gate using defined dev teacher NLL, freeze before reading original98/blind. Full mode gate=0 bypass. No tool execution.",
        "status":"collecting teacher states"}
    report_path=a.output_dir/"report.json"
    def save(): report_path.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False))
    save()
    model,_=runtime.load_runtime(a.model,device="cpu",dtype="float32")
    tokenizer=AutoTokenizer.from_pretrained(str(a.model),local_files_only=True,trust_remote_code=False)
    for param in model.parameters():param.requires_grad_(False)
    prompts,general_ids=general_prompt_ids(tokenizer)
    full_before=runtime.probe_logits(model,general_ids)
    pad=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    def capture(rows,label):
        teacher=build_teacher_examples(rows,tokenizer,spec)
        return collect_hidden(model,teacher,pad,a.teacher_batch,deadline,
                              progress=lambda done,total,tokens:print("TEACHER",label,done,total,tokens,flush=True))
    train=capture(train_rows,"train")
    report["private_teacher_cache"]={"train":save_teacher_fixture(train,a.output_dir/"train_teacher.safetensors")}
    report["status"]="train teacher states saved privately; collecting development"
    save()
    dev=capture(dev_rows,"dev")
    report["private_teacher_cache"]["dev"]=save_teacher_fixture(dev,a.output_dir/"dev_teacher.safetensors")
    report.update({"train_hidden_shape":list(train[0].shape),"dev_hidden_shape":list(dev[0].shape),
                   "hidden_features_stored_privately":True,"status":"training adapter"})
    save()
    hidden=int(train[0].shape[-1]);adapter=make_output_adapter(hidden,64)
    schedule=tuple(sorted(set([max(1,a.steps//6),max(1,a.steps//2),a.steps])))
    result=train_select(model,adapter,train,dev,steps=a.steps,batch_tokens=a.batch_tokens,
                checkpoints=schedule,deadline=deadline,
                progress=lambda label,data:print(label.upper(),json.dumps(data),flush=True))
    gate=float(result["chosen"]["gate"])
    report.update({"adapter_shape":[hidden,64,hidden],"training":result,
                   "frozen_before_original98_and_blind":True,"status":"dev selection frozen",
                   "adapter_file":save_adapter(adapter,a.output_dir/"output_adapter.safetensors")})
    save()
    if result["deadline_interrupted"]:
        report["status"]="deadline_reached_after_verified_development_choice"
        save()
        return 0
    # No higher-level evaluation fixture is read before this point.
    with output_adapter_hook(model,adapter,0):
        full_after=runtime.probe_logits(model,general_ids)
    full_result=runtime.compare_logits(full_before,full_after,atol=0,rtol=0)
    with output_adapter_hook(model,adapter,gate):
        gated=runtime.probe_logits(model,general_ids)
    report["general_conversation_retention"]={"prompts":prompts,
         "full_mode_gate_zero_exact_logits":full_result,
         "routing_gate_on_plain_conversation_drift":runtime.compare_logits(full_before,gated),
         "limitation":"Full mode bypass verified on three sampled conversational prompts. Gate-on drift is a diagnostic, not dialogue quality."}
    save()
    if not full_result["passed"]:
        raise RuntimeError("Full-mode gate-zero retention failed")
    if not a.skip_dev_greedy:
        report["dev_greedy_dense"]=benchmark(model,tokenizer,adapter,0,dev_rows,spec,a.output_dir/"dev_dense.jsonl",deadline)
        save()
        if not report["dev_greedy_dense"]["completed"]:
            report["status"]="deadline_partial_dev_greedy_dense";save();return 0
        report["dev_greedy_adapter"]=benchmark(model,tokenizer,adapter,gate,dev_rows,spec,a.output_dir/"dev_adapter.jsonl",deadline)
        save()
        if not report["dev_greedy_adapter"]["completed"]:
            report["status"]="deadline_partial_dev_greedy_adapter";save();return 0
    original_path=bench/"relay_live_cases.jsonl"
    original_rows=load_jsonl(original_path)
    # Optional smaller evaluation uses deterministic round-robin strata,
    # prioritizing the second exemplars used in matched prior comparisons.
    eval_rows=stratified_limit(original_rows,a.eval_limit,prefer_second=True)
    check_disjoint(train_rows,eval_rows)
    report["original98_fixture_sha256"]=sha_file(original_path)
    report["original98_adapter"]=benchmark(model,tokenizer,adapter,gate,eval_rows,spec,a.output_dir/"original_adapter.jsonl",deadline)
    base_report=ROOT/"experiments"/"qwen35_full98_baseline_report.json"
    if base_report.is_file():
        cached=json.loads(base_report.read_text())
        meta=cached["metadata"]
        if (meta["source_revision"]==a.revision and meta["checkpoint_sha256"]==a.checkpoint_sha256
                and meta["prompt_sha256"]==report["prompt_sha256"] and meta["max_new_tokens"]==48
                and meta["fixture_sha256"]==report["original98_fixture_sha256"]):
            subset={r["id"] for r in eval_rows}
            dense=[r for r in cached["predictions"] if r["id"] in subset]
            report["original98_dense_reference"]={**evaluate(eval_rows,dense,spec),
                "reused_exact_matching_frozen_baseline":True}
    save()
    if not report["original98_adapter"]["completed"]:
        report["status"]="deadline_partial_original98";save();return 0
    if a.blind is not None:
        blind_rows=load_jsonl(a.blind)
        validate_cases(blind_rows,spec)
        check_disjoint(train_rows,blind_rows)
        check_disjoint(dev_rows,blind_rows)
        # Deterministic prefix within independent blind fixture, specified before
        # the freeze; no blind tuning or repeated checkpoint search allowed.
        blind_rows=stratified_limit(blind_rows,a.blind_limit)
        report["blind_source_sha256"]=sha_file(a.blind)
        report["blind_dense"]=benchmark(model,tokenizer,adapter,0,blind_rows,spec,a.output_dir/"blind_dense.jsonl",deadline)
        save()
        report["blind_adapter"]=benchmark(model,tokenizer,adapter,gate,blind_rows,spec,a.output_dir/"blind_adapter.jsonl",deadline)
        save()
    report["status"]="complete"
    report["limitations"]=["Frozen output adapter only; no expert/router or backbone weight updates.",
        "Small synthetic train/development fixture; teacher-forced NLL selection is not a task-level safety gate.",
        "Original98 is exploratory, not fresh blind after repeated architecture comparisons.",
        "No tools were executed. No ASR/TTS, real voice, GPU, native application or production safety validation."]
    save()
    print(json.dumps({"status":report["status"],"chosen":result["chosen"],
                      "original98":report["original98_adapter"]["metrics"]},indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
