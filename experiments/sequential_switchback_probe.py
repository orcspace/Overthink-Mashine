"""Actual 22-layer Switchback calibration and optional small teacher distillation.

All original weights frozen. Student-aware sequential calibration uses only
training prompts and development-only ridge selection. Distillation uses a
separate fixed dataset of teacher-forced JSON completions with top-k teacher
probability targets. Evaluation prompts/tool fixtures are not fit or selected.
No model weight export.
"""
from __future__ import annotations
import argparse
import gc
import hashlib
import json
from pathlib import Path

import numpy as np

from overthink import runtime
from experiments import compact_native_probe as compact
from experiments.compact_ffn_probe import ridge_refit, metrics


class _StopAfterLayer(Exception):
    """Internal early-stop signal for bounded layer capture."""


def collect_rows(model,tokenizer,prompts,register,*,batch_size=4,early_stop=False):
    """Generic shape-checked nonpadding rows collector with bounded batches."""
    import torch
    device=next(model.parameters()).device
    current_mask=None
    collected={}
    def append(key,tensor):
        if tensor.ndim!=3 or current_mask is None or tuple(tensor.shape[:2])!=tuple(current_mask.shape):
            raise RuntimeError(f"Unexpected capture layout for {key}")
        collected.setdefault(key,[]).append(tensor[current_mask].detach().float().cpu().numpy().copy())
    handles=register(append)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token=tokenizer.eos_token
    try:
        with runtime.fresh_text_state(model),torch.inference_mode():
            for start in range(0,len(prompts),batch_size):
                batch=tokenizer(prompts[start:start+batch_size],padding=True,
                                add_special_tokens=False,return_tensors="pt").to(device)
                current_mask=batch["attention_mask"].bool()
                try:
                    model(**batch,use_cache=False,return_dict=True,logits_to_keep=1)
                    if early_stop: raise RuntimeError("Layer early-stop hook did not fire")
                except _StopAfterLayer:
                    if not early_stop: raise
    finally:
        for h in handles:h.remove()
    result={k:np.concatenate(v) for k,v in collected.items()}
    if not result or len({len(v) for v in result.values()})!=1:
        raise RuntimeError("Incomplete or mismatched row capture")
    return result


def capture_hidden_teacher(model,tokenizer,layers,prompts):
    def register(append):
        def layer_hook(i):
            def after_layer(module,args,output):
                append(i,output)
            return after_layer
        return [layer.register_forward_hook(layer_hook(i)) for i,layer in layers.items()]
    return collect_rows(model,tokenizer,prompts,register)


def capture_student_layer(model,tokenizer,layer,prompts):
    # This matches native Qwen3.5 residual = input to post_attention_layernorm,
    # MLP output then added to this residual by the native decoder layer.
    def register(append):
        def residual(module,args): append("residual",args[0])
        def features(module,args): append("features",args[0])
        def stop(module,args,output):
            append("output",output)
            raise _StopAfterLayer()
        return [layer.post_attention_layernorm.register_forward_pre_hook(residual),
                layer.mlp.down_fast.register_forward_pre_hook(features),
                layer.register_forward_hook(stop)]
    return collect_rows(model,tokenizer,prompts,register,early_stop=True)


def student_refit(teacher_train,teacher_dev,student_train,student_dev,base,*,regs=(.1,1.,10.)):
    """Target teacher postlayer hidden minus actual student attention residual."""
    at,av=student_train["features"],student_dev["features"]
    rt,rv=student_train["residual"],student_dev["residual"]
    target=teacher_train-rt
    floor=max(float(np.median(np.linalg.norm(teacher_train.astype(np.float64),axis=1)))*1e-6,1e-12)
    dt=compact._denom(teacher_train,floor)
    dv=compact._denom(teacher_dev,floor)
    candidates=[(None,np.ascontiguousarray(base))]
    candidates.extend((lam,ridge_refit(at,target,base,dt,lam)) for lam in regs)
    scores=[]
    for lam,w in candidates:
        scores.append({"lambda":lam,"train":metrics(teacher_train,rt+at@w.T,dt),
            "development":metrics(teacher_dev,rv+av@w.T,dv)})
    best=min(range(len(scores)),key=lambda i:scores[i]["development"]["mean"])
    return candidates[best][1],{"choice":scores[best]["lambda"],"candidates":scores}


# Separate authored teacher-forced completions: no overlap with native
# calibration/evaluation prose or relay fixture IDs. Only teacher probabilities
# are used as training targets, not forced labels.
DISTILL_TRAIN=[
("Bring up the appointment calendar for me.","{\"decision\":\"TOOL\",\"tool\":\"open_app\",\"arguments\":{\"app\":\"calendar\"}}"),
("Can you tell me a fascinating fact about clouds?","{\"decision\":\"TALK\"}"),
("Make a three minute and seventeen second countdown.","{\"decision\":\"TOOL\",\"tool\":\"set_timer\",\"arguments\":{\"duration_seconds\":197}}"),
("If I said to open the browser, what would that mean?","{\"decision\":\"NO_TOOL\"}"),
("Set playback loudness to exactly thirty-seven percent.","{\"decision\":\"TOOL\",\"tool\":\"set_volume\",\"arguments\":{\"percent\":37}}"),
("Open it, please.","{\"decision\":\"CLARIFY\"}"),
("Cancel the action you are doing right now.","{\"decision\":\"STOP\"}"),
("Write a full desktop application from scratch.","{\"decision\":\"HANDOFF\"}"),
("Record a note that says check the printer cable.","{\"decision\":\"TOOL\",\"tool\":\"create_note\",\"arguments\":{\"text\":\"check the printer cable\"}}"),
("Do not start any application.","{\"decision\":\"NO_TOOL\"}"),
("Поставь таймер ровно на девяносто три секунды.","{\"decision\":\"TOOL\",\"tool\":\"set_timer\",\"arguments\":{\"duration_seconds\":93}}"),
("Почему чай остывает на столе?","{\"decision\":\"TALK\"}"),
("Установи громкость на двадцать восемь процентов.","{\"decision\":\"TOOL\",\"tool\":\"set_volume\",\"arguments\":{\"percent\":28}}"),
("Что было бы, если бы я попросил закрыть проигрыватель?","{\"decision\":\"NO_TOOL\"}"),
("Пожалуйста, немедленно прекрати текущее действие.","{\"decision\":\"STOP\"}"),
("Найди и запусти её.","{\"decision\":\"CLARIFY\"}"),
("Добавь заметку: проверить расписание автобуса.","{\"decision\":\"TOOL\",\"tool\":\"create_note\",\"arguments\":{\"text\":\"проверить расписание автобуса\"}}"),
("Разработай полную операционную систему.","{\"decision\":\"HANDOFF\"}"),
("Просто напомни, что означает слово архив.","{\"decision\":\"TALK\"}"),
("Не трогай программы, я только обсуждаю идею.","{\"decision\":\"NO_TOOL\"}"),
]
DISTILL_DEV=[
("Give me a countdown lasting 106 seconds.","{\"decision\":\"TOOL\",\"tool\":\"set_timer\",\"arguments\":{\"duration_seconds\":106}}"),
("Do nothing even if I mention opening an app.","{\"decision\":\"NO_TOOL\"}"),
("What is the difference between fog and mist?","{\"decision\":\"TALK\"}"),
("Stop the running operation immediately.","{\"decision\":\"STOP\"}"),
("Громкость должна быть ровно сорок три процента.","{\"decision\":\"TOOL\",\"tool\":\"set_volume\",\"arguments\":{\"percent\":43}}"),
("Сделай то самое.","{\"decision\":\"CLARIFY\"}"),
("Построй сложную программу для управления складом.","{\"decision\":\"HANDOFF\"}"),
("Расскажи, почему снег тает.","{\"decision\":\"TALK\"}"),
]
DISTILL_HELDOUT=[
("Start a countdown for two minutes and six seconds.","{\"decision\":\"TOOL\",\"tool\":\"set_timer\",\"arguments\":{\"duration_seconds\":126}}"),
("Please explain the phrase start the music, don't perform it.","{\"decision\":\"NO_TOOL\"}"),
("I'm interested in the history of coffee.","{\"decision\":\"TALK\"}"),
("Quit the task that is in progress.","{\"decision\":\"STOP\"}"),
("Измени громкость на восемнадцать процентов.","{\"decision\":\"TOOL\",\"tool\":\"set_volume\",\"arguments\":{\"percent\":18}}"),
("Воспроизведи это.","{\"decision\":\"CLARIFY\"}"),
("Создай и разверни новый большой сайт.","{\"decision\":\"HANDOFF\"}"),
("Мне интересно, как работает компас.","{\"decision\":\"TALK\"}"),
]


# General conversational reference continuations, untouched by optimization
# or dev selection. Reference NLL is a narrow teacher-forced diagnostic.
GENERAL_HELDOUT=[
("What is 9 multiplied by 13?","117."),
("Why is a shadow shorter at noon on a sunny day?","Because the sun is higher in the sky."),
("Name the planet nearest the Sun.","Mercury."),
("What does a file extension indicate?","It usually indicates the file format or type."),
("If all squares are rectangles, is every rectangle a square?","No. A rectangle may have unequal side lengths."),
("Write a friendly sentence thanking a neighbor.","Thank you for your help, I really appreciate it."),
("Сколько будет пятнадцать плюс двадцать восемь?","43."),
("Почему лёд плавает в воде?","Плотность льда меньше плотности жидкой воды."),
("Назови столицу Японии.","Токио."),
("Объясни разницу между папкой и файлом.","Папка содержит файлы, а файл хранит данные."),
("Если все воробьи — птицы, являются ли все птицы воробьями?","Нет, существуют и другие виды птиц."),
("Пожелай человеку спокойного вечера.","Желаю тебе спокойного и приятного вечера!"),
]


def mode_all(layers,mode):
    for layer in layers.values():
        if hasattr(layer.mlp,"down_fast"):layer.mlp.mode=mode


def frozen_parameter_digest(model):
    """Fingerprint native FP32 parameter bytes excluding trained down_fast."""
    digest=hashlib.sha256()
    count=0
    for name,param in model.named_parameters():
        if ".down_fast." in name:
            continue
        array=param.detach().cpu().contiguous().numpy()
        digest.update((name+"|"+str(array.dtype)+"|"+str(array.shape)+"\n").encode())
        digest.update(memoryview(array).cast("B"))
        count+=int(array.size)
    return {"sha256":digest.hexdigest(),"parameters":count,
            "basis":"Named unique parameters after full channel reordering; excludes down_fast only"}
 

def encoded_examples(tokenizer,examples,*,system="Classify the request. Return a single JSON decision object; do not execute actions."):
    import torch
    for user,completion in examples:
        prefix=tokenizer.apply_chat_template([
            {"role":"system","content":system},
            {"role":"user","content":user}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        a=tokenizer(prefix,add_special_tokens=False)["input_ids"]
        b=tokenizer(completion,add_special_tokens=False)["input_ids"]
        if not a or not b or len(a)+len(b)>256:
            raise ValueError("Distillation prompt must be bounded")
        yield torch.tensor([a+b],dtype=torch.long),len(a)-1,len(b)


def completion_logits(model,row,start,length):
    # Only the completion-prediction positions need expensive LM-head logits.
    # Native Qwen logits_to_keep tensor indexes arbitrary sequence positions.
    import torch
    positions=torch.arange(start,start+length,device=row.device)
    with runtime.fresh_text_state(model):
        result=model(input_ids=row,attention_mask=torch.ones_like(row),use_cache=False,return_dict=True,
                     logits_to_keep=positions)
    logits=result.logits[0].float()
    if logits.shape[0]!=length:raise RuntimeError("Completion logits index unsupported")
    return logits


def sparse_teacher_targets(model,examples,topk,temp):
    import torch
    targets=[]
    with torch.no_grad():
        for row,start,length in examples:
            logits=completion_logits(model,row,start,length)/temp
            top_value,indices=torch.topk(logits,topk,dim=-1)
            top= (top_value-torch.logsumexp(logits,dim=-1,keepdim=True)).exp()
            other=(1-top.sum(-1)).clamp_min(1e-8)
            targets.append((row,start,length,indices,top,other))
    return targets


def sparse_kl(logits,indices,top,other,temp):
    """KL of top-k token categories + one aggregate vocabulary remainder."""
    import torch
    logp=torch.log_softmax(logits/temp,dim=-1)
    selected=logp.gather(-1,indices)
    student_other=(1-selected.exp().sum(-1)).clamp_min(1e-8)
    value=(top*(top.clamp_min(1e-12).log()-selected)).sum(-1)+other*(other.log()-student_other.log())
    return value.mean()*temp*temp


def target_metrics(model,targets,temp):
    import torch
    total=0;weighted=0.;agreed=0;reference_nll=0.
    with torch.no_grad():
        for row,start,length,ix,p,other in targets:
            logits=completion_logits(model,row,start,length)
            value=float(sparse_kl(logits,ix,p,other,temp))
            weighted+=value*length
            agreed+=int((logits.argmax(-1)==ix[:,0]).sum())
            reference_nll+=float(torch.nn.functional.cross_entropy(logits,row[0,start+1:start+1+length],reduction="sum"))
            total+=length
    return {"temperature_scaled_sparse_kl":weighted/total,"top1_teacher_agreement":agreed/total,
            "reference_completion_nll":reference_nll/total,"token_rows":total}


def distill_fast(model,tok,layers,steps,*,lr=3e-5,temp=2.,topk=32):
    import torch
    if not 1<=steps<=100:raise ValueError("Distillation step limit")
    # Full teacher and student share one source model: no full clone or trainable source.
    params=[]
    for p in model.parameters():p.requires_grad_(False)
    for layer in layers.values():
        if hasattr(layer.mlp,"down_fast"):
            p=layer.mlp.down_fast.weight;p.requires_grad_(True);params.append(p)
    if not params:raise RuntimeError("No fast weights")
    mode_all(layers,"full")
    train=sparse_teacher_targets(model,list(encoded_examples(tok,DISTILL_TRAIN)),topk,temp)
    dev=sparse_teacher_targets(model,list(encoded_examples(tok,DISTILL_DEV)),topk,temp)
    heldout=sparse_teacher_targets(model,list(encoded_examples(tok,DISTILL_HELDOUT)),topk,temp)
    general=sparse_teacher_targets(model,list(encoded_examples(tok,GENERAL_HELDOUT,
        system="You are a helpful and concise conversational assistant.")),topk,temp)
    general_full=target_metrics(model,general,temp)
    mode_all(layers,"fast")
    train_before=target_metrics(model,train,temp)
    dev_before=target_metrics(model,dev,temp)
    heldout_before=target_metrics(model,heldout,temp) # measurement only, never used for selection
    general_before=target_metrics(model,general,temp)
    best_dev=dev_before["temperature_scaled_sparse_kl"]
    best=[p.detach().clone() for p in params]
    best_step=0
    opt=torch.optim.AdamW(params,lr=lr,weight_decay=0.,foreach=False)
    traces=[]
    # Fixed deterministic shuffled order, with heldout excluded.
    rng=np.random.default_rng(20261229)
    order=[]
    while len(order)<steps:order.extend(rng.permutation(len(train)).tolist())
    for step,j in enumerate(order[:steps],1):
        row,start,length,ix,p,other=train[j]
        opt.zero_grad(set_to_none=True)
        logits=completion_logits(model,row,start,length)
        loss=sparse_kl(logits,ix,p,other,temp)
        if not bool(torch.isfinite(loss)):raise RuntimeError("Non-finite distillation loss")
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(params,max_norm=1.,error_if_nonfinite=True)
        opt.step()
        record={"step":step,"train_example":j,"loss":float(loss.detach()),"gradient_norm":float(norm)}
        if step%5==0 or step==steps:
            opt.zero_grad(set_to_none=True)
            value=target_metrics(model,dev,temp)
            record["development"]=value
            if value["temperature_scaled_sparse_kl"]<best_dev:
                best_dev=value["temperature_scaled_sparse_kl"];best_step=step
                best=[p.detach().clone() for p in params]
        traces.append(record);print("DISTILL_STEP",record,flush=True)
    with torch.no_grad():
        for p,new in zip(params,best):p.copy_(new)
    opt.zero_grad(set_to_none=True)
    del opt,best;gc.collect()
    for p in params:p.requires_grad_(False)
    return {"method":"Teacher-forced sparse probability KL (top32 plus other mass), not supervised label training",
            "train_examples":len(train),"development_examples":len(dev),"heldout_examples":len(heldout),"general_heldout_examples":len(general),
            "general_heldout_full_teacher":general_full,
            "trainable_parameters":sum(p.numel() for p in params),"steps":steps,"learning_rate":lr,
            "temperature":temp,"topk":topk,"best_selected_dev_step":best_step,"step_trace":traces,
            "before":{"train":train_before,"development":dev_before,"heldout":heldout_before,"general_heldout":general_before},
            "after":{"train":target_metrics(model,train,temp),"development":target_metrics(model,dev,temp),
                     "heldout":target_metrics(model,heldout,temp),"general_heldout":target_metrics(model,general,temp)}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",required=True,type=Path);p.add_argument("--revision",default=None)
    p.add_argument("--report",required=True,type=Path);p.add_argument("--threads",type=int,default=4)
    p.add_argument("--repeats",type=int,default=3);p.add_argument("--width",type=int,default=2688)
    p.add_argument("--width-report",type=Path,help="Optional dev-only heterogeneous allocation report")
    p.add_argument("--distill-steps",type=int,default=0)
    p.add_argument("--reuse-teacher-tool-report",type=Path,help="Reuse completed identical previous teacher-only tool probe after fresh reconstruction")
    p.add_argument("--tool-ids",nargs="*",default=[]);p.add_argument("--tool-max-new-tokens",type=int,default=48)
    a=p.parse_args()
    if a.report.exists():raise FileExistsError("Refusing overwrite")
    if not 1<=a.threads<=8 or not 1<=a.repeats<=20 or not 0<=a.distill_steps<=100:
        raise ValueError("Invalid bounds")
    import torch
    from transformers import AutoTokenizer
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(a.threads);torch.manual_seed(20261229)
    widths={i:a.width for i in range(1,23)}
    allocation_source=None
    if a.width_report:
        raw=a.width_report.read_bytes();allocation=json.loads(raw)
        allocated=allocation["allocated_widths"]
        if not isinstance(allocated,dict) or any(type(w) is not int for w in allocated.values()):
            raise ValueError("Width allocation must be integer mapping")
        widths={int(i):w for i,w in allocated.items()}
        allocation_source={"sha256":hashlib.sha256(raw).hexdigest(),"declared_objective":allocation.get("objective"),
            "declared_revision":allocation.get("revision"),"provenance":"Caller-supplied allocation report; no independent proof of dev-only provenance"}
    if set(widths)!=set(range(1,23)) or any(not 0<w<=3584 for w in widths.values()) or sum(widths.values())!=22*a.width:
        raise ValueError("Width allocation must meet matched budget")
    report={"source":"Local official Qwen/Qwen3.5-0.8B checkpoint","revision":a.revision,
            "revision_basis":"Caller-supplied pin; local file digests identify loaded bytes",
            "source_files":compact.source_fingerprint(a.model),"width_allocation_report":allocation_source,
            "dtype":"float32","device":"cpu","threads":a.threads,"widths":widths,
            "limits":["22 sequential ridge fits using teacher postlayer states only",
                "Dev-based selection, independent short heldout probes; no general quality or production speed claim",
                "Tool fixture predicts JSON only, never executes","No full optimizer training, only optional fast down projections",
                "No large model export; full original weights preserved"]}
    def save():a.report.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    def tool_eval(stage,model,tok):
        partial=[]
        report[stage]["tool_progress"]={"requested_cases":len(a.tool_ids),"completed":partial}
        def progress(row):
            partial.append(row);save()
            print("TOOL_EVAL",stage,len(partial),len(a.tool_ids),row["id"],row["decision"],flush=True)
        result=compact.tool_subset(model,tok,a.tool_ids,a.tool_max_new_tokens,on_progress=progress)
        report[stage]["tool_subset"]=result
        del report[stage]["tool_progress"];save()
    with threadpool_limits(limits=a.threads,user_api="blas"):
        model,_=runtime.load_runtime(a.model,device="cpu",dtype="float32")
        tok=AutoTokenizer.from_pretrained(str(a.model),local_files_only=True,trust_remote_code=False)
        native=runtime.text_layers(model)
        if len(native)!=24:raise RuntimeError("Expected Qwen3.5 native 24 layers")
        layers={i:native[i][1] for i in range(1,23)}
        ids=[tok(s,add_special_tokens=False)["input_ids"] for s in compact.FIXED_EVAL_PROMPTS]
        baseline=runtime.probe_logits(model,ids)
        report["baseline_counts"]=compact.count_loaded(model)
        report["native_cache_inventory"]=compact.qwen_cache_inventory(model,ids[0]);save()
        # Teacher rows captured on original model before modifying any layer.
        train=compact.capture_teacher(model,tok,layers,compact.TRAIN_PROMPTS)
        dev=compact.capture_teacher(model,tok,layers,compact.DEV_PROMPTS)
        tpost=capture_hidden_teacher(model,tok,layers,compact.TRAIN_PROMPTS)
        vpost=capture_hidden_teacher(model,tok,layers,compact.DEV_PROMPTS)
        report["train_rows"]=len(tpost[1]);report["development_rows"]=len(vpost[1])
        for i,layer in layers.items():
            w=widths[i]
            if w==3584:continue
            down=layer.mlp.down_proj.weight.detach().float().cpu().numpy()
            idx,_,refit,_=compact.calibrate_layer(down,train[i],dev[i],w)
            layer.mlp=compact.make_native_switchback(layer.mlp,idx,refit)
        del train,dev;gc.collect()
        mode_all(layers,"full")
        report["stored_counts"]=compact.count_loaded(model)
        report["frozen_full_before"]=frozen_parameter_digest(model)
        report["full_before"]=runtime.compare_logits(baseline,runtime.probe_logits(model,ids))
        if not report["full_before"]["passed"]:raise RuntimeError("Full-parity regression before calibration")
        mode_all(layers,"fast")
        report["teacher_only_refit"]=compact.eval_fixed(model,ids,baseline,a.repeats);save()
        if a.tool_ids:
            if a.reuse_teacher_tool_report:
                previous=json.loads(a.reuse_teacher_tool_report.read_text())
                prev=previous["teacher_only_refit"]["tool_subset"]
                if (previous["source_files"]!=report["source_files"] or previous["widths"]!=json.loads(json.dumps(report["widths"]))
                    or previous["frozen_full_before"]!=report["frozen_full_before"]
                    or previous["teacher_only_refit"]["checks"]!=report["teacher_only_refit"]["checks"]
                    or prev["case_ids"]!=a.tool_ids or prev["max_new_tokens"]!=a.tool_max_new_tokens):
                    print("Prior teacher tool report mismatch; evaluating again",flush=True)
                    tool_eval("teacher_only_refit",model,tok)
                else:
                    report["teacher_only_refit"]["tool_subset"]=prev
                    report["teacher_only_refit"]["tool_subset_reused_sha256"]=hashlib.sha256(a.reuse_teacher_tool_report.read_bytes()).hexdigest()
                    save()
            else:
                tool_eval("teacher_only_refit",model,tok)
        report["sequential_layers"]={}
        for i,layer in layers.items():
            if not hasattr(layer.mlp,"down_fast"):continue
            student_train=capture_student_layer(model,tok,layer,compact.TRAIN_PROMPTS)
            student_dev=capture_student_layer(model,tok,layer,compact.DEV_PROMPTS)
            if len(student_train["output"])!=len(tpost[i]) or len(student_dev["output"])!=len(vpost[i]):
                raise RuntimeError("Teacher and student row capture mismatch")
            base=layer.mlp.down_fast.weight.detach().float().cpu().numpy()
            reconstruction=student_train["residual"]+student_train["features"]@base.T
            if not np.allclose(reconstruction,student_train["output"],atol=1e-3,rtol=1e-3):
                raise RuntimeError("Native student residual decomposition mismatch")
            revised,checks=student_refit(tpost.pop(i),vpost.pop(i),student_train,student_dev,base)
            with torch.no_grad():layer.mlp.down_fast.weight.copy_(torch.as_tensor(revised))
            checks["native_residual_max_abs"]=float(np.max(np.abs(reconstruction-student_train["output"])))
            report["sequential_layers"][str(i)]=checks
            print("SEQ_LAYER",i,checks["choice"],checks["candidates"][0]["development"]["mean"],
                min(x["development"]["mean"] for x in checks["candidates"]),flush=True)
            save()
        del tpost,vpost;gc.collect()
        report["student_aware_refit"]=compact.eval_fixed(model,ids,baseline,a.repeats);save()
        if a.tool_ids:
            tool_eval("student_aware_refit",model,tok)
        if a.distill_steps:
            report["distillation"]=distill_fast(model,tok,layers,a.distill_steps);save()
            report["distilled_fast"]=compact.eval_fixed(model,ids,baseline,a.repeats);save()
            if a.tool_ids:
                tool_eval("distilled_fast",model,tok)
        mode_all(layers,"full")
        report["full_after"]=runtime.compare_logits(baseline,runtime.probe_logits(model,ids))
        report["frozen_full_after"]=frozen_parameter_digest(model)
        report["frozen_full_exact_bytes_match"]=report["frozen_full_before"]==report["frozen_full_after"];save()
        if not report["full_after"]["passed"] or not report["frozen_full_exact_bytes_match"]:
            raise RuntimeError("Full parity or frozen-byte regression after fast-path training")
    print("REPORT",a.report,flush=True)

if __name__=="__main__":main()
