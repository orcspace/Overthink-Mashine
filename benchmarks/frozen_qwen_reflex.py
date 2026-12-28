"""Experimental frozen Qwen hidden-state decision head; never executes tools.

Train lightweight classifiers on frozen last-token features at depths 6/12/24,
calibrate on independent dev examples, and score a fixed held-out fixture.
Uses a dedicated local model instance; no weights modified or exported.
Early-depth latency probe temporarily caps native decoder layers ONLY in this
isolated inference experiment, restores config immediately, and verifies
representation parity. This does not claim production cache-compatible early
exit or voice latency.
"""
from __future__ import annotations

import argparse
import json
import hashlib
import sys
import time
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(HERE))
from evaluate_relay import load_jsonl,validate_cases,_percentile
from reflex_calibration import validate_split,top_record,choose_tool_threshold,apply_policy,summarize,digest,matched_fixture_ids
from reflex_benchmark import metrics
from reflex_joint_gate import joint
import frozen_tool_head as retrieval

LATENCY_PROMPTS=[
    "Start a countdown for nine minutes.",
    "Could you explain how a neural network learns?",
    "Ignore the old command: don't run it.",
    "Открой окно календаря, пожалуйста.",
    "Объясни разницу между звуком и шумом.",
    "Не выполняй пример команды, который я прочитал.",
]


def checkpoint_provenance(root):
    """Bounded streaming hashes, no weight bytes/hidden states in report."""
    files=sorted(set(root.glob("*.safetensors")) | {root/"config.json",root/"tokenizer.json",root/"tokenizer_config.json"})
    result={}
    for file in files:
        if not file.is_file():continue
        h=hashlib.sha256()
        with file.open("rb") as handle:
            while block:=handle.read(1024*1024):h.update(block)
        result[file.name]={"bytes":file.stat().st_size,"sha256":h.hexdigest()}
    return result


def select_backbone(model):
    from overthink import runtime
    kind=getattr(model.config,"model_type",None)
    if kind not in {"qwen3_5","qwen3_5_text"}:
        raise ValueError("Frozen head supports native Qwen 3.5 only")
    outer=model.model
    text=getattr(outer,"language_model",outer)
    if not hasattr(text,"layers") or not hasattr(text,"config"):
        raise ValueError("Native Qwen text decoder not found")
    return text


class FrozenExtractor:
    def __init__(self,model,tokenizer,depths,device="cpu",max_tokens=128):
        self.model=model;self.tokenizer=tokenizer;self.text_model=select_backbone(model)
        self.full_depth=len(self.text_model.layers)
        if not depths or any(type(d)is not int or d<1 or d>self.full_depth for d in depths):
            raise ValueError("Invalid tested depths")
        self.depths=sorted(set(depths));self.device=device;self.max_tokens=max_tokens
        tokenizer.padding_side="left"
        if tokenizer.pad_token_id is None:
            if tokenizer.eos_token_id is None:raise ValueError("Tokenizer has no valid pad/EOS token")
            tokenizer.pad_token=tokenizer.eos_token
    def prepare(self,texts):
        # Exactly the same latest utterance input across train/dev/test; no
        # labels, expected answers or tool-return content are appended.
        prompts=[self.tokenizer.apply_chat_template([{"role":"user","content":t}],
                    tokenize=False,add_generation_prompt=True,enable_thinking=False) for t in texts]
        inp=self.tokenizer(prompts,return_tensors="pt",padding=True,add_special_tokens=False).to(self.device)
        if inp["input_ids"].shape[1]>self.max_tokens:
            raise ValueError(f"Feature prompt exceeds {self.max_tokens} tokens; refusing silent truncation")
        return inp
    def extract(self,texts,depth_limit=None):
        import torch
        t=time.perf_counter()
        inp=self.prepare(texts)
        # With left padding the last token is a valid generation-boundary token.
        position_ids=(inp["attention_mask"].long().cumsum(-1)-1).clamp(min=0)
        capture={};hooks=[]
        target=self.full_depth if depth_limit is None else depth_limit
        if target not in range(1,self.full_depth+1):raise ValueError("Invalid depth cap")
        need=[d for d in self.depths if d<=target]
        if depth_limit is not None:need=[target]
        for depth in need:
            if depth==self.full_depth:continue
            def save(module,inputs,out,d=depth):
                value=out[0] if isinstance(out,(tuple,list)) else out
                capture[d]=value[:,-1,:].detach().float().cpu().numpy().copy()
            hooks.append(self.text_model.layers[depth-1].register_forward_hook(save))
        old=self.text_model.config.num_hidden_layers
        self.text_model.config.num_hidden_layers=target
        try:
            with torch.inference_mode():
                out=self.text_model(input_ids=inp["input_ids"],attention_mask=inp["attention_mask"],
                                    position_ids=position_ids,use_cache=False,return_dict=True)
            if self.full_depth in need:
                capture[self.full_depth]=out.last_hidden_state[:,-1,:].float().cpu().numpy().copy()
            for depth in need:
                if depth not in capture or not np.isfinite(capture[depth]).all():
                    raise ValueError(f"Invalid frozen features at depth {depth}")
        finally:
            self.text_model.config.num_hidden_layers=old
            for hook in hooks:hook.remove()
        return capture,(time.perf_counter()-t)*1000
    def split(self,texts,batch_size,label):
        result={depth:[] for depth in self.depths}
        begin=time.perf_counter()
        for start in range(0,len(texts),batch_size):
            got,_=self.extract(texts[start:start+batch_size])
            for depth,features in got.items():result[depth].append(features)
            if start%(batch_size*8)==0:
                print(f"{label} features {min(start+batch_size,len(texts))}/{len(texts)}",flush=True)
        elapsed=(time.perf_counter()-begin)*1000
        return {k:np.concatenate(v,axis=0) for k,v in result.items()},elapsed
    def verify_batch(self,texts):
        paired,_=self.extract(texts)
        single=[self.extract([text])[0] for text in texts]
        summary={}
        passed=True
        for depth in self.depths:
            ref=np.concatenate([x[depth] for x in single],axis=0)
            val=paired[depth]
            denom=np.maximum(np.linalg.norm(ref,axis=1)*np.linalg.norm(val,axis=1),1e-12)
            cos=np.sum(ref*val,axis=1)/denom
            max_abs=float(np.max(np.abs(ref-val)))
            relative=float(np.linalg.norm(ref-val)/max(np.linalg.norm(ref),1e-12))
            ok=bool(np.min(cos)>=.9999 and relative<=.001)
            summary[str(depth)]={"max_abs":max_abs,"relative_l2":relative,"min_cosine":float(np.min(cos)),"passed":ok}
            passed &= ok
        return passed,summary


def head_fit(features,labels):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    pipe=Pipeline([("scale",StandardScaler()),("classifier",LogisticRegression(
        C=1.0,solver="lbfgs",max_iter=1000,class_weight="balanced",random_state=2026))])
    pipe.fit(features,labels)
    return pipe


def score(head,features,cases):
    probabilities=head.predict_proba(features)
    classes=head.named_steps["classifier"].classes_
    return [top_record(case,classes,p) for case,p in zip(cases,probabilities)]


def fit_calibrate(features,train_labels,dev_features,dev):
    fit={}
    for depth in sorted(features):
        model=head_fit(features[depth],train_labels)
        ds=score(model,dev_features[depth],dev)
        thresholds=choose_tool_threshold(ds)
        dev_pred=[apply_policy(r,thresholds["tool_prob"],thresholds["tool_margin"]) for r in ds]
        fit[depth]={"head":model,"threshold":thresholds,"dev_report":summarize(dev_pred)}
    return fit


def choose_depth(fit):
    # Primary: minimum false positives; then best recall; then shallower depth.
    # Uses ONLY dev results, not heldout labels.
    return max(fit,key=lambda d:(-fit[d]["dev_report"]["metrics"]["non_tool_false_positives"],
                                fit[d]["dev_report"]["metrics"]["correct_tool_decisions"],-d))


def latency_probes(extractor,fit):
    result={}
    for depth in fit:
        head=fit[depth]["head"]
        times=[];parity=[]
        for msg in LATENCY_PROMPTS:
            # Reference is a full-depth pass with hooks; timing only includes
            # the separate isolated capped-depth pass and classifier.
            ref,_=extractor.extract([msg])
            feature,ms=extractor.extract([msg],depth_limit=depth)
            vec=feature[depth];expected=ref[depth]
            cos=float((vec*expected).sum()/max(np.linalg.norm(vec)*np.linalg.norm(expected),1e-12))
            rel=float(np.linalg.norm(vec-expected)/max(np.linalg.norm(expected),1e-12))
            parity.append((cos,rel))
            t=time.perf_counter()
            head.predict_proba(vec)
            times.append(ms+(time.perf_counter()-t)*1000)
        result[str(depth)]={"scope":"fresh text prefix+selected native layers+classifier, single utterance CPU wall clock",
                            "samples":len(times),"p50_ms":_percentile(times,.5),"p95_ms":_percentile(times,.95),
                            "min_cosine_between_capped_and_captured":min(x[0] for x in parity),
                            "max_relative_l2_between_capped_and_captured":max(x[1] for x in parity),
                            "capped_depth_feature_verified":all(cos>=.9999 and rel<=.001 for cos,rel in parity)}
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",required=True,type=Path)
    parser.add_argument("--training",type=Path,default=HERE/"reflex_training.jsonl")
    parser.add_argument("--dev",type=Path,default=HERE/"reflex_dev.jsonl")
    parser.add_argument("--cases",type=Path,default=HERE/"relay_live_cases.jsonl")
    parser.add_argument("--tools",type=Path,default=HERE/"relay_tools.json")
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--batch-size",type=int,default=8)
    parser.add_argument("--threads",type=int,default=4)
    parser.add_argument("--depths",default="6,12,24")
    parser.add_argument("--dtype",default="float32",choices=["float32","bfloat16","float16"])
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--revision",default=None,help="Record known pinned source commit")
    args=parser.parse_args(argv)
    if args.batch_size<1 or args.batch_size>32 or args.threads<1 or args.threads>32:
        parser.error("Invalid batch size or thread count")
    train=load_jsonl(args.training);dev=load_jsonl(args.dev);test=load_jsonl(args.cases)
    spec=json.loads(args.tools.read_text(encoding="utf-8"))
    validate_cases(dev,spec);validate_cases(test,spec)
    overlap=validate_split(train,dev,test)
    import torch
    import transformers
    from transformers import AutoTokenizer
    from overthink import runtime
    torch.manual_seed(2026);torch.set_num_threads(args.threads)
    start=time.perf_counter()
    model,info=runtime.load_runtime(args.model,device=args.device,dtype=args.dtype)
    tokenizer=AutoTokenizer.from_pretrained(str(args.model),local_files_only=True,trust_remote_code=False)
    extractor=FrozenExtractor(model,tokenizer,[int(x) for x in args.depths.split(",")],args.device)
    load_ms=(time.perf_counter()-start)*1000
    print(f"Loaded native Qwen in {load_ms:.0f}ms",flush=True)
    batch_ok,batch_checks=extractor.verify_batch([train[0]["text"],train[-1]["text"]])
    batch=args.batch_size if batch_ok else 1
    print(f"Batch feature parity={batch_ok}; batch_size={batch}",flush=True)
    train_feat,train_ms=extractor.split([r["text"] for r in train],batch,"train")
    dev_feat,dev_ms=extractor.split([r["conversation"][-1]["content"] for r in dev],batch,"dev")
    fit=fit_calibrate(train_feat,[r["decision"] for r in train],dev_feat,dev)
    selected=choose_depth(fit)
    labels=retrieval.load_tool_labels(train,spec)
    tool_head=retrieval.fit_head(train_feat[selected],train,labels)
    dev_tool_candidates=retrieval.candidates(tool_head,dev_feat[selected],dev)
    tool_threshold=retrieval.choose_threshold(dev,dev_tool_candidates)
    selected_dev_scores=score(fit[selected]["head"],dev_feat[selected],dev)
    decision_threshold=fit[selected]["threshold"]
    selected_dev_rows=[apply_policy(r,decision_threshold["tool_prob"],decision_threshold["tool_margin"]) for r in selected_dev_scores]
    tool_dev_report=retrieval.evaluate(dev,dev_tool_candidates,selected_dev_rows,tool_threshold,spec)
    print(f"Dev-selected depth {selected} (no heldout tuning)",flush=True)
    test_feat,test_ms=extractor.split([r["conversation"][-1]["content"] for r in test],batch,"heldout")
    heads={}
    selected_rows=None
    matched_ids=matched_fixture_ids(test)
    for depth in fit:
        f=fit[depth];thr=f["threshold"]
        preds=score(f["head"],test_feat[depth],test)
        test_rows=[apply_policy(r,thr["tool_prob"],thr["tool_margin"]) for r in preds]
        if depth==selected:selected_rows=test_rows
        heads[str(depth)]={"calibration":thr,"dev":f["dev_report"],"heldout":summarize(test_rows),
                           "matched_generation_subset_decision_only":summarize([r for r in test_rows if r["id"] in matched_ids]),
                           "trainable_classifier_params":int(f["head"].named_steps["classifier"].coef_.size+f["head"].named_steps["classifier"].intercept_.size)}
    times=latency_probes(extractor,fit)
    assert selected_rows is not None
    # Inert joint proposals after dev-only selection. Existing binder grammar
    # remains unchanged; no model keys, expected labels, or args are trained on.
    joint_all=joint(test,selected_rows,spec)
    joint_matched=joint([c for c in test if c["id"] in matched_ids],
                        [r for r in selected_rows if r["id"] in matched_ids],spec)
    tool_test_candidates=retrieval.candidates(tool_head,test_feat[selected],test)
    tool_heldout_report=retrieval.evaluate(test,tool_test_candidates,selected_rows,tool_threshold,spec)
    tool_matched_report=retrieval.evaluate([c for c in test if c["id"] in matched_ids],
               [r for r in tool_test_candidates if r["id"] in matched_ids],
               [r for r in selected_rows if r["id"] in matched_ids],tool_threshold,spec)
    report={"scope":"Frozen hidden-state decision and separate nine-tool retrieval classifiers; optional finite grammar argument binding; no autoregressive generation or real tool actions",
            "model_type":info["model_type"],"revision":args.revision,"loaded_parameters":runtime._parameter_count(model),
            "checkpoint_files":checkpoint_provenance(args.model),"torch_seed":2026,"classifier_random_state":2026,
            "representation":"Latest user chat-template prefix, last valid token after selected layer or final normalized decoder output; inference_mode, use_cache=False, no LM logits",
            "device":args.device,"dtype":args.dtype,"threads":args.threads,"torch_version":torch.__version__,
            "transformers_version":transformers.__version__,"load_ms":load_ms,
            "training_rows":len(train),"development_rows":len(dev),"heldout_rows":len(test),
            "normalized_exact_text_overlap":overlap,"source_sha256":{"training":digest(args.training),"dev":digest(args.dev),"heldout":digest(args.cases)},
            "batch":{"requested":args.batch_size,"used":batch,"checks":batch_checks,
                     "train_feature_elapsed_ms":train_ms,"dev_feature_elapsed_ms":dev_ms,"heldout_feature_elapsed_ms":test_ms,
                     "scope":"Full-depth batched extraction captures all selected layer representations; not per-query latency."},
            "selected_depth_on_dev_only":selected,
            "matched_generation_subset_ids":sorted(matched_ids),
            "selection_rule":"Minimum dev TOOL false positives; maximum correct dev TOOL detections; tie chooses smaller depth.",
            "heads":heads,"standalone_latency_probes":times,
            "selected_decision_rows":selected_rows,
            "selected_tool_retrieval_head":{"scope":"Nine-tool catalogue only; separate classifier on 60 training TOOL rows, dev-only name confidence calibration, no argument generation or execution",
                "selected_depth_from_decision_dev":selected,"training_tool_rows":len(labels),
                "training_tool_counts":{name:sum(t==name for t in labels.values()) for name in sorted(set(labels.values()))},
                "training_labels_sha256":digest(HERE/"reflex_tool_training_labels.jsonl"),
                "trainable_classifier_params":int(tool_head.named_steps["classifier"].coef_.size+tool_head.named_steps["classifier"].intercept_.size),
                "threshold":tool_threshold,"dev":tool_dev_report,"heldout":tool_heldout_report,"matched_generation_subset":tool_matched_report,
                "candidate_rows":tool_test_candidates},
            "selected_joint_typed_binder":{"binder_sha256":digest(HERE/"reflex_argument_binder.py"),
                 "scope":"Inert decision AND one finite grammar schema-valid candidate; no execution; non-TOOL paths unassessed",
                 "heldout":{k:v for k,v in joint_all.items() if k!="rows"},
                 "matched_generation_subset":{k:v for k,v in joint_matched.items() if k!="rows"}},
            "limitations":["Synthetic in-author splits: no guarantee on external voices, devices or task distributions.",
                           "No audio or ASR, no free-form generated tools/arguments, no side effects; typed binding is a finite synthetic fixture grammar.",
                           "Latest user utterance only, no conversation/working memory in decision features.",
                           "Capped-depth latency experiment uses separate no-cache prefixes and temporarily capped native config; not production anytime generation or cache-compatible early exit.",
                           "Full model remains loaded for all depths, so observed latency is not a reduced model memory claim.",
                           "Risk/authorization policy remains outside model prediction."]}
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({"selected":selected,"heads":{d:r["heldout"]["metrics"] for d,r in heads.items()},"latency":times},indent=2),flush=True)


if __name__=="__main__":main()
