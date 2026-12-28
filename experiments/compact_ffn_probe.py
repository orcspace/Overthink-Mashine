"""Independent structured dense FFN probe on a captured activation dataset.

Only calibration rows select channels and fit a down-projection residual.
Test rows are evaluated once, not used to select the reported primary method.
No raw model weights, prompts, intermediates, or selected indices are exported.
This is one-layer error and CPU microbenchmark, not downstream model quality.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
import platform
import time
import zipfile

import numpy as np

MAX_ARCHIVE_BYTES = 512 * 1024 * 1024
MAX_ROWS = 1024
LAMBDAS = (.01, .1, 1., 10.)
SALIENCES = ("relative", "absolute")
RANDOM_SEEDS = (20261229, 20261230, 20261231, 20261232, 20261233)


def silu(z):
    return z / (1 + np.exp(-np.clip(z, -80, 80)))


def forward(x, gate, up, down):
    """Real dense FFN, computes all projections with packed contiguous weights."""
    return (silu(x @ gate.T) * (x @ up.T)) @ down.T


def validate(x, gate, up, down, train, test):
    x, gate, up, down = [np.asarray(a) for a in (x, gate, up, down)]
    if any(a.ndim != 2 or a.dtype.kind not in "fiu" for a in (x, gate, up, down)):
        raise ValueError("Expected finite numeric rank-2 tensors")
    hidden, width = x.shape[1], gate.shape[0]
    if (not 12 <= len(x) <= MAX_ROWS or width % 8 or width < 8 or hidden < 1
            or gate.shape != (width, hidden) or up.shape != gate.shape
            or down.shape != (hidden, width)):
        raise ValueError("Expected x[N,H], gate/up[W,H], down[H,W], W divisible by 8")
    if sum(a.nbytes for a in (x, gate, up, down)) > MAX_ARCHIVE_BYTES:
        raise ValueError("Arrays exceed safety limit")
    if not all(np.isfinite(a).all() for a in (x, gate, up, down)):
        raise ValueError("Nonfinite capture")
    train, test = np.asarray(train), np.asarray(test)
    if any(a.ndim != 1 or a.dtype.kind not in "iu" for a in (train, test)):
        raise ValueError("Split indices must be one-dimensional integers")
    if (len(train) < 8 or len(test) < 4 or min(train.min(),test.min()) < 0
            or max(train.max(),test.max()) >= len(x)
            or len(set(train)) != len(train) or len(set(test)) != len(test)
            or set(train) & set(test)):
        raise ValueError("Need non-overlapping distinct calibration >=8 and test >=4")
    return tuple(np.ascontiguousarray(a, dtype=np.float32)
                 for a in (x,gate,up,down)) + (train.astype(np.int64),test.astype(np.int64))


def load_npz(path):
    path = Path(path)
    with zipfile.ZipFile(path) as zf:
        if sum(i.file_size for i in zf.infolist()) > MAX_ARCHIVE_BYTES:
            raise ValueError("NPZ decompressed size exceeds budget")
        if len(zf.infolist()) > 12:
            raise ValueError("Unexpected number of NPZ elements")
    with np.load(path, allow_pickle=False) as items:
        required = ("x","gate","up","down","train_idx","test_idx")
        if any(k not in items.files for k in required):
            raise ValueError("NPZ requires x, gate, up, down, train_idx, test_idx")
        return validate(*(items[k] for k in required))


def denominator(y, calibration_indices):
    norms = np.linalg.norm(y.astype(np.float64), axis=1)
    floor = max(float(np.median(norms[calibration_indices])) * 1e-6, 1e-12)
    return np.maximum(norms, floor)


def metrics(gold, pred, denom):
    delta = gold.astype(np.float64) - pred.astype(np.float64)
    residual = np.linalg.norm(delta, axis=1) / denom
    return {"mean":float(np.mean(residual)),"median":float(np.median(residual)),
            "p95":float(np.quantile(residual,.95)),"max":float(np.max(residual)),
            "under_0_1":float(np.mean(residual<=.1)),
            "under_0_25":float(np.mean(residual<=.25)),
            "relative_frobenius":float(np.linalg.norm(delta)/max(np.linalg.norm(gold.astype(np.float64)),1e-12)),
            "samples":int(len(residual))}


def pick_channels(a_train, down, keep, denom_train=None):
    """Expected squared isolated output contribution; does not resolve cancellation."""
    a = a_train.astype(np.float64)
    if denom_train is not None:
        a /= np.asarray(denom_train)[:,None]
    score = np.mean(a*a,axis=0) * np.sum(down.astype(np.float64)**2,axis=0)
    return np.sort(np.argsort(-score,kind="stable")[:keep])


def pack(gate, up, down, indices):
    return (np.ascontiguousarray(gate[indices]),
            np.ascontiguousarray(up[indices]),
            np.ascontiguousarray(down[:,indices]))


def ridge_refit(a_train, y_train, down_selected, denom_train, reg):
    """Fit linear down residual only, with row-normalized relative L2 ridge."""
    if reg <= 0 or not math.isfinite(reg):
        raise ValueError("Ridge lambda must be positive finite")
    a = a_train.astype(np.float64)
    base = down_selected.astype(np.float64).T
    norm = np.asarray(denom_train,dtype=np.float64)
    design = a / norm[:,None]
    residual = (y_train.astype(np.float64) - a @ base) / norm[:,None]
    gram=design @ design.T
    scale=max(float(np.mean(np.diag(gram))),1e-12)
    correction = design.T @ np.linalg.solve(gram + (reg*scale)*np.eye(len(design)), residual)
    return np.ascontiguousarray((base+correction).T, dtype=np.float32)


def eval_selected(a, y, down, indices, denom, split, replacement=None):
    d = down[:,indices] if replacement is None else replacement
    return metrics(y[split], a[split][:,indices] @ d.T, denom[split])


def calibration_choice(a, y, down, train, keep, seed):
    """Strictly inner split for selecting salience and predeclared ridge scale."""
    order = np.random.default_rng(seed).permutation(train)
    cut = max(4,min(len(order)-2,int(round(.8*len(order)))))
    fit, val = order[:cut], order[cut:]
    denom = denominator(y,fit)
    scores = []
    for kind in SALIENCES:
        idx = pick_channels(a[fit], down,keep, denom[fit] if kind=="relative" else None)
        base = np.ascontiguousarray(down[:,idx])
        v0 = eval_selected(a,y,down,idx,denom,val)
        scores.append({"salience":kind,"lambda":None,"validation":v0})
        for reg in LAMBDAS:
            updated = ridge_refit(a[fit][:,idx],y[fit],base,denom[fit],reg)
            vv = eval_selected(a,y,down,idx,denom,val,updated)
            scores.append({"salience":kind,"lambda":reg,"validation":vv})
    best = min(scores,key=lambda p: (p["validation"]["mean"],p["validation"]["p95"]))
    return {"fit_rows":len(fit),"validation_rows":len(val),"choice":{"salience":best["salience"],"lambda":best["lambda"]},
            "scores":scores}


def compact_probe(x, gate, up, down, train, test, *, seed=20261229):
    x, gate, up, down, train, test = validate(x,gate,up,down,train,test)
    a = silu(x @ gate.T) * (x @ up.T)
    y = a @ down.T
    denom = denominator(y,train)
    full = pack(gate,up,down,np.arange(gate.shape[0]))
    y_full = forward(x[test],*full)
    parity = metrics(y[test],y_full,denom[test])
    summary = []
    candidates={}
    for keep in (gate.shape[0]*3//4,gate.shape[0]//2):
        selection = calibration_choice(a,y,down,train,keep,seed)
        results = {}
        first=np.arange(keep)
        results["fixed_first"] = {"held_out":eval_selected(a,y,down,first,denom,test)}
        random_rows = []
        for rnd in RANDOM_SEEDS:
            idx=np.sort(np.random.default_rng(rnd).choice(gate.shape[0],size=keep,replace=False))
            random_rows.append({"seed":rnd,"held_out":eval_selected(a,y,down,idx,denom,test)})
        results["random"]={"per_seed":random_rows,
                           "mean_residual_across_seeds":float(np.mean([r["held_out"]["mean"] for r in random_rows])),
                           "mean_p95_across_seeds":float(np.mean([r["held_out"]["p95"] for r in random_rows]))}
        # Report both salience baselines; no held-out data selects the primary.
        all_choices={}
        for kind in SALIENCES:
            idx=pick_channels(a[train],down,keep,denom[train] if kind=="relative" else None)
            p=pack(gate,up,down,idx)
            results[f"{kind}_salience"]={"held_out":eval_selected(a,y,down,idx,denom,test),
                                         "calibration":eval_selected(a,y,down,idx,denom,train)}
            all_choices[kind]={"idx":idx,"packed":p}
        choice=selection["choice"]
        chosen=all_choices[choice["salience"]]; idx=chosen["idx"]; p=chosen["packed"]
        if choice["lambda"] is not None:
            fitted=ridge_refit(a[train][:,idx],y[train],p[2],denom[train],choice["lambda"])
            p=(p[0],p[1],fitted)
        candidates[keep]=p
        results["selected_calibration_method"]={
            **choice,
            "held_out":metrics(y[test],forward(x[test],*p),denom[test]),
            "calibration":metrics(y[train],forward(x[train],*p),denom[train]),
        }
        summary.append({"width":int(keep),"fraction":float(keep/gate.shape[0]),
                        "ffn_weight_count":int(3*gate.shape[1]*keep),
                        "inner_calibration":selection,"metrics":results})
    return {"full_width_parity":parity,"full_width_max_abs":float(np.max(np.abs(y[test]-y_full))),
            "modes":summary},candidates,a,y


def _group_components(a,down,groups=8):
    width=a.shape[1]//groups
    return np.stack([a[:,i*width:(i+1)*width] @ down[:,i*width:(i+1)*width].T
                     for i in range(groups)],axis=1)


def _group_router(x, a, y, down, train, keep_groups):
    """Fit utility predictor from x only; oracle sets generated using train activations."""
    contributions=_group_components(a[train],down).astype(np.float64)
    combos=np.array(list(itertools.combinations(range(8),keep_groups)))
    masks=np.zeros((len(combos),8),dtype=np.float64)
    np.put_along_axis(masks,combos,1.0,axis=1)
    gram=np.einsum("ngd,nkd->ngk",contributions,contributions)
    omitted=1.-masks
    cost=np.einsum("cg,ngk,ck->nc",omitted,gram,omitted,optimize=True)
    oracle=masks[np.argmin(cost,axis=1)]
    mean=x[train].mean(axis=0,dtype=np.float64)
    std=np.maximum(x[train].std(axis=0,dtype=np.float64),1e-5)
    xt=(x[train].astype(np.float64)-mean)/std/math.sqrt(x.shape[1])
    intercept=oracle.mean(axis=0)
    coeff=xt.T @ np.linalg.solve(xt@xt.T+np.eye(len(xt)),oracle-intercept)
    # Fold normalization into a single affine transform, no repeated whitening.
    w=(coeff / std[:,None] / math.sqrt(x.shape[1])).astype(np.float32)
    bias=(intercept-mean @ w).astype(np.float32)
    # Static reference: choose the k groups that minimize aggregate omission
    # residual on calibration rows, then pack those channel chunks.
    normal=np.maximum(np.linalg.norm(y[train].astype(np.float64),axis=1),1e-12)
    utility=(cost/(normal[:,None]**2)).mean(axis=0)
    static=combos[np.argmin(utility)]
    return np.ascontiguousarray(w),bias,static


def _group_forward(x, groups, router, k):
    w,bias,_=router
    scores=x @ w+bias
    selected=np.argsort(-scores,kind="stable",axis=1)[:,:k]
    result=np.zeros((len(x),x.shape[1]),dtype=np.float32)
    for g, projections in enumerate(groups):
        rows=np.where(np.any(selected==g,axis=1))[0]
        if rows.size:
            result[rows]+=forward(np.ascontiguousarray(x[rows]),*projections)
    return result


def benchmark(x,gate,up,down,train,test,candidates,a,y, *, repeats=25, seed=20261229):
    width=gate.shape[0]//8
    groups=[pack(gate,up,down,np.arange(i*width,(i+1)*width)) for i in range(8)]
    payloads={}
    errors={}
    for keep,p in sorted(candidates.items(),reverse=True):
        k=keep//width
        router=_group_router(x,a,y,down,train,k)
        static_groups=router[2]
        static_idx=np.concatenate([np.arange(i*width,(i+1)*width) for i in static_groups])
        static=pack(gate,up,down,static_idx)
        denom=denominator(y,train)
        errors[str(keep)]={"static_packed_groups":metrics(y[test],forward(x[test],*static),denom[test]),
            "dynamic_groups_ridge":metrics(y[test],_group_forward(x[test],groups,router,k),denom[test])}
        payloads[f"compact_{keep}"]=lambda v,p=p:forward(v,*p)
        payloads[f"static_groups_packed_{keep}"]=lambda v,p=static:forward(v,*p)
        payloads[f"dynamic_group_dispatch_{keep}"]=lambda v,r=router,k=k:_group_forward(v,groups,r,k)
    payloads["dense_full"]=lambda v:forward(v,gate,up,down)
    batches={}
    rng=np.random.default_rng(seed)
    for batch in (1, min(8,len(test))):
        # Same rows for every candidate in a round. Interleave order, use warmups.
        times={k:[] for k in payloads}
        subsets=[np.ascontiguousarray(x[rng.choice(test,size=batch,replace=False)])
                 for _ in range(repeats+4)]
        for v in subsets[:4]:
            for fn in payloads.values(): fn(v)
        for v in subsets[4:]:
            for method in rng.permutation(list(payloads)):
                start=time.perf_counter_ns()
                out=payloads[method](v)
                elapsed=time.perf_counter_ns()-start
                if out.shape!=(batch,x.shape[1]) or not np.isfinite(out).all():
                    raise RuntimeError("Invalid benchmark output")
                times[method].append(elapsed/1000.)
        stats={k:{"median_us":float(np.median(v)),"p95_us":float(np.quantile(v,.95)),"samples":len(v)}
               for k,v in times.items()}
        baseline=stats["dense_full"]["median_us"]
        for item in stats.values(): item["relative_to_dense_median"]=baseline/max(item["median_us"],1e-12)
        batches[str(batch)]=stats
    return {"microbenchmark":{"algorithm":"Actual NumPy FP32 CPU gate/up/down matmuls; packed dense, fixed packed groups, or dynamic linear router + selected per-group gathers and scatter-sum. No dense full projection inside sparse runtime.",
                             "units":"microseconds for one FFN batch","batches":batches,
                             "warmups":4,"repeats":repeats,"selection":"Interleaved seeded candidate order, identical held-out rows within round."},
            "matched_group_error":errors}


def run(input_path,output_path,threads=1,repeats=25,seed=20261229):
    try:
        from threadpoolctl import threadpool_info, threadpool_limits
    except ImportError as exc:
        raise RuntimeError("Install threadpoolctl for controlled CPU comparison") from exc
    if not 1<=threads<=8 or not 5<=repeats<=200:
        raise ValueError("Need 1–8 threads, 5–200 timed repetitions")
    x,gate,up,down,train,test=load_npz(input_path)
    with threadpool_limits(limits=threads,user_api="blas"):
        results,candidates,a,y=compact_probe(x,gate,up,down,train,test,seed=seed)
        bench=benchmark(x,gate,up,down,train,test,candidates,a,y,repeats=repeats,seed=seed)
        blas=[{k:v for k,v in p.items() if k in ("internal_api","num_threads","version","architecture")}
              for p in threadpool_info() if p.get("user_api")=="blas"]
    out={"schema":1,"source":Path(input_path).name,"shape":{"samples":int(len(x)),"hidden":int(x.shape[1]),"intermediate":int(gate.shape[0])},
         "split":{"calibration":int(len(train)),"held_out":int(len(test)),"provided":True},
         "seed":seed,"dtype":"FP32, float64 calibration solves/metrics",
         "metric":"Per-token L2 FFN residual / max(dense output L2, calibration-median-based epsilon)",
         "platform":{"machine":platform.machine(),"system":platform.system(),"numpy":np.__version__,"blas":blas},
         "limits":["One captured FFN layer only","Small prompt/token sample; cannot infer language/task model quality",
                   "Ridge refit is a diagnostic, not end-to-end distillation/training",
                   "CPU timings do not establish native GPU, quantized, full-model, or voice speed",
                   "No raw model captures or weights included"],
         **results,**bench}
    output=Path(output_path)
    with output.open("x",encoding="utf-8") as f:
        json.dump(out,f,indent=2,allow_nan=False)
        f.write("\n")
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--threads",type=int,default=1)
    parser.add_argument("--repeats",type=int,default=25)
    parser.add_argument("--seed",type=int,default=20261229)
    opts=parser.parse_args()
    result=run(opts.input,opts.output,threads=opts.threads,repeats=opts.repeats,seed=opts.seed)
    print(json.dumps({"full_width_parity":result["full_width_parity"],
        "modes":[{"width":m["width"],"chosen":m["metrics"]["selected_calibration_method"]} for m in result["modes"]],
        "microbenchmark":result["microbenchmark"],"matched_group_error":result["matched_group_error"]},indent=2))
