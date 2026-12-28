"""Offline Elastic MoE group-selection experiment for SwiGLU FFN activations.

This tests *one layer's tensor residual*, not model quality, cache correctness,
actual runtime speed, voice latency or training success. At initialization two
copies of each expert shard are identical; pair choice does not affect output.
Reduced group routing is a separate approximation, evaluated on held-out rows.

Run: python -m experiments.elastic_router --output experiments/synthetic_router_report.json
Optional actual input: --input captured.npz (x, gate, up, down; train_idx/test_idx
or train_count). Inputs are local non-pickled NumPy arrays only.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

MAX_ROWS = 1024
MAX_BYTES = 512 * 1024 * 1024


def _validate(x, gate, up, down):
    x, gate, up, down = (np.asarray(v) for v in (x,gate,up,down))
    if any(v.ndim != 2 for v in (x,gate,up,down)):
        raise ValueError("x, gate, up and down must be rank-2 matrices")
    if x.shape[1] != gate.shape[1] or gate.shape != up.shape or down.shape != (gate.shape[1],gate.shape[0]):
        raise ValueError("Expected x[N,H], gate/up[W,H], down[H,W]")
    if not 12 <= len(x) <= MAX_ROWS or min(gate.shape) < 1 or gate.shape[0] % 8:
        raise ValueError("Need 12–1024 rows and positive intermediate width divisible by eight")
    if sum(v.nbytes for v in (x,gate,up,down)) > MAX_BYTES:
        raise ValueError("Activation/weight inputs exceed memory budget")
    if not all(v.dtype.kind in "fiu" and np.all(np.isfinite(v)) for v in (x,gate,up,down)):
        raise ValueError("Arrays must contain finite numeric values")
    return tuple(np.asarray(v,dtype=np.float32) for v in (x,gate,up,down))


def silu(x):
    return x/(1.0+np.exp(-np.clip(x,-80,80)))


def capture_contributions(x,gate,up,down,groups:int=8) -> tuple[np.ndarray,np.ndarray]:
    """Return exact per-group additive contributions and direct dense result."""
    if groups < 1 or gate.shape[0] % groups:
        raise ValueError("Invalid shard count")
    # The intermediate projection is shared in this *offline* experiment for
    # efficient calibration. A real sparse runtime must compute selected shards only.
    activated = silu(x @ gate.T) * (x @ up.T)
    dense = activated @ down.T
    width = gate.shape[0] // groups
    contributions = np.stack([
        activated[:,g*width:(g+1)*width] @ down[:,g*width:(g+1)*width].T
        for g in range(groups)
    ],axis=1)
    return contributions,dense


def combinations(groups:int,k:int) -> np.ndarray:
    if not 1 <= k <= groups:
        raise ValueError("k must be between 1 and groups")
    masks = []
    for combo in itertools.combinations(range(groups),k):
        mask=np.zeros(groups,dtype=np.float32)
        mask[list(combo)] = 1
        masks.append(mask)
    return np.stack(masks)


def normalized_residual(contributions, masks, dense=None):
    if dense is None:
        dense = contributions.sum(axis=1)
    selected=np.einsum("ng,ngh->nh",masks.astype(np.float32),contributions)
    numerator=np.linalg.norm(dense-selected,axis=-1)
    denominator=np.linalg.norm(dense,axis=-1)
    # Tiny outputs should not explode ratios. Floor relative to the batch's
    # median output norm with an absolute epsilon for all-zero tensors.
    floor=max(float(np.median(denominator))*1e-6,1e-12)
    return numerator/np.maximum(denominator,floor)


def oracle_masks(contributions, masks):
    """Exhaustively minimize L2 omitted-output norm using pairwise group Gram."""
    c=contributions.astype(np.float64)
    gram=np.einsum("ngh,nkh->ngk",c,c)
    omitted=1.0-masks.astype(np.float64)
    errors=np.einsum("cg,ngh,ch->nc",omitted,gram,omitted,optimize=True)
    choices=np.argmin(np.maximum(errors,0),axis=1)
    return masks[choices],choices


def _top_k(scores,k):
    order=np.argsort(-scores,axis=-1,kind="stable")[:,:k]
    masks=np.zeros(scores.shape,dtype=np.float32)
    np.put_along_axis(masks,order,1,axis=-1)
    return masks


def train_router(x_train, memberships, ridge=1.0):
    """Train a simple multi-label ridge predictor from x, never output tensors.

    We fit only on calibration samples. At inference it scores all groups using
    a linear transform of the current hidden input before any sparse FFN work.
    Calibration labels are exhaustive oracle subsets; gradients/dedicated
    full-model distillation are intentionally outside this diagnostic.
    """
    if not math.isfinite(ridge) or ridge <= 0:
        raise ValueError("ridge must be positive finite")
    mean=x_train.mean(axis=0,dtype=np.float64)
    std=x_train.std(axis=0,dtype=np.float64)
    std=np.maximum(std,1e-5)
    features=(x_train.astype(np.float64)-mean)/std
    features/=math.sqrt(features.shape[-1])
    # Intercept excluded from regularization by centering targets.
    intercept=memberships.mean(axis=0,dtype=np.float64)
    targets=memberships.astype(np.float64)-intercept
    # Dual ridge keeps the solve small for highly dimensional activations.
    kernel=features@features.T+ridge*np.eye(len(features))
    weights=features.T@np.linalg.solve(kernel,targets)
    return {"mean":mean,"std":std,"weights":weights,"intercept":intercept}


def predict_router(x,router):
    f=(x.astype(np.float64)-router["mean"])/router["std"]
    f/=math.sqrt(f.shape[-1])
    return f@router["weights"]+router["intercept"]


def _metrics(residual):
    residual=np.asarray(residual,dtype=np.float64)
    return {"mean":float(residual.mean()), "median":float(np.median(residual)),
            "p90":float(np.quantile(residual,.90)), "p95":float(np.quantile(residual,.95)),
            "max":float(residual.max()),"samples":len(residual),
            "under_0_1":float((residual<=.1).mean()),"under_0_25":float((residual<=.25).mean())}


def _split_indices(n,seed,train_idx=None,test_idx=None,train_count=None):
    if train_count is not None:
        raw=np.asarray(train_count)
        if raw.size != 1 or raw.dtype.kind not in "iu":
            raise ValueError("train_count must be one integer")
        train_count=int(raw.item())
        train_idx=np.arange(train_count)
        test_idx=np.arange(train_count,n)
    if train_idx is None and test_idx is None:
        order=np.random.default_rng(seed).permutation(n)
        cut=int(round(n*.75))
        train_idx,test_idx=order[:cut],order[cut:]
    if train_idx is None or test_idx is None:
        raise ValueError("Both train_idx and test_idx are required")
    train_idx,test_idx=np.asarray(train_idx),np.asarray(test_idx)
    if any(v.ndim!=1 or v.dtype.kind not in "iu" for v in (train_idx,test_idx)):
        raise ValueError("Train/test indices must be one-dimensional integer arrays")
    if len(train_idx)<8 or len(test_idx)<4:
        raise ValueError("Need >=8 train and >=4 held-out samples")
    if min(train_idx.min(),test_idx.min())<0 or max(train_idx.max(),test_idx.max())>=n:
        raise ValueError("Invalid row index")
    if len(set(train_idx))!=len(train_idx) or len(set(test_idx))!=len(test_idx) or set(train_idx)&set(test_idx):
        raise ValueError("Train/test sets must contain distinct disjoint indices")
    return train_idx,test_idx


def compact_dense_comparison(x,gate,up,down,train,test,ridge=1.0):
    """Compare a fixed-width dense SwiGLU with matched active MoE width.

    Salience is calibrated on train rows only. Optional down-projection ridge
    correction is an offline refit, not a claim about full-model retraining.
    """
    activated=silu(x @ gate.T) * (x @ up.T)
    dense=activated @ down.T
    denom=np.linalg.norm(dense,axis=-1).astype(np.float64)
    floor=max(float(np.median(denom))*1e-6,1e-12)
    denom=np.maximum(denom,floor)
    hidden,width=gate.shape[1],gate.shape[0]
    # Approximate relative importance of each channel's output contribution.
    # Cancellation/interactions mean this is a heuristic, not the global optimum.
    importance=((activated[train].astype(np.float64)/denom[train,None])**2).mean(axis=0)
    importance*=np.sum(down.astype(np.float64)**2,axis=0)
    def residual(output,indices):
        return np.linalg.norm(dense[indices].astype(np.float64)-output,axis=-1)/denom[indices]
    result=[]
    for keep in (width//2,width*3//4):
        first=np.arange(keep)
        salience=np.sort(np.argsort(-importance,kind="stable")[:keep])
        fixed_first=activated[test][:,first]@down[:,first].T
        fixed_salience=activated[test][:,salience]@down[:,salience].T
        # Fit a residual correction to selected down columns using dual ridge;
        # gate/up unchanged and no held-out signal enters the fit.
        a_train=activated[train][:,salience].astype(np.float64)
        a_test=activated[test][:,salience].astype(np.float64)
        d=down[:,salience].T.astype(np.float64)
        relative_a=a_train/denom[train,None]
        targets=(dense[train].astype(np.float64)-a_train@d)/denom[train,None]
        gram=relative_a@relative_a.T
        scale=max(float(np.diag(gram).mean()),1e-12)
        correction=relative_a.T@np.linalg.solve(gram+ridge*scale*np.eye(len(train)),targets)
        refit=a_test@(d+correction)
        result.append({
            "width":keep,"fraction_dense_FFN_width":keep/width,
            "parameters":3*hidden*keep,"parameters_removed_vs_dense":3*hidden*(width-keep),
            "held_out_error":{"first_channels":_metrics(residual(fixed_first,test)),
                              "calibration_salience":_metrics(residual(fixed_salience,test)),
                              "calibration_salience_down_ridge":_metrics(residual(refit,test))},
            "salience_selected_indices":salience.tolist(),
            "down_ridge":ridge,
            "limitations":"Single-layer output residual only; down correction is fitted on calibration rows, unproven on full-model generation. No latency evidence."
        })
    return result


def run_experiment(x,gate,up,down, *, seed=20261229,ridge=1.0,
                   train_idx=None,test_idx=None,train_count=None,
                   source_label="synthetic"):
    x,gate,up,down=_validate(x,gate,up,down)
    train,test=_split_indices(len(x),seed,train_idx,test_idx,train_count)
    report={"source":source_label,"seed":seed,"shape":{"samples":len(x),"hidden":gate.shape[1],"intermediate":gate.shape[0]},
            "split":{"train":len(train),"held_out":len(test),"provided":train_count is not None or train_idx is not None},
            "ridge":ridge,"metric":"Per-row L2 residual / max(L2 dense output, relative epsilon)",
            "modes":[],"warnings":[
                "One stateless FFN layer only. Residual error does not measure dialogue accuracy, model quality, downstream logits, cache consistency, or latency.",
                "Top-norm and exhaustive oracle need all group outputs and are upper-bound diagnostics, not deployable sparse routing.",
                "A learned router decides from the pre-FFN input only; a future runtime must apply routing before FFN execution, maintaining each attention/DeltaNet cache transition exactly once per token.",
                "This experiment tests untrained paired clones; pair specialization and end-to-end distillation are not covered."] }
    routers={}
    for groups in (4,8):
        c,dense=capture_contributions(x,gate,up,down,groups)
        full=c.sum(axis=1)
        all_rel=normalized_residual(c,np.ones((len(x),groups),np.float32),dense)
        report["modes"].append({
            "groups":groups,"stored_experts":groups*2,"active_experts":groups,
            "expert_width":gate.shape[0]//groups,"active_width":gate.shape[0],
            "fraction_dense_FFN_width":1.0,"route":"all_groups",
            "max_abs_dense_difference":float(np.max(np.abs(full-dense))),
            "held_out_error":_metrics(all_rel[test]),
        })
        for k in (groups//2,groups*3//4):
            masks=combinations(groups,k)
            target,target_idx=oracle_masks(c,masks)
            router=train_router(x[train],target[train],ridge)
            routers[f"g{groups}_k{k}"]=router
            prediction=_top_k(predict_router(x[test],router),k)
            ctest,dtest=c[test],dense[test]
            ctr,dtr=c[train],dense[train]
            # Fixed route chosen by minimum mean *relative* calibration error.
            losses=[float(normalized_residual(ctr,np.tile(m,(len(train),1)),dtr).mean()) for m in masks]
            fixed_id=int(np.argmin(losses))
            fixed=np.tile(masks[fixed_id],(len(test),1))
            random=masks[np.random.default_rng(seed+groups*101+k).integers(len(masks),size=len(test))]
            topnorm=_top_k(np.linalg.norm(ctest,axis=-1),k)
            routes={"learned_ridge":prediction,"fixed_calibration":fixed,"random":random,
                    "top_norm_oracle":topnorm,"exhaustive_oracle":target[test]}
            mode={"groups":groups,"stored_experts":groups*2,"active_experts":k,
                  "expert_width":gate.shape[0]//groups,"active_width":k*gate.shape[0]//groups,
                  "fraction_dense_FFN_width":k/groups,"route":"reduced",
                  "router_parameters":int(router["weights"].size+router["intercept"].size),
                  "fixed_group_indices":np.where(masks[fixed_id]>0)[0].tolist(),
                  "held_out_error":{key:_metrics(normalized_residual(ctest,v,dtest)) for key,v in routes.items()},
                  "learned_oracle_exact_subset":float((prediction==target[test]).all(axis=1).mean()),
                  "learned_group_selection_rate":prediction.mean(axis=0).tolist()}
            report["modes"].append(mode)
    report["compact_dense_baselines"]=compact_dense_comparison(x,gate,up,down,train,test,ridge)
    return report,routers


def synthetic_fixture(seed=20261229,rows=256,hidden=48,width=192):
    """Clustered deterministic synthetic fixture—not evidence of Qwen behavior."""
    if hidden%8 or width%8:
        raise ValueError("Synthetic hidden and width must be divisible by 8")
    rng=np.random.default_rng(seed)
    x=rng.normal(0,.15,(rows,hidden)).astype(np.float32)
    domains=rng.integers(0,8,size=rows)
    features=hidden//8
    for i,d in enumerate(domains):
        x[i,d*features:(d+1)*features]+=rng.normal(1.4,.4,features)
        sibling=(d+1)%8
        x[i,sibling*features:(sibling+1)*features]+=rng.normal(.7,.3,features)
    gate=rng.normal(0,.025,(width,hidden)).astype(np.float32)
    up=rng.normal(0,.025,(width,hidden)).astype(np.float32)
    part=width//8
    for g in range(8):
        for matrix in (gate,up):
            matrix[g*part:(g+1)*part,g*features:(g+1)*features]+=rng.normal(0,.45,(part,features))
    down=rng.normal(0,.1,(hidden,width)).astype(np.float32)
    return x,gate,up,down


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,help="Local non-pickled NPZ with x/gate/up/down")
    p.add_argument("--output",type=Path)
    p.add_argument("--router-out",type=Path,help="Optional learned router .npz coefficients (local research artifact)")
    p.add_argument("--seed",type=int,default=20261229)
    p.add_argument("--ridge",type=float,default=1.0)
    args=p.parse_args(argv)
    split={}
    if args.input:
        if args.input.stat().st_size>MAX_BYTES:
            raise ValueError("Input file is too large")
        with zipfile.ZipFile(args.input) as zipped:
            items=zipped.infolist()
            if len(items)>10 or len({i.filename for i in items})!=len(items) or sum(i.file_size for i in items)>MAX_BYTES:
                raise ValueError("NPZ entries exceed experiment limits")
        with np.load(args.input,allow_pickle=False) as archive:
            inputs=tuple(archive[n] for n in ("x","gate","up","down"))
            for key in ("train_idx","test_idx","train_count"):
                if key in archive:
                    split[key]=archive[key]
        source=f"captured activations: {args.input.name}"
    else:
        inputs=synthetic_fixture(args.seed)
        source="deterministic synthetic clustered SwiGLU fixture"
    report,routers=run_experiment(*inputs,seed=args.seed,ridge=args.ridge,source_label=source,**split)
    rendered=json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n"
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        if args.output.exists():
            raise FileExistsError("Refusing to overwrite experiment report")
        args.output.write_text(rendered,encoding="utf-8")
    if args.router_out:
        if args.router_out.exists():
            raise FileExistsError("Refusing to overwrite router artifact")
        np.savez_compressed(args.router_out,**{f"{mode}.{key}":v for mode,r in routers.items() for key,v in r.items()})
    print(rendered,end="")


if __name__=="__main__":
    main()
