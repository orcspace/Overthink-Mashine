"""Switchback dual-width dense FFN diagnostic: shared full gate/up and two downs.

Physical structure retains all teacher channels, reordered so fast is a
contiguous prefix. Full uses original matching down columns; fast uses a
distinct calibrated down projection. Full numerical parity is approximate
under floating-point reordering, exact algebraically. This module does not
switch an autoregressive cache or claim full-model quality.
"""
from __future__ import annotations
import argparse
import json
from dataclasses import dataclass
from pathlib import Path
import numpy as np

from experiments.compact_ffn_probe import (
    calibration_choice,denominator,forward,load_npz,metrics,pick_channels,
    ridge_refit,pack,silu,
)


@dataclass
class SwitchbackFFN:
    gate_full: np.ndarray
    up_full: np.ndarray
    down_full: np.ndarray
    down_fast: np.ndarray

    @property
    def fast_width(self):
        return int(self.down_fast.shape[1])

    def execute(self, x, mode="full"):
        if mode=="full":
            return forward(x,self.gate_full,self.up_full,self.down_full)
        if mode=="fast":
            return forward(x,self.gate_full[:self.fast_width],self.up_full[:self.fast_width],self.down_fast)
        raise ValueError("Select full or fast")

    def counts(self):
        hidden=self.gate_full.shape[1]
        width=self.gate_full.shape[0]
        return {"stored":int(self.gate_full.size+self.up_full.size+self.down_full.size+self.down_fast.size),
                "full_active":int(3*hidden*width),
                "fast_active":int(3*hidden*self.fast_width),
                "additional_down_fast":int(self.down_fast.size),
                "fast_gate_is_view":bool(np.shares_memory(self.gate_full,self.gate_full[:self.fast_width])),
                "fast_up_is_view":bool(np.shares_memory(self.up_full,self.up_full[:self.fast_width]))}


def create_switchback(gate,up,down,retained,down_fast):
    gate,up,down,retained,down_fast=[np.asarray(a) for a in (gate,up,down,retained,down_fast)]
    if gate.ndim!=2 or up.shape!=gate.shape or down.shape!=gate.shape[::-1]:
        raise ValueError("Expected dense SwiGLU gate/up[W,H], down[H,W]")
    if (retained.ndim!=1 or retained.dtype.kind not in 'iu' or len(retained)==0
            or len(retained)>=gate.shape[0] or len(set(retained))!=len(retained)
            or min(retained)<0 or max(retained)>=gate.shape[0]):
        raise ValueError("Invalid retained channel index list")
    if down_fast.shape!=(gate.shape[1],len(retained)):
        raise ValueError("Fast down projection shape mismatch")
    if any(a.dtype!=gate.dtype for a in (up,down,down_fast)):
        raise ValueError("Projection dtype mismatch")
    # Keep caller's selected order first; sorted complement second.
    complement=np.setdiff1d(np.arange(gate.shape[0]),retained)
    permutation=np.concatenate([retained,complement])
    gf,uf,df=pack(gate,up,down,permutation)
    return SwitchbackFFN(gf,uf,df,np.ascontiguousarray(down_fast))


def probe(x,g,u,d,train,test,keep,seed=20261229):
    a=silu(x@g.T)*(x@u.T); y=a@d.T
    denom=denominator(y,train)
    choice=calibration_choice(a,y,d,train,keep,seed)["choice"]
    ids=pick_channels(a[train],d,keep,denom[train] if choice["salience"]=="relative" else None)
    compact=pack(g,u,d,ids)
    if choice["lambda"] is not None:
        compact=(compact[0],compact[1],ridge_refit(a[train][:,ids],y[train],compact[2],denom[train],choice["lambda"]))
    dual=create_switchback(g,u,d,ids,compact[2])
    full=dual.execute(x[test],"full")
    fast=dual.execute(x[test],"fast")
    compact_out=forward(x[test],*compact)
    return {"width":int(keep),"calibration_choice":choice,"counts":dual.counts(),
            "full_vs_dense":metrics(y[test],full,denom[test]),
            "full_vs_dense_max_abs":float(np.max(np.abs(y[test]-full))),
            "full_allclose_atol_rtol_5e_4":bool(np.allclose(y[test],full,atol=5e-4,rtol=5e-4)),
            "fast_vs_compact":metrics(compact_out,fast,denom[test]),
            "fast_vs_compact_max_abs":float(np.max(np.abs(compact_out-fast))),
            "fast_vs_dense_error":metrics(y[test],fast,denom[test])}


def architecture_counts():
    base=752393024; hidden=1024; width=3584; fast=2688; layers=22
    down_fast=layers*hidden*fast
    reduction=layers*3*hidden*(width-fast)
    return {"basis":"Qwen3.5 text backbone only; tied embeddings counted once; no vision/MTP/ASR/TTS/loop.",
            "layers":layers,"base_text_unique":base,
            "extra_stored_down_fast":down_fast,
            "switchback_stored_text":base+down_fast,
            "full_nominal_active_text":base,
            "fast_nominal_active_text":base-reduction,
            "additional_optional_shared_loop":1180673,
            "switchback_plus_optional_loop_stored":base+down_fast+1180673}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    args=p.parse_args()
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1,user_api="blas"):
        x,g,u,d,tr,te=load_npz(args.input)
        result={"source":args.input.name,"split":{"calibration":len(tr),"held_out":len(te)},
                "real_layer_modes":[probe(x,g,u,d,tr,te,int(g.shape[0]*k/4)) for k in (3,2)],
                "architecture_counts":architecture_counts(),
                "limits":["Single real FFN layer only; no fully calibrated switchback model",
                    "Full mode exact algebraically; floating summation order can differ",
                    "Fast mode shares contiguous gate/up rows, separate down; stored count excludes non-weight metadata",
                    "A switch to Full on prior Fast-conditioned cache is not pristine dense replay; transactional checkpoint and re-prefill required for clean exact fallback",
                    "No runtime GPU/voice/quality claims"]}
    with args.output.open("x",encoding="utf-8") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
    print(json.dumps(result,indent=2))
