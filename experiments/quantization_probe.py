"""Dense one-layer FFN quantization diagnostic; no quantized runtime/kernel.

Reference representations: per-row symmetric signed INT8 and row-major
grouped symmetric signed 4-bit (-7..7), FP32 scales, explicit nibble packing.
Clipped/rounded values dequantize to float32 for the same reference FFN.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from experiments.compact_ffn_probe import load_npz, validate, silu, forward, denominator, metrics, pick_channels, pack

@dataclass(frozen=True)
class Quantized:
    shape: tuple[int,int]
    bits: int
    group_size: int
    payload: np.ndarray
    scales: np.ndarray

    @property
    def nbytes(self):
        return self.payload.nbytes+self.scales.nbytes

def quantize(weight,bits,group_size=None):
    w=np.asarray(weight,dtype=np.float32)
    if w.ndim!=2 or min(w.shape)<1 or not np.isfinite(w).all():
        raise ValueError("Expected nonempty finite matrix")
    if bits not in (4,8) or type(bits) is not int:raise ValueError("bits must be 4 or 8")
    rows,cols=w.shape
    if bits==8:
        if group_size is not None: raise ValueError("INT8 mode is per row")
        group_size=cols
    elif type(group_size) is not int or not 2<=group_size<=1024 or group_size%2:
        raise ValueError("INT4 group size must be even and 2..1024")
    groups=(cols+group_size-1)//group_size
    padded=np.zeros((rows,groups*group_size),dtype=np.float32)
    padded[:,:cols]=w
    v=padded.reshape(rows,groups,group_size)
    bound=127 if bits==8 else 7
    peak=np.max(np.abs(v),axis=-1)
    # All-zero groups store scale=1, q=0; reject scale underflow otherwise.
    scale=np.where(peak==0,1,peak/bound).astype(np.float32)
    if np.any(scale<=0) or not np.isfinite(scale).all():raise ValueError("Scale under/overflow")
    q=np.clip(np.rint(v/scale[:,:,None]),-bound,bound).astype(np.int8)
    if bits==8:
        payload=q
    else:
        unsigned=(q.astype(np.int16)+8).astype(np.uint8)
        payload=unsigned[...,::2] | (unsigned[...,1::2]<<np.uint8(4))
    return Quantized((rows,cols),bits,group_size,np.ascontiguousarray(payload),np.ascontiguousarray(scale))

def dequantize(item):
    if item.bits==8:
        q=item.payload
    elif item.bits==4:
        packed=item.payload
        q=np.empty(packed.shape[:-1]+(packed.shape[-1]*2,),dtype=np.int8)
        q[...,::2]=(packed & np.uint8(15)).astype(np.int8)-8
        q[...,1::2]=(packed >> np.uint8(4)).astype(np.int8)-8
    else:raise ValueError("Unsupported bits")
    return np.ascontiguousarray((q.astype(np.float32)*item.scales[:,:,None]).reshape(item.shape[0],-1)[:,:item.shape[1]])

def tensor_metrics(source,decoded,q=None):
    a=source.astype(np.float64); delta=decoded.astype(np.float64)-a
    report={"shape":list(source.shape),"parameters":int(source.size),
            "relative_frobenius":float(np.linalg.norm(delta)/max(np.linalg.norm(a),1e-12)),
            "rmse":float(np.sqrt(np.mean(delta*delta))),"max_abs":float(np.max(np.abs(delta))),
            "bf16_source_payload_bytes":int(source.size*2)}
    if q is not None:
        report.update({"payload_bytes":q.payload.nbytes,"scale_bytes":q.scales.nbytes,"representation_bytes":q.nbytes,
                       "group_size":q.group_size,"scale_dtype":"float32","bits":q.bits})
    return report

def _measure_variant(x,y,denom,matrices,baseline,kind,bits=None,group_size=None):
    if bits is None:
        decoded=matrices; q=[None]*3
    else:
        q=[quantize(w,bits,group_size) for w in matrices]
        decoded=[dequantize(v) for v in q]
    predicted=forward(x,*decoded)
    original_count=sum(w.size for w in matrices)
    storage=sum(int(w.size*2) if v is None else v.nbytes for w,v in zip(matrices,q))
    payload=sum(int(w.size*2) if v is None else v.payload.nbytes for w,v in zip(matrices,q))
    scale_bytes=storage-payload
    return {"variant":kind,"parameters":int(original_count),"representation_bytes":storage,"payload_bytes":payload,"scale_bytes":scale_bytes,
            "bits_per_stored_parameter":8*storage/original_count,
            "relative_to_full_bf16_bytes":None,
            "vs_full_bf16_reference":metrics(y,predicted,denom),
            "vs_same_structure_bf16_reference":metrics(baseline,predicted,np.maximum(np.linalg.norm(baseline.astype(np.float64),axis=1),1e-12)),
            "tensors":{n:tensor_metrics(w,d,v) for n,w,d,v in zip(("gate","up","down"),matrices,decoded,q)}}

def probe(x,gate,up,down,train,test):
    x,gate,up,down,train,test=validate(x,gate,up,down,train,test)
    original=(gate,up,down)
    # Capture stores BF16 source values expanded exactly to float32.
    bf16_exact={n:bool(np.all((w.view(np.uint32)&np.uint32(0xffff))==0)) for n,w in zip(("gate","up","down"),original)}
    if not all(bf16_exact.values()):raise ValueError("Capture weights are not exact BF16-expanded float32")
    at=silu(x[train] @ gate.T)*(x[train] @ up.T)
    yt=at @ down.T
    # Only train activations/outputs determine salience and denominator floor.
    norm_train=denominator(yt,np.arange(len(yt)))
    keep=gate.shape[0]*3//4
    selected=pick_channels(at,down,keep,norm_train)
    compact=pack(gate,up,down,selected)
    test_x=x[test]; reference=forward(test_x,*original)
    floor=max(float(np.median(np.linalg.norm(yt.astype(np.float64),axis=1)))*1e-6,1e-12)
    denom=np.maximum(np.linalg.norm(reference.astype(np.float64),axis=1),floor)
    variants=[]
    for structure,matrices in (("full",original),("compact75",compact)):
        baseline=forward(test_x,*matrices)
        for name,bits,group in (("bf16",None,None),("int8_row",8,None),("int4_g32",4,32),("int4_g64",4,64)):
            row=_measure_variant(test_x,reference,denom,matrices,baseline,f"{structure}_{name}",bits,group)
            row["relative_to_full_bf16_bytes"]=row["representation_bytes"]/sum(w.size*2 for w in original)
            variants.append(row)
    return {"scope":"Actual captured layer FFN, BF16-expanded source, NumPy dequantized float32 math only. No kernels or runtime speed claim.",
            "hidden":int(x.shape[1]),"full_width":int(gate.shape[0]),"compact_width":int(keep),
            "rows":{"train":int(len(train)),"test":int(len(test))},"bf16_exact":bf16_exact,
            "compaction":"Fixed 75% width, train-only relative squared isolated output salience; no refit.",
            "representation":"Signed INT8 [-127,127] row scales FP32; INT4 [-7,7] encoded q+8, two nibbles/byte, group padding stored, FP32 scales. Counts exclude shape/format metadata.",
            "variants":variants,
            "limitations":["One captured FFN not full model; no task accuracy or generation speed measured.",
                           "No activation quantization, KV-cache quantization, mixed precision kernels or GGUF export.",
                           "Weights dequantized for computation; representation bytes not peak RAM or runtime footprint.",
                           "No raw weights, activations, selected indices, or per-prompt data reported."]}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture",type=Path); p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    report=probe(*load_npz(a.capture))
    report["capture_sha256"]=hashlib.sha256(a.capture.read_bytes()).hexdigest()
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    for r in report["variants"]:
        print(r["variant"],r["representation_bytes"],r["vs_full_bf16_reference"]["mean"],r["vs_full_bf16_reference"]["p95"],flush=True)

if __name__=="__main__":main()
