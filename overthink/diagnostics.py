"""Deterministic bounded rank-two matrix diagnostics; never full large read."""
from __future__ import annotations
import math
from pathlib import Path
import numpy as np
from . import modelio

MAX_AXIS=64
SAFE_DTYPES={"BOOL","U8","I8","I16","U16","I32","U32","F16","BF16","F32","F64"}

def _indices(size,maximum):
    n=min(size,maximum)
    if n==1:return [size//2]
    # Integer arithmetic avoids float precision loss for extreme dimensions.
    return [i*(size-1)//(n-1) for i in range(n)]

def _runs(indices):
    lo=hi=indices[0]
    for i in indices[1:]:
        if i==hi+1:hi=i
        else:
            yield lo,hi+1
            lo=hi=i
    yield lo,hi+1

def _read_sample(t,rows,cols,approximate):
    total=0; blocks=0
    result=np.empty((len(rows),len(cols)),dtype=np.float64)
    width=t["shape"][1]
    if approximate:
        # Each selected quant block is decoded once per row. Group padding
        # cannot leak because modelio validates tensor storage and alignment.
        for ri,r in enumerate(rows):
            cache={}
            for ci,c in enumerate(cols):
                flat=r*width+c; block=flat//32
                if block not in cache:
                    values,nblocks,nbytes=modelio._gguf_dequant_sample(t,block*32,32)
                    cache[block]=values;total+=nbytes;blocks+=nblocks
                result[ri,ci]=cache[block][flat%32]
    else:
        # Only adjacent selected columns are coalesced; a sparse grid cannot
        # cause a large intervening span to be read. One handle per tensor.
        with Path(t["source"]).open("rb") as f:
            for ri,r in enumerate(rows):
                ci=0
                for lo,hi in _runs(cols):
                    offset,nbytes=modelio._range(t,r*width+lo,hi-lo)
                    if f.seek(offset)!=offset:raise modelio.ModelFormatError("Unable to seek matrix sample")
                    data=f.read(nbytes)
                    if len(data)!=nbytes:raise modelio.ModelFormatError("Tensor changed or truncated")
                    result[ri,ci:ci+hi-lo]=modelio._decode(data,t["dtype"]).astype(np.float64)
                    total+=nbytes;ci+=hi-lo
    return result,total,blocks

def _rms(v):
    finite=v[np.isfinite(v)]
    if not finite.size:return None
    mx=float(np.max(np.abs(finite)))
    if mx==0:return 0.0
    # RMS of scaled finite values <=1 prevents overflow even with F64.
    return float(np.sqrt(np.mean((finite/mx)**2))*mx)

def matrix_diagnostics(path,name,max_rows=32,max_cols=32):
    if any(type(n) is not int or not 1<=n<=MAX_AXIS for n in (max_rows,max_cols)):
        raise modelio.ModelFormatError(f"Matrix sample axes must be 1..{MAX_AXIS}")
    model,t=modelio._tensor(path,name)
    if len(t["shape"])!=2 or min(t["shape"])<1:
        raise modelio.ModelFormatError("Matrix diagnostics require a nonempty rank-2 tensor")
    approximate=model["format"]=="gguf" and t["dtype"] in modelio.GGUF_DEQUANT_SAMPLE
    if (model["format"] not in ("safetensors","gguf") or not t["readable"]
        or not (t["dtype"] in SAFE_DTYPES or approximate)):
        raise modelio.ModelFormatError("Matrix diagnostics unsupported for this format/dtype; no lossy 64-bit integer, complex, float8 or full ONNX materialization")
    row_indices=_indices(t["shape"][0],max_rows)
    col_indices=_indices(t["shape"][1],max_cols)
    a,bytes_read,blocks_read=_read_sample(t,row_indices,col_indices,approximate)
    finite=np.isfinite(a); finite_count=int(finite.sum()); sample_count=int(a.size)
    zero_count=int(np.sum(a==0))
    singular_values=effective_rank=None
    spectrum_overflow=False
    if finite.all():
        scale=float(np.max(np.abs(a)))
        if scale==0:
            singular_values=[0.0]*min(a.shape);effective_rank=0.0
        else:
            # Entropic effective rank is defined on normalized singular values,
            # not numerical matrix rank. Analyze the sampled matrix only.
            try:
                sv=np.linalg.svd(a/scale,compute_uv=False)
            except np.linalg.LinAlgError as exc:
                raise modelio.ModelFormatError("Sample SVD did not converge") from exc
            probs=sv[sv>0]/sv.sum()
            effective_rank=float(np.exp(-np.sum(probs*np.log(probs))))
            with np.errstate(over="ignore",invalid="ignore"):
                actual=sv*scale
            singular_values=[float(v) if math.isfinite(float(v)) else None for v in actual]
            spectrum_overflow=any(v is None for v in singular_values)
    sampled=sample_count!=t["params"]
    limitations=["Grid coordinates are evenly spaced along each axis (integer endpoint spacing). RMS uses finite values only; sparsity counts zeros divided by all sampled values.",
                 "Singular values and entropy effective rank describe only the sampled matrix, not the entire tensor unless full scope. No model task quality or runtime claim."]
    if not finite.all():
        limitations.append("Nonfinite values present; singular spectrum and effective rank omitted rather than imputing values.")
    if spectrum_overflow:
        limitations.append("Singular values beyond finite Float64 range are null; effective rank was computed on scaled values.")
    if approximate:
        limitations.append("GGUF values are approximate Float32 reconstruction of stored quantized blocks; original values are not recoverable.")
    return {"name":t["name"],"shape":t["shape"],"dtype":t["dtype"],"format":model["format"],
            "sampled_shape":list(a.shape),"row_indices":row_indices,"col_indices":col_indices,
            "row_rms":[_rms(row) for row in a],"col_rms":[_rms(col) for col in a.T],
            "singular_values":singular_values,"effective_rank":effective_rank,"sparsity":zero_count/sample_count,
            "nonfinite_count":sample_count-finite_count,"finite_count":finite_count,"zero_count":zero_count,
            "sample_count":sample_count,"sampled":sampled,"approximate":approximate,
            "scope":"bounded_subsample" if sampled else "full","bytes_read":bytes_read,
            "blocks_read":blocks_read if approximate else None,"limitations":limitations}
