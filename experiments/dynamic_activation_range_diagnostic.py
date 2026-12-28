"""Tiny mechanism probe of dynamic CPU quantization batch/range sensitivity.

Not causal proof about the full model. Same Linear, same first row, additional
outlying row only changes activation quantizer's range.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path

def run():
    import torch
    torch.manual_seed(2026);torch.set_num_threads(1)
    dense=torch.nn.Sequential(torch.nn.Linear(16,8,bias=False)).eval()
    x=torch.linspace(-.8,.8,16).view(1,-1)
    other=torch.linspace(-80,80,16).view(1,-1)
    import copy
    quant=torch.ao.quantization.quantize_dynamic(copy.deepcopy(dense),{torch.nn.Linear},dtype=torch.qint8)
    reference=copy.deepcopy(dense)
    with torch.no_grad():
        r1=dense(x);r2=dense(torch.cat((x,other)))[:1]
        q1=quant(x);q2=quant(torch.cat((x,other)))[:1]
        reference[0].weight.copy_(quant[0].weight().dequantize())
        w1=reference(x);w2=reference(torch.cat((x,other)))[:1]
    return {"scope":"Synthetic native PyTorch CPU Linear only. Identical first-row input and weights, one additional outlier row in batched input. Numerical mechanism example, not causal proof of full-model decode mismatch or speed.",
            "torch":torch.__version__,"backend":torch.backends.quantized.engine,"input_width":16,"output_width":8,
            "dense_same_row_max_abs":float((r1-r2).abs().max()),
            "dynamic_int8_same_row_max_abs":float((q1-q2).abs().max()),
            "fixed_weight_only_dequant_same_row_max_abs":float((w1-w2).abs().max()),
            "dynamic_diff_observed":not bool(torch.allclose(q1,q2,atol=1e-4,rtol=1e-4))}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path);a=p.parse_args()
    r=run();s=json.dumps(r,indent=2)+"\n"
    if a.output:
        if a.output.exists():raise FileExistsError(a.output)
        a.output.write_text(s)
    print(s)

if __name__=="__main__":main()
