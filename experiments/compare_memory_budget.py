"""Analytical raw-weight + cache comparison of two actual pinned text-core configurations.

This counts logical tensors, not allocator capacity, runtime peak memory, fit,
latency, or quality. Source counts must be supplied from verified exports.
"""
from __future__ import annotations
import argparse,hashlib,json,math
from pathlib import Path
from experiments.hybrid_budget import budget


def compare(hybrid_cfg,dense_cfg,hybrid_params,dense_params,contexts,kv_bytes=2,gdn_state_bytes=4,conv_bytes=2):
    hc=hybrid_cfg.get("text_config",hybrid_cfg)
    dc=dense_cfg.get("text_config",dense_cfg)
    h=budget(hc,contexts,fast_width=min(2688,hc["intermediate_size"]),text_params=hybrid_params,
             kv_bytes=kv_bytes,state_bytes=gdn_state_bytes,conv_bytes=conv_bytes)
    if dc.get("use_sliding_window",False):
        raise ValueError("Full-attention formula not valid for sliding-window cache")
    slope_dense=dc["num_hidden_layers"]*2*dc["num_key_value_heads"]*dc["head_dim"]*kv_bytes
    slope_hybrid=h["kv_bytes_per_token_all_full_attention_layers"]
    fixed=h["cache"][0]["conv_bytes"]+h["cache"][0]["gdn_state_bytes"]
    wh=hybrid_params*2;wd=dense_params*2
    result=[]
    for row in h["cache"]:
        n=row["context_tokens"];d=slope_dense*n
        result.append({"tokens":n,"hybrid_cache_bytes":row["one_cache_total_bytes"],"dense_cache_bytes":d,
            "hybrid_weights_plus_single_cache":wh+row["one_cache_total_bytes"],"dense_weights_plus_single_cache":wd+d,
            "hybrid_weights_plus_two_caches":wh+2*row["one_cache_total_bytes"],"dense_weights_plus_two_caches":wd+2*d})
    crossings={}
    for copies in (1,2):
        den=copies*(slope_dense-slope_hybrid)
        crossings[str(copies)]=math.floor((wh-wd+copies*fixed)/den)+1 if den>0 else None
    return {"scope":"Analytical only: BF16 raw deduplicated text weights, batch1, unquantized BF16/FP16 KV/conv and assumed FP32 GDN recurrent tensors. No CUDA/Metal measurements, allocator/workspace/ASR/TTS/vision/MTP/scratch excluded.",
            "hybrid_params":hybrid_params,"dense_params":dense_params,"hybrid_raw_weight_bytes":wh,"dense_raw_weight_bytes":wd,
            "hybrid_fixed_state_bytes":fixed,"hybrid_kv_bytes_per_token":slope_hybrid,"dense_kv_bytes_per_token":slope_dense,
            "dense_to_hybrid_kv_growth_ratio":slope_dense/slope_hybrid,
            "first_context_length_hybrid_raw_total_smaller":crossings,"rows":result}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("hybrid_config",type=Path);p.add_argument("dense_config",type=Path)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    h=a.hybrid_config.read_bytes();d=a.dense_config.read_bytes()
    hashes={"Qwen3.5":hashlib.sha256(h).hexdigest(),"Qwen3":hashlib.sha256(d).hexdigest()}
    # The CLI's fixed verified weight counts are meaningful only for these
    # two exact sources. The compare() function accepts other explicit counts.
    if hashes!={"Qwen3.5":"b90b86f35c8e6925ef74ee04d0e758f0a845c83a42089ad82bbaa948de9b4204",
                "Qwen3":"660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd"}:
        raise ValueError("This pinned comparison requires the verified source configs")
    r=compare(json.loads(h),json.loads(d),752393024,596049920,[512,1024,2048,4096,8192,16384,32768])
    r["source_config_sha256"]=hashes
    r["source_revisions"]={"Qwen3.5":"2fc06364715b967f1860aea9cf38778875588b17","Qwen3":"c1899de289a04d12100db370d81485cdf75e47ca"}
    out=json.dumps(r,indent=2)+"\n"
    if a.output:
        if a.output.exists():raise FileExistsError(a.output)
        a.output.write_text(out)
    print(out)


if __name__=="__main__":main()
