"""Transparent analytical memory/MAC budget for a Qwen3.5-style hybrid decoder.

Not a benchmark. Counts explicit weight and cache tensors only, not allocator,
temporary kernel buffers, tokenizer, vision, audio, hidden activations or runtime.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def budget(config: dict, contexts: list[int], *, batch: int = 1, kv_bytes: int = 2,
           conv_bytes: int = 2, state_bytes: int = 4, fast_width: int = 2688,
           text_params: int = 752393024) -> dict:
    cfg = config.get("text_config", config)
    kinds = cfg["layer_types"]
    full = kinds.count("full_attention")
    linear = kinds.count("linear_attention")
    if full+linear != len(kinds) or len(kinds) != cfg["num_hidden_layers"]:
        raise ValueError("unknown layer or layer count")
    if any(not isinstance(n,int) or isinstance(n,bool) or n<1 for n in (batch,kv_bytes,conv_bytes,state_bytes,*contexts,text_params)):
        raise ValueError("positive integral dimensions/copy widths required")
    hidden=cfg["hidden_size"]; width=cfg["intermediate_size"]
    selected=len(kinds)-2
    if not 0 < fast_width <= width or selected<0:
        raise ValueError("fast width/layer selection invalid")
    key_dim=cfg["linear_num_key_heads"]*cfg["linear_key_head_dim"]
    val_dim=cfg["linear_num_value_heads"]*cfg["linear_value_head_dim"]
    conv_shape=[batch,2*key_dim+val_dim,cfg["linear_conv_kernel_dim"]]
    recur_shape=[batch,cfg["linear_num_value_heads"],cfg["linear_key_head_dim"],cfg["linear_value_head_dim"]]
    conv=linear*conv_bytes
    for n in conv_shape: conv*=n
    state=linear*state_bytes
    for n in recur_shape: state*=n
    kv_per_token=full*2*batch*cfg["num_key_value_heads"]*cfg["head_dim"]*kv_bytes
    fast_removed=selected*3*hidden*(width-fast_width)
    extra=selected*hidden*fast_width
    cache=[]
    for n in contexts:
        total=state+conv+n*kv_per_token
        cache.append({"context_tokens":n,"kv_bytes":n*kv_per_token,"conv_bytes":conv,"gdn_state_bytes":state,
                      "one_cache_total_bytes":total,"two_independent_cache_total_bytes":2*total})
    return {"scope":"Analytical tensor allocation only, not measured runtime/RSS/VRAM/FLOP or latency. Assumes contiguous cache tensors, one state per GDN layer and unquantized KV. Backend may use different dtypes/layouts or allocate extra scratch.",
            "assumptions":{"batch":batch,"kv_bytes_per_element":kv_bytes,"conv_bytes_per_element":conv_bytes,
                           "gdn_state_bytes_per_element":state_bytes,"middle_ffns":selected,"fast_width":fast_width},
            "linear_layers":linear,"full_attention_layers":full,"gdn_conv_shape_per_layer":conv_shape,
            "gdn_recurrent_shape_per_layer":recur_shape,"kv_bytes_per_token_all_full_attention_layers":kv_per_token,
            "cache":cache,"weights": {"dense_text_params":text_params,"switchback_stored_text_params":text_params+extra,
                        "fast_nominal_text_params":text_params-fast_removed,
                        "dense_bf16_raw_bytes":text_params*2,"switchback_bf16_raw_bytes":(text_params+extra)*2,
                        "compact_bf16_raw_bytes":(text_params-fast_removed)*2},
            "macs_per_generated_token":{"dense_ffn_only":len(kinds)*3*hidden*width,
                        "fast_ffn_only":len(kinds)*3*hidden*width-fast_removed,
                        "saved_ffn_only":fast_removed,"dense_lm_head_only":hidden*cfg["vocab_size"],
                        "note":"One multiply-accumulate per weight in each FFN projection or final logit projection; no embedding lookup/Mixer/attention costs, no speculative verification. Omitting LM head for a decision-only prefix is not complete-model generation."}}


def main():
    a=argparse.ArgumentParser()
    a.add_argument("config",type=Path)
    a.add_argument("--output",type=Path)
    a.add_argument("--revision",default=None,help="Local checkpoint revision, if independently verified")
    p=a.parse_args()
    raw=p.config.read_bytes()
    cfg=json.loads(raw)
    report=budget(cfg,[128,512,1024,2048,4096,8192,16384,32768])
    report["source_config_sha256"]=hashlib.sha256(raw).hexdigest()
    report["source_revision"]=p.revision
    output=json.dumps(report,indent=2)+"\n"
    if p.output:p.output.write_text(output)
    print(output)

if __name__=="__main__":
    main()
