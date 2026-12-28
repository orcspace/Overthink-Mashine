"""Deterministic tiny native graph materialization proof, no model downloads.

This intentionally demonstrates model graph validity and cache consistency,
not semantic preservation after removing/reordering layers or compacting FFNs.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import tempfile

from overthink import graph_runtime, modelio, surgery, runtime


def run():
    import torch
    import transformers as tf
    torch.manual_seed(13)
    torch.set_num_threads(2)
    proof={"torch":torch.__version__,"transformers":tf.__version__,"device":"cpu","dtype":"float32",
           "source":"Tiny random native Transformer fixtures only (no downloaded weights)",
           "limitations":["No production checkpoint graph test","No training quality or Flash/CUDA performance evidence","Layer and compact-FFN edits intentionally alter function"],
           "models":[]}
    qcfg=tf.Qwen3_5TextConfig(vocab_size=128,hidden_size=32,intermediate_size=64,
        num_hidden_layers=4,num_attention_heads=4,num_key_value_heads=2,
        head_dim=16,linear_num_key_heads=2,linear_num_value_heads=2,
        linear_key_head_dim=16,linear_value_head_dim=16,
        layer_types=["linear_attention"]*3+["full_attention"],max_position_embeddings=512,
        tie_word_embeddings=True,rope_parameters={"rope_type":"default","rope_theta":10000.,
            "partial_rotary_factor":.5,"mrope_section":[1,1,2]})
    qcfg._attn_implementation="eager"
    models=[
        ("qwen3_5_text",tf.Qwen3_5ForCausalLM(qcfg).eval()),
        ("llama",tf.LlamaForCausalLM(tf.LlamaConfig(vocab_size=128,hidden_size=32,intermediate_size=64,
                num_hidden_layers=3,num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=512,
                tie_word_embeddings=True)).eval()),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        for label,original in models:
            base=root/(label+"-base")
            original.save_pretrained(base,safe_serialization=True)
            raw_config=(base/"config.json").read_bytes()
            names=[t["name"] for t in modelio.inspect_model(base)["tensors"]]
            prefix=next(n.split(".0.mlp.gate_proj.weight")[0] for n in names if n.endswith(".layers.0.mlp.gate_proj.weight"))
            if label=="qwen3_5_text":
                ops=[{"op":"layer_swap","prefix":prefix,"a":0,"b":3},
                     {"op":"layer_drop","prefix":prefix,"index":2},
                     {"op":"compact_ffn","prefix":prefix+".1.mlp","width":40},
                     {"op":"layer_clone","prefix":prefix,"index":1,"insert_at":3}]
            else:
                ops=[{"op":"layer_reorder","prefix":prefix,"order":[2,0,1]},
                     {"op":"layer_drop","prefix":prefix,"index":1},
                     {"op":"compact_ffn","prefix":prefix+".0.mlp","indices":list(range(32,64))}]
            candidate=root/(label+".safetensors")
            surgery.apply_operations(base,ops,candidate)
            report=graph_runtime.validate_graph_execution(candidate,base,[[1,5,9,13]],steps=3)
            report["fixture_model"]=label
            report["original_parameter_count"]=runtime._parameter_count(original)
            report["source_config_unchanged"]=(base/"config.json").read_bytes()==raw_config
            report["operations"]=ops
            proof["models"].append(report)
    proof["passed"]=all(r["passed"] and r["source_config_unchanged"] for r in proof["models"])
    return proof


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    report=run()
    rendered=json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n"
    if args.output:
        if args.output.exists():
            raise FileExistsError("Refusing to overwrite proof report")
        args.output.write_text(rendered,encoding="utf-8")
    print(rendered,end="")
    if not report["passed"]:
        raise SystemExit(1)


if __name__=="__main__":
    main()
