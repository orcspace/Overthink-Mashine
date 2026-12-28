"""Verified, text-only native Qwen3.5 export without loading model weights.

The source remains immutable. Only supported tied Qwen3.5 conditional-language
backbones are accepted; arbitrary modality deletion is not inferred.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
from pathlib import Path
import shutil
import time

from . import modelio
from .path_policy import portable_component

PREFIX="model.language_model."
TOKENIZER_FILES=("tokenizer.json","tokenizer_config.json","special_tokens_map.json","added_tokens.json",
                 "vocab.json","vocab.txt","merges.txt","tokenizer.model","spiece.model","chat_template.jinja",
                 "generation_config.json")
CHUNK=8*1024*1024


def sha_file(path:Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(CHUNK),b""):
            h.update(block)
    return h.hexdigest()


def tensor_chunks(record:dict):
    remaining=record["nbytes"]
    with Path(record["source"]).open("rb") as f:
        f.seek(record["data_offset"])
        while remaining:
            block=f.read(min(CHUNK,remaining))
            if not block:
                raise ValueError("Source tensor truncated")
            remaining-=len(block)
            yield block


def tensor_hash(record:dict)->str:
    h=hashlib.sha256()
    for chunk in tensor_chunks(record):h.update(chunk)
    return h.hexdigest()


def plan(source:Path)->dict:
    if not source.is_dir():
        raise ValueError("Select the native Qwen3.5 checkpoint directory")
    model=modelio.inspect_model(source)
    cfg=model["config"]
    text=cfg.get("text_config")
    if (model["format"]!="safetensors" or model["quantized"] or cfg.get("model_type")!="qwen3_5"
        or not isinstance(text,dict) or text.get("model_type")!="qwen3_5_text"
        or text.get("tie_word_embeddings") is not True or cfg.get("quantization_config") or text.get("quantization_config")):
        raise ValueError("Only native unquantized tied Qwen3.5 conditional→text export is supported")
    for field in ("num_hidden_layers","hidden_size","vocab_size","intermediate_size"):
        val=text.get(field)
        if isinstance(val,bool) or not isinstance(val,int) or val<1:
            raise ValueError("Invalid text config dimension: "+field)
    if text["num_hidden_layers"]>128:
        raise ValueError("Native text-only export layer limit exceeded")
    kept={};dropped={}
    for t in model["tensors"]:
        name=t["name"]
        if name.startswith(PREFIX):
            mapped="model."+name[len(PREFIX):]
            if mapped not in {"model.embed_tokens.weight","model.norm.weight"}:
                match=re.fullmatch(r"model\.layers\.(0|[1-9][0-9]*)\.(?:input_layernorm\.weight|post_attention_layernorm\.weight|mlp\.(?:gate_proj|up_proj|down_proj)\.weight|linear_attn\.(?:A_log|dt_bias|(?:conv1d|in_proj_a|in_proj_b|in_proj_qkv|in_proj_z|norm|out_proj)\.weight)|self_attn\.(?:q_norm|k_norm|q_proj|k_proj|v_proj|o_proj)\.weight)",mapped)
                if not match or int(match.group(1))>=text["num_hidden_layers"]:
                    raise ValueError("Unsupported native language tensor: "+name)
            if mapped in kept:raise ValueError("Ambiguous text tensor mapping")
            kept[mapped]=t
        elif name.startswith(("model.visual.","mtp.")):
            dropped[name]=t
        else:
            raise ValueError("Unrecognized source tensor family: "+name)
    embed=kept.get("model.embed_tokens.weight")
    expected=[text.get("vocab_size"),text.get("hidden_size")]
    if not embed or embed["shape"]!=expected or "model.norm.weight" not in kept:
        raise ValueError("Missing or incompatible tied embedding/norm")
    if kept["model.norm.weight"]["shape"] != [text["hidden_size"]]:
        raise ValueError("Incompatible final normalization")
    for i in range(text["num_hidden_layers"]):
        pre=f"model.layers.{i}."
        h,w=text["hidden_size"],text["intermediate_size"]
        expected_mlp={"mlp.gate_proj.weight":[w,h],"mlp.up_proj.weight":[w,h],"mlp.down_proj.weight":[h,w]}
        if any(pre+k not in kept or kept[pre+k]["shape"]!=shape for k,shape in expected_mlp.items()):
            raise ValueError("Missing or incompatible required decoder MLP at layer "+str(i))
    new_cfg=copy.deepcopy(text)
    new_cfg["architectures"]=["Qwen3_5ForCausalLM"]
    new_cfg["mtp_num_hidden_layers"]=0
    new_cfg["tie_word_embeddings"]=True
    return {"source":model,"kept":kept,"dropped":dropped,"new_config":new_cfg}


def export(source:Path,output:Path, *, revision:str|None=None)->dict:
    source=source.resolve(strict=True)
    if revision is not None and (len(revision)!=40 or any(c not in "0123456789abcdefABCDEF" for c in revision)):
        raise ValueError("Revision must be a full commit SHA")
    output=output.expanduser()
    if not portable_component(output.name):raise ValueError("Unsafe destination basename")
    out=output.parent.resolve(strict=True)/output.name
    if out==source or source in out.parents or out.exists() or out.is_symlink():
        raise FileExistsError("Choose a new directory outside the source checkpoint")
    start=time.monotonic()
    p=plan(source)
    # Only named benign tokenizer artifacts, not vision preprocessing or source code.
    source_files={Path(x) for x in p["source"]["files"]}
    for name in ("config.json","model.safetensors.index.json",*TOKENIZER_FILES):
        f=source/name
        if f.is_symlink():raise ValueError("Source sidecar symlink is not supported: "+name)
        if f.is_file():
            if f.stat().st_size>64*1024**2:raise ValueError("Source metadata too large: "+name)
            source_files.add(f)
    source_hashes={x.name:sha_file(x) for x in sorted(source_files)}
    out.mkdir()  # O_EXCL-like directory reservation, no pre-existing destination.
    identity=out.lstat().st_dev,out.lstat().st_ino
    try:
        (out/"config.json").write_text(json.dumps(p["new_config"],ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        for name in TOKENIZER_FILES:
            q=source/name
            if q.is_file():shutil.copyfile(q,out/name)
        src_tensor_hashes={}
        def rows():
            for name,t in p["kept"].items():
                h=hashlib.sha256()
                def hashed(t=t,h=h,name=name):
                    for chunk in tensor_chunks(t):
                        h.update(chunk)
                        yield chunk
                    src_tensor_hashes[name]=h.hexdigest()
                yield name,t["dtype"],t["shape"],hashed()
        modelio.write_safetensors(out/"model.safetensors",rows(),metadata={"format":"pt"})
        result=modelio.inspect_model(out)
        result_tensors={t["name"]:t for t in result["tensors"]}
        if set(result_tensors)!=set(p["kept"]):raise RuntimeError("Export inventory mismatch")
        for name,t in result_tensors.items():
            origin=p["kept"][name]
            if (t["dtype"],t["shape"],t["nbytes"])!=(origin["dtype"],origin["shape"],origin["nbytes"]) or tensor_hash(t)!=src_tensor_hashes[name]:
                raise RuntimeError("Export tensor mismatch: "+name)
        if any(x.is_symlink() or sha_file(x)!=source_hashes[x.name] for x in source_files):
            raise RuntimeError("Source checkpoint changed during export")
        sidecars={x.name:sha_file(x) for x in out.iterdir() if x.is_file() and x.name!="model.safetensors"}
        for name in TOKENIZER_FILES:
            if name in source_hashes and sidecars.get(name)!=source_hashes[name]:
                raise RuntimeError("Tokenizer sidecar mismatch: "+name)
        report={"scope":"Exact serialized text tensor mapping; native text-only runtime parity must be checked separately. Vision/MTP removed intentionally; no training.",
                "source_revision":revision,"source_hashes":source_hashes,"source_unchanged":True,
                "source_parameters":p["source"]["parameters"],"text_parameters":result["parameters"],
                "removed_parameters":sum(t["params"] for t in p["dropped"].values()),
                "source_tensors":p["source"]["tensor_count"],"text_tensors":result["tensor_count"],
                "removed_tensors":len(p["dropped"]),"verified_payloads":len(result_tensors),
                "all_kept_payloads_byte_exact":True,"tied_embedding_retained":True,
                "derivative_weight_sha256":sha_file(out/"model.safetensors"),"derivative_metadata_sha256":sidecars,
                "derivative_weight_bytes":(out/"model.safetensors").stat().st_size,
                "native_parity":"not_yet_measured","elapsed_seconds":time.monotonic()-start}
        if report["source_parameters"]-report["removed_parameters"]!=report["text_parameters"]:
            raise RuntimeError("Parameter accounting mismatch")
        with (out/"text-export-report.json").open("x",encoding="utf-8") as f:
            json.dump(report,f,indent=2,ensure_ascii=False)
        return report
    except Exception:
        # Trusted local directory: do not remove a directory visibly replaced
        # while export ran. Hostile concurrent FS operations are not sandboxed.
        try:
            st=out.lstat()
            if not out.is_symlink() and (st.st_dev,st.st_ino)==identity:shutil.rmtree(out)
        except FileNotFoundError:pass
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--revision")
    args=parser.parse_args()
    print(json.dumps(export(args.source,args.output,revision=args.revision),indent=2))


if __name__=="__main__":main()
