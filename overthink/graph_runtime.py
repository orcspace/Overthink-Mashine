"""Native, explicit graph adapter for supported layer and compact-FFN derivatives.

This never interprets arbitrary checkpoint Python or runs remote model code.
A graph materialization is a local inference graph backed by exact derivative
weights. Layer edits change network semantics; cached-vs-fresh consistency is
a correctness gate, *not* parity with the original or quality certification.
"""
from __future__ import annotations

import copy
import hashlib
import inspect
import json
import re
from pathlib import Path
from typing import Any

from . import modelio, runtime, surgery

SUPPORTED_GRAPH_TYPES = {
    "qwen3_5_text": ("Qwen3_5TextConfig","Qwen3_5ForCausalLM"),
    "qwen3_5": ("Qwen3_5Config","Qwen3_5ForConditionalGeneration"),
    "qwen2": ("Qwen2Config","Qwen2ForCausalLM"),
    "qwen3": ("Qwen3Config","Qwen3ForCausalLM"),
    "llama": ("LlamaConfig","LlamaForCausalLM"),
}
GRAPH_OPS = {"layer_swap","layer_drop","layer_clone","layer_reorder","compact_ffn"}
VALUE_OPS = {"scale","add_scalar","zero","set_slice","replace"}
FLOAT_DTYPES = {"F16","BF16","F32","F64"}
MAX_GRAPH_LAYERS = 128
MAX_GRAPH_PARAMETERS = 1_500_000_000


def available_graph_capabilities() -> dict[str,Any]:
    return {"runtime_available":runtime.available_capabilities()["runtime_available"],
            "supported_model_types":sorted(SUPPORTED_GRAPH_TYPES),
            "operations":sorted(GRAPH_OPS),"value_ops":sorted(VALUE_OPS),
            "cache_validation":"multi-step candidate cached decode against candidate full-prefix forward",
            "limitations":[
                "Only explicitly supported native model families and graph transforms",
                "No grouped-MoE mixed with whole-layer/compact graph edits",
                "Qwen full variant leaves vision graph unchanged; graph execution probe is text-only",
                "Qwen MTP head is excluded from native inference and is not architecture-validated",
                "Source config immutable; derived config lives in memory with per-layer FFN widths",
                "No arbitrary remote code, quantized graph loading, training or quality guarantee"]}


def _canonical_hash(obj:dict) -> str:
    data=json.dumps(obj,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def _native_name(serialized:str, model_type:str)->str:
    # Qwen3.5 text-only checkpoints may retain language_model nesting in
    # serialization. This known translation mirrors the native grouped adapter.
    if model_type=="qwen3_5_text" and serialized.startswith("model.language_model."):
        return "model."+serialized[len("model.language_model."):]
    return serialized


def _check_device(device:str,dtype:str):
    torch=runtime._require("torch")
    if dtype not in ("float32","float16","bfloat16"):
        raise ValueError("Choose floating dtype: float32/float16/bfloat16")
    if device!="cpu" and not re.fullmatch(r"cuda(?::[0-9]+)?",device):
        raise ValueError("Choose cpu or cuda[:index]")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise runtime.RuntimeUnavailable("CUDA unavailable")
    if device=="cpu" and dtype=="float16":
        raise runtime.RuntimeUnavailable("Use float32/bfloat16 on CPU")
    return torch


def _fingerprint_source(source_info:dict,manifest:dict) -> None:
    # The source config and all original weight shards must match the snapshot
    # used by the surgery. Neither a manifest path nor its source label grants
    # authority to load any other checkpoint.
    expected=manifest.get("source_fingerprints")
    if not isinstance(expected,list) or not expected:
        raise ValueError("Graph derivative requires source shard fingerprints")
    indexed={}
    for item in expected:
        if not isinstance(item,dict) or not isinstance(item.get("name"),str) or item["name"] in indexed:
            raise ValueError("Invalid source fingerprint record")
        indexed[item["name"]]=item
    actual_files=[Path(p) for p in source_info["files"]]
    if set(indexed)!={p.name for p in actual_files}:
        raise ValueError("Source shard names differ from surgery manifest")
    for path in actual_files:
        item=indexed[path.name]
        if path.stat().st_size!=item.get("bytes") or runtime._sha256(path)!=item.get("sha256"):
            raise ValueError(f"Source fingerprint mismatch: {path.name}")
    if manifest.get("source_config_canonical_sha256")!=_canonical_hash(source_info.get("config",{})):
        raise ValueError("Source config fingerprint mismatch")


def _verified_plan(candidate:Path,base:Path,mp:Path):
    if candidate.suffix.lower()!=".safetensors" or not candidate.is_file() or candidate.is_symlink():
        raise ValueError("Expected a regular local Safetensors derivative")
    if not base.is_dir():
        raise ValueError("Base model directory with trusted native config required")
    manifest=runtime._safe_json(mp)
    if manifest.get("schema_version")!=1 or manifest.get("validation")!="export_metadata_verified":
        raise ValueError("Missing supported verified-export manifest")
    if not isinstance(manifest.get("output_sha256"),str) or runtime._sha256(candidate)!=manifest["output_sha256"]:
        raise ValueError("Derivative SHA-256 mismatch")
    ops=manifest.get("operations")
    if not isinstance(ops,list) or not ops:
        raise ValueError("Manifest operations list missing")
    if any(not isinstance(op,dict) or op.get("op") not in GRAPH_OPS|VALUE_OPS for op in ops):
        raise runtime.RuntimeUnavailable("Graph adapter accepts only layer/compact-FFN and shape-preserving value edits; mixed grouped MoE/rename/split/merge unsupported")
    if not any(op["op"] in GRAPH_OPS for op in ops):
        raise ValueError("No graph operation present")
    source_info=modelio.inspect_model(base)
    if source_info.get("format")!="safetensors":
        raise ValueError("Graph runtime requires original Safetensors weights")
    _fingerprint_source(source_info,manifest)
    # Recompute structural plan from the trusted explicit base and op list.
    # Reject independently modified manifest graph_edits/tensor metadata.
    plan=surgery.dry_run(base,ops)
    for key in ("parameters","tensor_count","graph_edits","edits","structural"):
        if manifest.get(key)!=plan.get(key):
            raise ValueError(f"Manifest {key} differs from reconstructed surgery plan")
    if any(op["op"]=="replace" and op.get("allow_shape_change") is True for op in ops):
        raise runtime.RuntimeUnavailable("Shape-changing replacement is outside the native graph adapter")
    actual=modelio.inspect_model(candidate)
    expected={t["name"]:(t["dtype"],t["shape"],t["nbytes"]) for t in plan["tensors"]}
    observed={t["name"]:(t["dtype"],t["shape"],t["nbytes"]) for t in actual["tensors"]}
    if expected!=observed:
        raise ValueError("Derivative tensor metadata differs from reconstructed plan")
    if actual["parameters"]>MAX_GRAPH_PARAMETERS:
        raise runtime.RuntimeUnavailable("Graph derivative exceeds current 1.5B serialized-parameter safety limit")
    return manifest,source_info,actual,plan


def _patch_config(source_info:dict,plan:dict):
    cfg=copy.deepcopy(source_info["config"])
    kind=cfg.get("model_type")
    if kind not in SUPPORTED_GRAPH_TYPES:
        raise runtime.RuntimeUnavailable(f"Unsupported native graph model_type {kind!r}")
    if cfg.get("quantization_config") or cfg.get("auto_map"):
        raise runtime.RuntimeUnavailable("Quantized or custom-code base configs unsupported")
    text=cfg.get("text_config") if kind=="qwen3_5" else cfg
    if not isinstance(text,dict):
        raise ValueError("Native text configuration missing")
    if text.get("quantization_config") or text.get("auto_map"):
        raise runtime.RuntimeUnavailable("Quantized or custom-code text config unsupported")
    graphs=plan.get("graph_edits",[])
    if len(graphs)>1:
        raise runtime.RuntimeUnavailable("Only a single text decoder graph can be remapped")
    expected_prefix="model.language_model.layers" if kind=="qwen3_5" else "model.layers"
    if graphs:
        g=graphs[0]
        if _native_name(g["prefix"],kind)!=expected_prefix:
            raise runtime.RuntimeUnavailable("Remapped prefix not native text decoder")
        count=g["final_count"]
        if isinstance(count,bool) or not isinstance(count,int) or not 1<=count<=MAX_GRAPH_LAYERS:
            raise ValueError("Invalid derived layer count")
        text["num_hidden_layers"]=count
        types=g["final_layer_types"]
        if kind in ("qwen3_5","qwen3_5_text"):
            if len(types)!=count or any(t not in ("linear_attention","full_attention") for t in types):
                raise ValueError("Hybrid Qwen layer types missing or unsupported")
            # Native Qwen cache layout derives from this exact sequence.
            text["layer_types"]=list(types)
        elif "layer_types" in text and isinstance(text["layer_types"],list):
            if len(types)!=count or any(t=="unknown" for t in types):
                raise ValueError("Cannot infer native layer types")
            text["layer_types"]=list(types)
    if not isinstance(text.get("num_hidden_layers"),int) or isinstance(text["num_hidden_layers"],bool) or not 1<=text["num_hidden_layers"]<=MAX_GRAPH_LAYERS:
        raise ValueError("Invalid native layer count")
    # Defensive bounds before any constructor. State-key/shape meta preflight
    # below catches mismatches in the rest of the source configuration.
    for key,max_value in (("hidden_size",4096),("intermediate_size",32768),("vocab_size",300000),("num_attention_heads",128)):
        value=text.get(key)
        if isinstance(value,bool) or not isinstance(value,int) or not 1<=value<=max_value:
            raise runtime.RuntimeUnavailable(f"Native {key} exceeds supported graph adapter limits")
    return cfg,kind,expected_prefix


def _serialized_mapping(actual,model_type):
    names={_native_name(t["name"],model_type): t for t in actual["tensors"]}
    if len(names)!=len(actual["tensors"]):
        raise ValueError("Ambiguous native/serialized tensor names")
    return names


def _compact_widths(names,kind,prefix,count,source_cfg):
    text=source_cfg["text_config"] if kind=="qwen3_5" else source_cfg
    hidden=text["hidden_size"]
    widths={}
    for i in range(count):
        stem=f"{prefix}.{i}.mlp."
        keys=[stem+k+"_proj.weight" for k in ("gate","up","down")]
        if any(k not in names for k in keys):
            raise runtime.RuntimeUnavailable(f"Native decoder layer {i} lacks bias-free SwiGLU projections")
        gate,up,down=[names[k] for k in keys]
        if (len(gate["shape"])!=2 or gate["shape"]!=up["shape"] or gate["shape"][1]!=hidden
                or down["shape"]!=[hidden,gate["shape"][0]] or
                any(t["dtype"] not in FLOAT_DTYPES for t in (gate,up,down))):
            raise ValueError(f"Inconsistent native SwiGLU shapes at layer {i}")
        width=gate["shape"][0]
        if not 1<=width<=32768:
            raise ValueError("Per-layer compact FFN width exceeds supported limit")
        widths[i]=width
    return widths


def _construct(tf,raw_cfg,kind,prefix,widths,device=None):
    cfg_cls_name,model_cls_name=SUPPORTED_GRAPH_TYPES[kind]
    cfg_cls=getattr(tf,cfg_cls_name,None)
    model_cls=getattr(tf,model_cls_name,None)
    if cfg_cls is None or model_cls is None:
        raise runtime.RuntimeUnavailable(f"Transformers lacks native {kind} classes")
    config=cfg_cls.from_dict(copy.deepcopy(raw_cfg))
    config._attn_implementation="eager"
    text_cfg=getattr(config,"text_config",config)
    text_cfg._attn_implementation="eager"
    model=model_cls(config)
    # Native construction allocates modules and cache layer_idx consistently
    # with the patched sequence; do not reuse stale layer objects.
    for i,width in widths.items():
        layer=model.get_submodule(f"{prefix}.{i}")
        mlp=layer.mlp
        if mlp.gate_proj.weight.shape[0]==width:
            continue
        cls=type(mlp)
        parameters=inspect.signature(cls).parameters
        layer_cfg=copy.deepcopy(text_cfg)
        layer_cfg.intermediate_size=width
        if "intermediate_size" in parameters:
            replacement=cls(layer_cfg,intermediate_size=width)
        else:
            replacement=cls(layer_cfg)
        if tuple(replacement.gate_proj.weight.shape)!=(width,text_cfg.hidden_size) or tuple(replacement.down_proj.weight.shape)!=(text_cfg.hidden_size,width):
            raise runtime.RuntimeUnavailable(f"Native compact FFN constructor incompatible at layer {i}")
        layer.mlp=replacement
    # Verify the declared native layer sequence and per-layer cache/mixer index
    # without guessing architecture internals; every known indexed mixer must
    # refer to its new layer index.
    for i,width in widths.items():
        layer=model.get_submodule(f"{prefix}.{i}")
        if kind in ("qwen3_5","qwen3_5_text"):
            got=runtime.layer_kind(layer)
            if got!=raw_cfg.get("text_config",raw_cfg)["layer_types"][i]:
                raise ValueError("Constructed hybrid layer type does not match graph plan")
        for module in layer.modules():
            number=getattr(module,"layer_idx",None)
            if isinstance(number,int) and number!=i:
                raise ValueError("Constructed cache layer index differs from graph plan")
    # Some native families omit a tied output head in serialized checkpoints.
    if getattr(text_cfg,"tie_word_embeddings",False) and hasattr(model,"tie_weights"):
        model.tie_weights()
    return model


def _strict_mapping(model,names,kind):
    target=model.state_dict(keep_vars=True)
    present=set(target)&set(names)
    extras=set(names)-set(target)
    ignored=set()
    if kind in ("qwen3_5","qwen3_5_text"):
        ignored={name for name in extras if name.startswith("mtp.")}
        extras-=ignored
    if extras:
        raise runtime.RuntimeUnavailable(f"Derivative has unmapped native tensors: {sorted(extras)[:5]}")
    # id() works on meta tensors too; conventional tied parameters share the
    # same Parameter object, unlike unrelated meta tensors' zero storage ptrs.
    provided_alias=set(id(target[n]) for n in present)
    missing=[name for name in set(target)-present if id(target[name]) not in provided_alias]
    if missing:
        raise runtime.RuntimeUnavailable(f"Missing required native tensors: {sorted(missing)[:5]}")
    torch=runtime._require("torch")
    native_dtype={torch.bool:"BOOL",torch.int8:"I8",torch.uint8:"U8",torch.int16:"I16",torch.int32:"I32",torch.int64:"I64"}
    for n in present:
        m=names[n]
        if tuple(m["shape"])!=tuple(target[n].shape):
            raise ValueError(f"Native derivative shape mismatch: {n}")
        if target[n].is_floating_point():
            if m["dtype"] not in FLOAT_DTYPES:
                raise ValueError(f"Native floating dtype mismatch: {n}")
        elif native_dtype.get(target[n].dtype)!=m["dtype"]:
            raise ValueError(f"Native nonfloating dtype mismatch: {n}")
    return target,present,ignored


def load_graph_runtime(candidate_file:str|Path,base_model_dir:str|Path,device="cpu",dtype="float32",manifest_path=None):
    """Rebuild a supported native decoder from a structurally edited checkpoint."""
    torch=_check_device(device,dtype)
    tf=runtime._require("transformers")
    st=runtime._require("safetensors")
    candidate=Path(candidate_file)
    base=Path(base_model_dir)
    mp=Path(manifest_path or (str(candidate)+".manifest.json"))
    manifest,source,actual,plan=_verified_plan(candidate,base,mp)
    cfg,kind,prefix=_patch_config(source,plan)
    names=_serialized_mapping(actual,kind)
    count=cfg.get("text_config",cfg)["num_hidden_layers"]
    widths=_compact_widths(names,kind,prefix,count,cfg)
    # Validate all model tensor keys/shapes on a meta graph before allocating
    # the real parameter set. Native constructors are known allowlisted code.
    with torch.device("meta"):
        metadata_model=_construct(tf,cfg,kind,prefix,widths)
    _strict_mapping(metadata_model,names,kind)
    parameter_count=runtime._parameter_count(metadata_model)
    if parameter_count>MAX_GRAPH_PARAMETERS:
        raise runtime.RuntimeUnavailable("Constructed native graph exceeds parameter safety limit")
    del metadata_model
    # Construct real native buffers (e.g. nonpersistent RoPE inv_freq). Do not
    # call to_empty() on the meta graph: uninitialized buffers corrupt inference.
    model=_construct(tf,cfg,kind,prefix,widths).eval()
    # Some native constructors honor source config dtype (e.g. BF16) even
    # when Torch defaults to FP32. Cast for EVERY requested floating dtype,
    # including a requested float32, before copying checkpoint payloads.
    requested=getattr(torch,dtype)
    model=model.to(dtype=requested)
    actual_dtypes=sorted({str(p.dtype).removeprefix("torch.") for p in model.parameters() if p.is_floating_point()})
    if actual_dtypes != [dtype]:
        raise runtime.RuntimeUnavailable(f"Native graph parameter dtype mismatch: requested {dtype}, observed {actual_dtypes}")
    target,present,ignored=_strict_mapping(model,names,kind)
    with st.safe_open(str(candidate),framework="pt",device="cpu") as file,torch.no_grad():
        copied={}
        for name in sorted(present):
            src=file.get_tensor(names[name]["name"])
            dst=target[name]
            alias=id(dst)
            if alias in copied:
                if not torch.equal(dst,src.to(dtype=dst.dtype,device=dst.device)):
                    raise ValueError("Derivative supplies inconsistent values for tied weights")
                continue
            dst.copy_(src)
            copied[alias]=name
            del src
    if device!="cpu":
        model=model.to(device)
    info={"model_type":kind,"graph_adapter":True,"parameter_count":parameter_count,
          "layer_count":count,"layer_types":cfg.get("text_config",cfg).get("layer_types"),
          "layer_intermediate_sizes":{str(i):w for i,w in widths.items()},
          "graph_edits":plan["graph_edits"],"candidate_sha256":manifest["output_sha256"],
          "ignored_inference_only_mtp_tensors":len(ignored),
          "weight_files":[candidate.name],"weight_bytes":candidate.stat().st_size,
          "model_class":model.__class__.__name__,"device":device,"dtype":dtype,
          "actual_floating_parameter_dtypes":actual_dtypes,
          "attention_backend":"eager","remote_code":False,"graph_configuration":"derived_in_memory",
          "runtime_validation":"not_run","limitations":available_graph_capabilities()["limitations"]}
    return model,info


def inspect_graph_runtime(candidate_file,base_model_dir,device="cpu",dtype="float32",manifest_path=None):
    model,info=load_graph_runtime(candidate_file,base_model_dir,device,dtype,manifest_path)
    del model
    return {**info,"loaded":True}


def _cache_probe(model,token_ids=None,steps=3,atol=5e-4,rtol=5e-4):
    torch=runtime._require("torch")
    if isinstance(steps,bool) or not isinstance(steps,int) or not 1<=steps<=8:
        raise ValueError("steps must be 1–8")
    if atol<0 or rtol<0:
        raise ValueError("Tolerances must be nonnegative")
    batches=runtime._token_batches(model,token_ids)
    checks=[]
    vocab=runtime._vocab_size(model)
    with runtime.fresh_text_state(model),torch.inference_mode():
        for index,ids in enumerate(batches):
            seq=ids.clone()
            current=model(input_ids=seq,attention_mask=torch.ones_like(seq),use_cache=True,return_dict=True)
            with runtime.fresh_text_state(model):
                fresh=model(input_ids=seq,attention_mask=torch.ones_like(seq),use_cache=False,return_dict=True)
            cache=getattr(current,"past_key_values",None)
            if cache is None:
                raise runtime.RuntimeUnavailable("Native graph failed to produce a cache")
            def compare(stage,step,a,b):
                a,b=a.float(),b.float()
                good_shape=tuple(a.shape)==tuple(b.shape) and a.shape[-1]==vocab
                finite=good_shape and bool(torch.isfinite(a).all() and torch.isfinite(b).all())
                max_abs=float((a-b).abs().max()) if finite else None
                checks.append({"prompt":index,"stage":stage,"step":step,
                               "logits_shape":list(a.shape),"finite":finite,
                               "max_abs":max_abs,"allclose":finite and bool(torch.allclose(a,b,atol=atol,rtol=rtol)),
                               "argmax_agreement":float((a.argmax(-1)==b.argmax(-1)).float().mean()) if finite else None})
            compare("prefill",0,current.logits,fresh.logits)
            for j in range(steps):
                # Fixed benign next token IDs, not sampling/model-quality tests.
                token=torch.tensor([[(int(seq[0,-1])+j+1)%vocab]],dtype=seq.dtype,device=seq.device)
                seq=torch.cat((seq,token),dim=-1)
                cur=model(input_ids=token,attention_mask=torch.ones_like(seq),
                          past_key_values=cache,use_cache=True,return_dict=True)
                cache=getattr(cur,"past_key_values",None)
                if cache is None:
                    raise runtime.RuntimeUnavailable("Native graph failed to maintain a cache")
                with runtime.fresh_text_state(model):
                    fresh=model(input_ids=seq,attention_mask=torch.ones_like(seq),use_cache=False,return_dict=True)
                compare("cached_decode_vs_fresh",j+1,cur.logits[:,-1:,:],fresh.logits[:,-1:,:])
    passed=all(item["allclose"] and item["argmax_agreement"]==1.0 for item in checks)
    return {"passed":passed,"checks":checks,"check_count":len(checks),"steps":steps,
            "atol":atol,"rtol":rtol,"max_abs":max((i["max_abs"] for i in checks if i["max_abs"] is not None),default=None),
            "validation":"candidate_cache_consistency","parity_with_original":"not_expected_for_structural_edits",
            "limitation":"Candidate-only numerical prefill/cache probe; not model quality, latency, or parity with original."}


def validate_graph_execution(candidate_file,base_model_dir,token_ids=None,device="cpu",dtype="float32",manifest_path=None,steps=3,atol=5e-4,rtol=5e-4):
    model,info=load_graph_runtime(candidate_file,base_model_dir,device,dtype,manifest_path)
    try:
        report=_cache_probe(model,token_ids,steps,atol,rtol)
        return {**info,**report,"loaded":True,
                "runtime_validation":"cache_consistency_passed" if report["passed"] else "cache_consistency_failed"}
    finally:
        del model
