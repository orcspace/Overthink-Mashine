"""Read-only bounded native activation inspection.

Only exact decoder module names from known, locally loaded native models are
accepted. Hooks capture at most a bounded deterministic sample of the first
output tensor per module, never arbitrary code or an unrestricted trace.
Optional channel ablation changes one cloned transient activation, no weights,
optimizer, cache, checkpoints or external actions.
"""
from __future__ import annotations

import gc
import hashlib
import inspect
import json
import math
import re
from pathlib import Path
from typing import Any
from . import runtime

MAX_MODULES=4
MAX_PROMPT_TOKENS=64
MAX_SAMPLE_VALUES=1024
MAX_ABLATION_CHANNELS=32
MAX_ABLATION_ELEMENTS=1_048_576
MAX_LOGIT_ELEMENTS=524_288
MAX_FORWARD_LOGIT_ELEMENTS=16_777_216
MAX_CATALOG_MODULES=4096

_BASE=r"model(?:\.language_model)?"
_LAYER=_BASE+r"\.layers\.(?:0|[1-9][0-9]{0,3})"
_MODULE_SUFFIX=r"(?:" \
    r"mlp(?:\.(?:gate_proj|up_proj|down_proj|router|experts\.[0-9]{1,2}\.[0-9]{1,2}))?|" \
    r"self_attn(?:\.(?:q_proj|k_proj|v_proj|o_proj|q_norm|k_norm))?|" \
    r"linear_attn(?:\.(?:in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|conv1d|norm|out_proj))?|" \
    r"input_layernorm|post_attention_layernorm)"
_MODULE_RE=re.compile(r"(?:lm_head|"+_BASE+r"\.(?:embed_tokens|norm)|"+_LAYER+r"(?:\."+_MODULE_SUFFIX+r")?)")
# Top-level decoder/mixer/MLP outputs have feature channels on the final axis.
# Low-level convolution output may have different axis semantics, hence it
# may be inspected but deliberately cannot be ablated through this feature.
_ABLATION_RE=re.compile(_LAYER+r"(?:\.(?:mlp(?:\.(?:gate_proj|up_proj|down_proj))?|self_attn|linear_attn|input_layernorm|post_attention_layernorm))?")

LIMITATIONS=[
    "A deterministic evenly-spaced flat sample of the first observed tensor is reported; no claim about unsampled nonfinite values or global norms.",
    "A full-scope report occurs only when the tensor has at most max_samples values.",
    "Tuple outputs use the first tensor only; uncalled dynamic modules are labeled not executed.",
    "No text generation, tool execution, training, weight editing or checkpoint writes.",
    "Where the trusted native model supports logits_to_keep, only the last prompt token is projected to the vocabulary; lm_head hook scope is therefore last-token while decoder hooks still observe prompt tokens.",
    "Ablation, when requested, zeros explicit feature channels in cloned transient output on each invocation, and compares the complete last-token vocabulary logits for the same input; this is a local causal diagnostic rather than a model quality benchmark.",
]


def _syntax_allowed(name):
    return isinstance(name,str) and len(name)<=160 and _MODULE_RE.fullmatch(name) is not None


def _integer_list(values,maximum,what,*,minimum=1):
    if not isinstance(values,(list,tuple)) or not minimum<=len(values)<=maximum:
        raise ValueError(f"{what} must contain {minimum}..{maximum} integers")
    if any(isinstance(v,bool) or not isinstance(v,int) or v<0 for v in values):
        raise ValueError(f"{what} must contain nonnegative integers")
    return list(values)


def _validate_probe_inputs(modules,token_ids,max_samples,ablation):
    if not isinstance(modules,(list,tuple)) or not 1<=len(modules)<=MAX_MODULES:
        raise ValueError(f"Select 1..{MAX_MODULES} exact module paths")
    if not all(_syntax_allowed(name) for name in modules) or len(set(modules))!=len(modules):
        raise ValueError("Module paths must be unique exact supported native paths")
    tokens=_integer_list(token_ids,MAX_PROMPT_TOKENS,"token_ids")
    if isinstance(max_samples,bool) or not isinstance(max_samples,int) or not 1<=max_samples<=MAX_SAMPLE_VALUES:
        raise ValueError(f"max_samples must be 1..{MAX_SAMPLE_VALUES}")
    if ablation is not None:
        if not isinstance(ablation,dict) or set(ablation)!={"module","channels"}:
            raise ValueError("Ablation requires exactly module and channels")
        target=ablation["module"]
        if not isinstance(target,str) or target not in modules or _ABLATION_RE.fullmatch(target) is None:
            raise ValueError("Ablation requires a selected module with known output feature axis")
        channels=_integer_list(ablation["channels"],MAX_ABLATION_CHANNELS,"ablation channels")
        if len(set(channels))!=len(channels):
            raise ValueError("Ablation channels must be unique")
        ablation={"module":target,"channels":sorted(channels)}
    return list(modules),tokens,max_samples,ablation


def _source_revision(revision):
    if revision is None:
        return None
    if not isinstance(revision,str) or runtime.HF_COMMIT_RE.fullmatch(revision) is None:
        raise ValueError("source_revision must be a full 40-character commit SHA")
    return revision.lower()


def _allowed_modules(model):
    kind=getattr(model.config,"model_type",None)
    if kind not in runtime.SUPPORTED_TYPES:
        raise runtime.RuntimeUnavailable(f"Unsupported activation runtime model_type {kind!r}")
    allowed={name:module for name,module in model.named_modules() if _syntax_allowed(name)}
    if not allowed:
        raise runtime.RuntimeUnavailable("No supported native decoder modules found")
    if len(allowed)>MAX_CATALOG_MODULES:
        raise runtime.RuntimeUnavailable("Native module catalog exceeds diagnostic bounds")
    return allowed


def _first_tensor(torch,output):
    if isinstance(output,torch.Tensor):
        return output,"tensor"
    if isinstance(output,(tuple,list)) and output and isinstance(output[0],torch.Tensor):
        return output[0],"first_tuple_tensor" if isinstance(output,tuple) else "first_list_tensor"
    return None,None


def _finite_number(value):
    value=float(value)
    return value if math.isfinite(value) else None


def _tensor_sample(tensor,max_samples,representation):
    torch=runtime._require("torch")
    # Do not call flatten() on a noncontiguous full activation: gather the
    # bounded flat sample through calculated multidimensional coordinates.
    detached=tensor.detach()
    size=detached.numel()
    count=min(size,max_samples)
    indices=([0] if count==1 else [i*(size-1)//(count-1) for i in range(count)]) if count else []
    if count:
        if detached.ndim==0:
            sample=detached.reshape(1)
        else:
            flat=torch.tensor(indices,device=detached.device,dtype=torch.long)
            coords=[]
            for dim in reversed(detached.shape):
                coords.append(flat.remainder(dim))
                flat=torch.div(flat,dim,rounding_mode="floor")
            sample=detached[tuple(reversed(coords))]
        values=sample.to(dtype=torch.float64,device="cpu")
    else:
        values=torch.empty(0,dtype=torch.float64)
    finite_mask=torch.isfinite(values)
    finite=values[finite_mask]
    nfinite=int(finite.numel())
    nan_count=int(torch.isnan(values).sum())
    inf_count=int(torch.isinf(values).sum())
    mean=rms=l2=minimum=maximum=None
    if nfinite:
        scale=float(finite.abs().max())
        if scale:
            normalized=finite/scale
            mean=_finite_number(normalized.mean()*scale)
            rms=_finite_number(normalized.square().mean().sqrt()*scale)
            l2=_finite_number(normalized.square().sum().sqrt()*scale)
        else:
            mean=rms=l2=0.0
        minimum=_finite_number(finite.min());maximum=_finite_number(finite.max())
    return {"output_representation":representation,"shape":list(detached.shape),
            "dtype":str(detached.dtype).removeprefix("torch."),"device":str(detached.device),
            "total_elements":size,"scope":"full" if count==size else "sampled",
            "sample_count":count,"finite_count":nfinite,"nonfinite_count":count-nfinite,
            "nan_count":nan_count,"inf_count":inf_count,"sample_indices":indices,
            "sample_values":[_finite_number(v) for v in values.tolist()],
            "mean":mean,"rms":rms,"l2_norm":l2,"min":minimum,"max":maximum,
            "statistical_scope":"finite values of observed sample only"}


def _forward_logit_options(model,token_count):
    vocab=runtime._vocab_size(model)
    if not 1<=vocab<=MAX_LOGIT_ELEMENTS:
        raise runtime.RuntimeUnavailable("Model vocabulary exceeds activation diagnostic bounds")
    # Known native HF classes expose this explicit argument on recent versions.
    # If an older supported class lacks it, refuse oversized full projection
    # before allocation rather than relying on a post-forward check.
    if "logits_to_keep" in inspect.signature(model.forward).parameters:
        return {"logits_to_keep":1},"last-token projection"
    if vocab*token_count>MAX_FORWARD_LOGIT_ELEMENTS:
        raise runtime.RuntimeUnavailable("Full forward vocabulary projection exceeds diagnostic bounds")
    return {},"bounded full-token projection"


def _run_forward(model,tokens,*,return_logits):
    torch=runtime._require("torch")
    vocab=runtime._vocab_size(model)
    if any(token>=vocab for token in tokens):
        raise ValueError("Token ID outside model vocabulary")
    options,_=_forward_logit_options(model,len(tokens))
    ids=torch.tensor([tokens],device=next(model.parameters()).device,dtype=torch.long)
    with runtime.fresh_text_state(model),torch.inference_mode():
        output=model(input_ids=ids,attention_mask=torch.ones_like(ids),
                     use_cache=False,return_dict=True,**options)
        if not return_logits:
            return None
        logits=output.logits
        if logits.ndim!=3 or logits.shape[0]!=1 or logits.shape[-1]>MAX_LOGIT_ELEMENTS:
            raise runtime.RuntimeUnavailable("Last-token logit comparison exceeds diagnostic bounds")
        # Retain only one full-vocabulary vector and release other logits.
        return logits[0,-1].detach().to(device="cpu",dtype=torch.float64).clone()


def _logit_difference(baseline,altered):
    torch=runtime._require("torch")
    if baseline.shape!=altered.shape:
        raise RuntimeError("Ablation changed logit shape")
    common=torch.isfinite(baseline)&torch.isfinite(altered)
    n=int(common.sum())
    delta=(baseline[common]-altered[common]).abs() if n else None
    result={"scope":"complete last-token vocabulary","logit_elements":int(baseline.numel()),
            "baseline_nonfinite":int((~torch.isfinite(baseline)).sum()),
            "ablated_nonfinite":int((~torch.isfinite(altered)).sum()),
            "common_finite_count":n,
            "max_abs":_finite_number(delta.max()) if n else None,
            "mean_abs":_finite_number(delta.mean()) if n else None,
            "rms":_finite_number(delta.square().mean().sqrt()) if n else None,
            "baseline_argmax":None,"ablated_argmax":None,"argmax_same":None}
    if n==baseline.numel():
        a=int(baseline.argmax());b=int(altered.argmax())
        result.update({"baseline_argmax":a,"ablated_argmax":b,"argmax_same":a==b})
    return result


def probe_model_activations(model,modules,token_ids,max_samples=256,ablation=None):
    """Inspect an already-loaded, trusted native model in evaluation mode.

    In-memory API for experiments/tests. Does not change the model training
    state, and removes every hook through finally even on exceptions.
    """
    modules,tokens,max_samples,ablation=_validate_probe_inputs(modules,token_ids,max_samples,ablation)
    if model.training:
        raise ValueError("Activation probe requires evaluation mode")
    if any(n>=runtime._vocab_size(model) for n in tokens):
        raise ValueError("Token ID outside model vocabulary")
    torch=runtime._require("torch")
    _,logit_scope=_forward_logit_options(model,len(tokens))
    allowed=_allowed_modules(model)
    absent=set(modules)-set(allowed)
    if absent:
        raise ValueError("Module not present in exact native catalog: "+", ".join(sorted(absent)))
    observations={name:{"module":name,"executed":False,"calls":0} for name in modules}
    handles=[]
    def hook_for(name):
        def collect(_module,_inputs,output):
            found=observations[name]
            found["calls"]+=1
            if found["executed"]:
                return
            found["executed"]=True
            tensor,representation=_first_tensor(torch,output)
            if tensor is None or not tensor.is_floating_point():
                found["supported_tensor"]=False
                found["reason"]="First output is not a supported floating-point tensor"
                return
            found.update(_tensor_sample(tensor,max_samples,representation))
            found["supported_tensor"]=True
        return collect
    try:
        for name in modules:
            handles.append(allowed[name].register_forward_hook(hook_for(name)))
        baseline=_run_forward(model,tokens,return_logits=ablation is not None)
    finally:
        for handle in reversed(handles):
            handle.remove()

    effect=None
    if ablation is not None:
        target=ablation["module"];channels=ablation["channels"];first=observations[target]
        if not first.get("supported_tensor") or len(first["shape"])<2:
            raise ValueError("Ablation target has no observed output feature axis")
        width=first["shape"][-1]
        if channels[-1]>=width:
            raise ValueError("Ablation channel outside observed final feature axis")
        count=0
        def zero_channels(_module,_inputs,output):
            nonlocal count
            tensor,representation=_first_tensor(torch,output)
            if tensor is None or not tensor.is_floating_point() or tensor.ndim<2:
                raise runtime.RuntimeUnavailable("Ablation output changed to unsupported tensor")
            if channels[-1]>=tensor.shape[-1] or tensor.numel()>MAX_ABLATION_ELEMENTS:
                raise runtime.RuntimeUnavailable("Ablation output exceeds supported channel/element bounds")
            changed=tensor.clone()
            changed[...,channels]=0
            count+=1
            if representation=="tensor":
                return changed
            if representation=="first_tuple_tensor":
                return (changed,*output[1:])
            return [changed,*output[1:]]
        handle=allowed[target].register_forward_hook(zero_channels)
        try:
            altered=_run_forward(model,tokens,return_logits=True)
        finally:
            handle.remove()
        if not count:
            raise runtime.RuntimeUnavailable("Ablation hook did not run")
        effect={"module":target,"channels":channels,"channels_zeroed":len(channels),
                "feature_axis":-1,"calls":count,"weights_modified":False,
                "logit_difference":_logit_difference(baseline,altered)}
    return {"token_count":len(tokens),"max_samples_per_module":max_samples,"forward_logits_scope":logit_scope,
            "activations":list(observations.values()),"ablation":effect,
            "limitations":LIMITATIONS}


def _load(model_dir,device,dtype,attention_backend,base_model_dir,manifest_path,graph_execution):
    if graph_execution:
        from . import graph_runtime
        if attention_backend!="eager" or base_model_dir is None:
            raise ValueError("Graph activation runtime requires an explicit native parent and eager attention")
        return graph_runtime.load_graph_runtime(model_dir,base_model_dir,device=device,dtype=dtype,
                                                manifest_path=manifest_path)
    return runtime.load_runtime(model_dir,device=device,dtype=dtype,
        attention_backend=attention_backend,base_model_dir=base_model_dir,manifest_path=manifest_path)


def _provenance(model,info,device,dtype,revision):
    config=info.get("config")
    config_hash=(hashlib.sha256(json.dumps(config,sort_keys=True,separators=(",",":"),
                                ensure_ascii=False,allow_nan=False).encode("utf-8")).hexdigest()
                 if isinstance(config,dict) else None)
    return {"model_type":info.get("model_type"),"model_class":model.__class__.__name__,
            "device":device,"dtype":dtype,"attention_backend":info.get("attention_backend","eager"),
            "source_revision":revision,
            "source_revision_status":"caller/registry-declared; not remotely verified by this probe" if revision else "not supplied",
            "source_config_canonical_sha256":config_hash,
            "candidate_sha256":info.get("candidate_sha256"),
            "weight_files":info.get("weight_files",[]),"weight_bytes":info.get("weight_bytes"),
            "derivative_kind":"graph" if info.get("graph_adapter") else "grouped_moe" if info.get("grouped_moe") else "native",
            "remote_code":False}


def list_activation_modules(model_dir,*,device="cpu",dtype="float32",attention_backend="eager",
                            base_model_dir=None,manifest_path=None,graph_execution=False,source_revision=None):
    revision=_source_revision(source_revision)
    model,info=_load(model_dir,device,dtype,attention_backend,base_model_dir,manifest_path,graph_execution)
    try:
        return {**_provenance(model,info,device,dtype,revision),
                "modules":sorted(_allowed_modules(model)),
                "max_modules_per_probe":MAX_MODULES,"max_prompt_tokens":MAX_PROMPT_TOKENS,
                "max_samples_per_module":MAX_SAMPLE_VALUES,"max_ablation_channels":MAX_ABLATION_CHANNELS}
    finally:
        del model
        gc.collect()
        if device.startswith("cuda"):
            runtime._require("torch").cuda.empty_cache()


def inspect_activations(model_dir,modules,token_ids,*,max_samples=256,ablation=None,
                        device="cpu",dtype="float32",attention_backend="eager",base_model_dir=None,
                        manifest_path=None,graph_execution=False,source_revision=None):
    modules,tokens,max_samples,ablation=_validate_probe_inputs(modules,token_ids,max_samples,ablation)
    revision=_source_revision(source_revision)
    model,info=_load(model_dir,device,dtype,attention_backend,base_model_dir,manifest_path,graph_execution)
    try:
        return {**_provenance(model,info,device,dtype,revision),
                **probe_model_activations(model,modules,tokens,max_samples,ablation)}
    finally:
        del model
        gc.collect()
        if device.startswith("cuda"):
            runtime._require("torch").cuda.empty_cache()
