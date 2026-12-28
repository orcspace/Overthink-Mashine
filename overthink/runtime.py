"""Optional, local-only (by default) PyTorch/Transformers runtime.

This module imports no ML dependencies at initial app import. Checkpoint files
are safetensors plus approved config/tokenizer files; no remote Python, pickle
or arbitrary model uploads. Runtime support is deliberately architecture-limited.
"""
from __future__ import annotations

import gc
import importlib.util
import json
import math
import re
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any

HF_COMMIT_RE = re.compile(r"^[0-9a-fA-F]{40}$")
HF_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$")
SAFE_NAMES = {
    "config.json", "generation_config.json", "tokenizer.json",
    "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
    "vocab.json", "merges.txt", "tokenizer.model", "spiece.model",
    "chat_template.jinja", "preprocessor_config.json", "processor_config.json",
    "video_preprocessor_config.json",
}
SUPPORTED_TYPES = {"qwen2", "qwen3", "qwen3_5_text", "qwen3_5", "llama"}
DEFAULT_MAX_DOWNLOAD_BYTES = 6 * 1024**3


class RuntimeUnavailable(RuntimeError):
    pass


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def available_capabilities() -> dict[str, Any]:
    deps = {name: _has_module(name) for name in
            ("torch", "transformers", "safetensors", "huggingface_hub")}
    return {
        "runtime_available": all(deps[n] for n in ("torch","transformers","safetensors")),
        "hf_import_available": deps["huggingface_hub"],
        "dependencies": deps,
        "supported_model_types": sorted(SUPPORTED_TYPES),
        "local_only_default": True,
        "remote_code": False,
        "pickle": False,
        "attention_backends": ["eager","sdpa","flash_attention_2 (CUDA + installed kernel)"],
        "grouped_moe": "Native Qwen 3.5, only explicitly supported grouped-SwiGLU manifests",
        "limitations": ["No training or deployment", "No arbitrary custom HF architecture",
                        "No quantized checkpoints or automatic GPU/Flash speed claims",
                        "Numerical probes do not prove generation quality or semantic equivalence"],
    }


def _require(name: str):
    import importlib
    try:
        return importlib.import_module(name)
    except (ImportError, OSError) as exc:
        raise RuntimeUnavailable(f"Optional dependency {name} is not usable; install runtime extras.") from exc


def _safe_checkpoint_filename(name: str) -> bool:
    # Root-level safe artifacts only; no path traversal, executable files or
    # alternate pickle formats. Permit conventional safe tensor file names.
    if not isinstance(name,str) or not name or Path(name).name != name or "\\" in name:
        return False
    return (name in SAFE_NAMES
        or bool(re.fullmatch(r"[A-Za-z0-9_.-]+\.safetensors", name))
        or bool(re.fullmatch(r"[A-Za-z0-9_.-]+\.safetensors\.index\.json", name)))


def _safe_json(path: Path, max_bytes: int = 64 * 1024**2) -> dict:
    if not path.is_file() or path.is_symlink() or path.stat().st_size > max_bytes:
        raise ValueError(f"Missing, symlinked or oversized JSON: {path.name}")
    def pairs(entries):
        obj={}
        for key,value in entries:
            if key in obj:
                raise ValueError(f"Duplicate JSON key: {key!r}")
            obj[key]=value
        return obj
    def bad_constant(value):
        raise ValueError(f"Non-finite JSON constant: {value}")
    def finite_float(value):
        parsed=float(value)
        if not math.isfinite(parsed):
            raise ValueError("Non-finite JSON number")
        return parsed
    with path.open("rb") as handle:
        raw=handle.read(max_bytes+1)
    if len(raw)>max_bytes:
        raise ValueError(f"Oversized JSON: {path.name}")
    obj=json.loads(raw.decode("utf-8"),object_pairs_hook=pairs,
                   parse_constant=bad_constant,parse_float=finite_float)
    if not isinstance(obj,dict):
        raise ValueError(f"Expected JSON object: {path.name}")
    return obj


def _checkpoint_info(directory: str | Path) -> dict[str, Any]:
    root=Path(directory).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Expected a model directory")
    if (root/"adapter_config.json").exists() or (root/"adapter_config.json").is_symlink():
        raise ValueError("Adapter configs are unsupported; supply a complete safetensors base checkpoint")
    config=_safe_json(root/"config.json")
    weights=sorted(p.name for p in root.glob("*.safetensors")
                   if p.is_file() and not p.is_symlink())
    if not weights:
        raise ValueError("No regular safetensors weights in the model directory")
    indices=sorted(root.glob("*.safetensors.index.json"))
    for idx in indices:
        index=_safe_json(idx)
        weight_map=index.get("weight_map")
        if not isinstance(weight_map,dict) or not weight_map:
            raise ValueError(f"Invalid weight map: {idx.name}")
        if any(not isinstance(filename,str) for filename in weight_map.values()):
            raise ValueError(f"Weight map values must be filenames: {idx.name}")
        for filename in set(weight_map.values()):
            if not _safe_checkpoint_filename(filename) or filename not in weights:
                raise ValueError(f"Index refers to missing or unsafe safetensors file: {filename!r}")
    return {"directory": str(root), "model_type": config.get("model_type"),
            "weight_files": weights, "index_files": [p.name for p in indices],
            "weight_bytes":sum((root/n).stat().st_size for n in weights),
            "config": config}


def download_hf(repo_id: str, revision: str, destination: str | Path,
                local_files_only: bool = True,
                max_bytes: int = DEFAULT_MAX_DOWNLOAD_BYTES) -> dict[str, Any]:
    """Stage only approved checkpoint files from a pinned public HF commit.

    Explicit local_files_only=False allows a network download. The immutable
    revision is mandatory even for a cached lookup. Do not overwrite a model.
    Fail closed on unavailable size information for online downloads.
    """
    if not isinstance(repo_id,str) or not HF_REPO_RE.fullmatch(repo_id):
        raise ValueError("repo_id must be namespace/model")
    if not isinstance(revision,str) or not HF_COMMIT_RE.fullmatch(revision):
        raise ValueError("revision must be a full 40-character commit SHA")
    if not isinstance(local_files_only,bool):
        raise ValueError("local_files_only must be a boolean")
    if isinstance(max_bytes,bool) or not isinstance(max_bytes,int) or max_bytes <= 0:
        raise ValueError("max_bytes must be a positive integer")
    dest=Path(destination).absolute()
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Destination already exists; refusing overwrite")
    if not dest.parent.is_dir():
        raise ValueError("Destination parent must exist")
    hf=_require("huggingface_hub")
    revision=revision.lower()
    staging=Path(tempfile.mkdtemp(prefix=".overthink-hf-", dir=str(dest.parent)))
    try:
        if local_files_only:
            # Cached snapshot lookup only; copy safe root artifacts to a new
            # model directory, so the user's HF cache is never modified.
            cached=Path(hf.snapshot_download(repo_id=repo_id, revision=revision,
                        local_files_only=True, token=False,
                        allow_patterns=sorted(SAFE_NAMES)+["*.safetensors","*.safetensors.index.json"]))
            selected=[p for p in cached.iterdir() if p.is_file() and _safe_checkpoint_filename(p.name)]
            total=sum(p.stat().st_size for p in selected)
            if total > max_bytes:
                raise ValueError("Cached model exceeds configured size limit")
            if shutil.disk_usage(staging.parent).free < total + 1024**2:
                raise ValueError("Insufficient free space for staged model copy")
            for src in selected:
                shutil.copyfile(src,staging/src.name)
        else:
            repo=hf.HfApi().model_info(repo_id, revision=revision, files_metadata=True, token=False)
            if not isinstance(repo.sha,str) or repo.sha.lower()!=revision:
                raise ValueError("Resolved commit does not match pinned revision")
            selected=[]
            total=0
            for f in repo.siblings or []:
                if not _safe_checkpoint_filename(f.rfilename):
                    continue
                if not isinstance(f.size,int) or f.size < 0:
                    raise ValueError(f"Could not verify size of {f.rfilename}")
                total+=f.size
                selected.append((f.rfilename,f.size))
            if total > max_bytes:
                raise ValueError(f"Model is {total} bytes, exceeds limit {max_bytes}")
            if shutil.disk_usage(staging.parent).free < total + 1024**2:
                raise ValueError("Insufficient free space for staged model copy")
            if not any(n=="config.json" for n,_ in selected) or not any(n.endswith(".safetensors") for n,_ in selected):
                raise ValueError("Pinned snapshot has no config or safe weights")
            for filename,expected_size in selected:
                cached=Path(hf.hf_hub_download(repo_id=repo_id,filename=filename,
                          revision=revision,local_files_only=False,token=False))
                if cached.stat().st_size != expected_size:
                    raise ValueError(f"Downloaded file size mismatch: {filename}")
                shutil.copyfile(cached,staging/filename)
        info=_checkpoint_info(staging)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError("Destination created during staging")
        staging.rename(dest)
        return {"repo_id":repo_id, "revision":revision, "directory":str(dest),
                "local_files_only":local_files_only, "files":sorted(p.name for p in dest.iterdir()),
                "weight_bytes":info["weight_bytes"], "model_type":info["model_type"]}
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def _load_dense(model_dir: str | Path, device="cpu", dtype="float32",attention_backend="eager"):
    info=_checkpoint_info(model_dir)
    model_type=info["model_type"]
    if model_type not in SUPPORTED_TYPES:
        raise RuntimeUnavailable(f"Unsupported model_type {model_type!r}; runtime only supports known Qwen and Llama types.")
    torch=_require("torch")
    tf=_require("transformers")
    _require("safetensors")
    if dtype not in ("float32","float16","bfloat16"):
        raise ValueError("Choose floating dtype: float32/float16/bfloat16")
    if device != "cpu" and not re.fullmatch(r"cuda(?::[0-9]+)?",device):
        raise ValueError("Choose cpu or cuda[:index]")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeUnavailable("CUDA is not available")
    if dtype=="float16" and device=="cpu":
        raise RuntimeUnavailable("Use float32 or bfloat16 on CPU")
    if attention_backend not in ("eager","sdpa","flash_attention_2"):
        raise ValueError("Unsupported attention backend")
    if attention_backend=="flash_attention_2":
        if not device.startswith("cuda") or dtype not in ("float16","bfloat16"):
            raise RuntimeUnavailable("FlashAttention 2 requires CUDA and FP16/BF16")
        if not _has_module("flash_attn"):
            raise RuntimeUnavailable("FlashAttention 2 kernel is not installed")
    if info["config"].get("quantization_config"):
        raise RuntimeUnavailable("Runtime does not load quantized checkpoints")
    if model_type=="qwen3_5":
        cls=getattr(tf,"Qwen3_5ForConditionalGeneration",None)
    elif model_type=="qwen3_5_text":
        cls=getattr(tf,"Qwen3_5ForCausalLM",None)
    elif model_type=="llama":
        cls=getattr(tf,"LlamaForCausalLM",None)
    else:
        cls=tf.AutoModelForCausalLM
    if cls is None:
        raise RuntimeUnavailable("Installed Transformers does not expose this model implementation")
    kwargs=dict(local_files_only=True, trust_remote_code=False, use_safetensors=True,
                dtype=getattr(torch,dtype),attn_implementation=attention_backend)
    model=cls.from_pretrained(info["directory"],**kwargs).eval().to(device)
    return model,{**info,"attention_backend":attention_backend}


def _parameter_count(module) -> int:
    return int(sum(p.numel() for p in module.parameters()))


def inspect_runtime(model_dir: str | Path, device="cpu", dtype="float32",
                    **options) -> dict[str, Any]:
    """Actually instantiate an approved local safetensors model and count weights."""
    model,info=load_runtime(model_dir, device=device,dtype=dtype,**options)
    try:
        return {"loaded":True,"model_type":info["model_type"],"device":str(device),"dtype":dtype,
                "parameter_count":_parameter_count(model),"model_class":model.__class__.__name__,
                "weight_files":info["weight_files"],"weight_bytes":info["weight_bytes"],
                "grouped_moe":info.get("grouped_moe",False),"remote_code":False,
                "attention_backend":info.get("attention_backend","eager")}
    finally:
        del model
        gc.collect()


def _vocab_size(model):
    config=model.config
    text=getattr(config,"text_config",config)
    return int(text.vocab_size)


def _token_batches(model, token_ids):
    torch=_require("torch")
    v=_vocab_size(model)
    if token_ids is None:
        if v < 16:
            raise ValueError("Vocabulary is too small for default probe")
        token_ids=[[1,4,8,13],[2,7,11]]
    if not isinstance(token_ids,(list,tuple)) or not token_ids or len(token_ids)>16:
        raise ValueError("Provide 1–16 lists of token IDs")
    batches=[]
    device=next(model.parameters()).device
    for row in token_ids:
        if not isinstance(row,(list,tuple)) or not 1<=len(row)<=128:
            raise ValueError("Each prompt needs 1–128 token IDs")
        if any(isinstance(n,bool) or not isinstance(n,int) or not 0<=n<v for n in row):
            raise ValueError("Token IDs outside vocabulary")
        batches.append(torch.tensor([row],device=device,dtype=torch.long))
    return batches


@contextmanager
def fresh_text_state(model):
    """Isolate Qwen3.5 conditional-generation rotary state for fresh text probes.

    Its multimodal wrapper caches rope_deltas on the model object (not only KV);
    generate() can set it even for text. Reusing that on a separate manual
    cached decode can build position IDs as long as the full mask instead of
    the one-token query. Preserve any preexisting value outside this probe.
    This is not a state reset API for an already-running multimodal session.
    """
    cfg=getattr(model,"config",None)
    inner=getattr(model,"model",None)
    if getattr(cfg,"model_type",None)!="qwen3_5" or not hasattr(inner,"rope_deltas"):
        yield
        return
    previous=inner.rope_deltas
    inner.rope_deltas=None
    try:
        yield
    finally:
        inner.rope_deltas=previous


def probe_logits(model, token_ids=None):
    """Return fresh prefill logits and one strictly cache-based decode per input."""
    torch=_require("torch")
    batches=_token_batches(model,token_ids)
    result=[]
    with fresh_text_state(model),torch.inference_mode():
        for ids in batches:
            first=model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=True,return_dict=True)
            cache=getattr(first,"past_key_values",None)
            if cache is None:
                raise RuntimeUnavailable("Model did not return an inference cache; cache validation unsupported")
            second=model(input_ids=ids[:,-1:].clone(),
                attention_mask=torch.ones((1,ids.shape[-1]+1),device=ids.device,dtype=ids.dtype),
                past_key_values=cache,use_cache=True,return_dict=True)
            result.append((first.logits.float().cpu(),second.logits.float().cpu()))
    return result


def compare_logits(before, after, atol=5e-4, rtol=5e-4) -> dict[str,Any]:
    """Both numeric closeness and argmax equality are required for a pass."""
    torch=_require("torch")
    if len(before)!=len(after) or not before:
        raise ValueError("Baseline/candidate probe counts differ")
    if atol < 0 or rtol < 0:
        raise ValueError("Tolerances must be nonnegative")
    metrics=[]
    for i,(a_row,b_row) in enumerate(zip(before,after)):
        if len(a_row)!=2 or len(b_row)!=2:
            raise ValueError("Each probe must include prefill and cached decode")
        for stage,a,b in zip(("prefill","cached_decode"),a_row,b_row):
            if a.shape!=b.shape:
                raise ValueError("Logits shapes differ; candidate is incompatible")
            if not bool(torch.isfinite(a).all()) or not bool(torch.isfinite(b).all()):
                metrics.append({"prompt":i,"stage":stage,"allclose":False,
                                "argmax_agreement":None,"reason":"Nonfinite logits"})
                continue
            delta=(a-b).abs()
            metrics.append({"prompt":i,"stage":stage,"max_abs":float(delta.max()),
                "mean_abs":float(delta.mean()),"rms":float(delta.square().mean().sqrt()),
                "argmax_agreement":float((a.argmax(-1)==b.argmax(-1)).float().mean()),
                "allclose":bool(torch.allclose(a,b,atol=atol,rtol=rtol))})
    return {"passed":all(m["allclose"] and m["argmax_agreement"]==1.0 for m in metrics),
            "check_count":len(metrics),"checks":metrics,"measurements":metrics,
            "max_abs":max((m.get("max_abs",0.0) for m in metrics),default=0.0),
            "atol":atol,"rtol":rtol}


def validate_runtime(base_dir: str | Path, candidate_dir: str | Path,
                     token_ids=None, device="cpu", dtype="float32",
                     atol=5e-4, rtol=5e-4, attention_backend="eager", **candidate_options) -> dict[str,Any]:
    """Compare compatible models without holding two full weight sets in RAM.

    IDs are explicit numeric probes; this does not establish token semantic
    equivalence if somebody independently changed a tokenizer.
    """
    base,base_info=load_runtime(base_dir,device=device,dtype=dtype,attention_backend=attention_backend)
    base_params=_parameter_count(base)
    vocab=_vocab_size(base)
    try:
        before=probe_logits(base,token_ids)
    finally:
        del base
        gc.collect()
        if device.startswith("cuda"):
            _require("torch").cuda.empty_cache()
    candidate,candidate_info=load_runtime(candidate_dir,device=device,dtype=dtype,attention_backend=attention_backend,**candidate_options)
    try:
        if _vocab_size(candidate)!=vocab:
            raise ValueError("Candidate vocabulary size differs")
        params=_parameter_count(candidate)
        after=probe_logits(candidate,token_ids)
    finally:
        del candidate
        gc.collect()
        if device.startswith("cuda"):
            _require("torch").cuda.empty_cache()
    return {**compare_logits(before,after,atol,rtol),"base_parameters":base_params,
            "candidate_parameters":params,"added_parameters":params-base_params,
            "base_model_type":base_info["model_type"],"candidate_model_type":candidate_info["model_type"],
            "dtype":dtype,"device":device,"attention_backend":attention_backend,
            "token_input":"explicit numeric IDs" if token_ids is not None else "deterministic default numeric IDs",
            "limitation":"Numerical parity for sampled IDs, not training quality or speed."}


def layer_kind(layer):
    return getattr(layer,"block_type",getattr(layer,"layer_type",None))


def text_layers(model):
    result={}
    for name,module in model.named_modules():
        match=re.search(r"(?:^|\.)layers\.(\d+)$",name)
        if match and layer_kind(module) in ("linear_attention","full_attention"):
            i=int(match.group(1))
            if i in result:
                raise ValueError("Ambiguous native decoder")
            result[i]=(name,module)
    if not result or sorted(result)!=list(range(len(result))):
        raise RuntimeUnavailable("This model does not expose a supported native Qwen3.5 decoder")
    return result


def make_grouped_mlp(mlp, groups: int=4, copies: int=2):
    """Return a real grouped sparse FFN initialized from a native SwiGLU.

    No optional dependencies import until this call. Runtime groups are
    selected before expert execution; default evaluates every source group.
    """
    torch=_require("torch")
    nn=torch.nn
    F=nn.functional
    projections=[getattr(mlp,p+"_proj",None) for p in ("gate","up","down")]
    if any(not isinstance(p,nn.Linear) or p.bias is not None for p in projections):
        raise RuntimeUnavailable("Grouped conversion requires bias-free dense SwiGLU")
    gate,up,down=[p.weight for p in projections]
    width,hidden=gate.shape
    if up.shape!=gate.shape or down.shape!=(hidden,width):
        raise ValueError("Incompatible SwiGLU dimensions")
    if groups<2 or copies<2 or groups*copies>64 or width%groups:
        raise ValueError("Invalid expert grouping")
    if not gate.is_floating_point() or not up.is_floating_point() or not down.is_floating_point():
        raise RuntimeUnavailable("Grouped conversion supports floating-point weights only")

    class Expert(nn.Module):
        def __init__(self,g,u,d):
            super().__init__()
            self.gate=nn.Parameter(g.detach().clone().contiguous())
            self.up=nn.Parameter(u.detach().clone().contiguous())
            self.down=nn.Parameter(d.detach().clone().contiguous())

        def forward(self,x):
            return F.linear(F.silu(F.linear(x,self.gate))*F.linear(x,self.up),self.down)

    class GroupedMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.hidden_size=hidden
            self.intermediate_size=width
            self.groups=groups
            self.copies=copies
            self.active_groups=groups
            w=width//groups
            self.experts=nn.ModuleList(nn.ModuleList(
                Expert(gate[g*w:(g+1)*w],up[g*w:(g+1)*w],down[:,g*w:(g+1)*w])
                for _ in range(copies)) for g in range(groups))
            self.router=nn.Linear(hidden,groups*copies,bias=False,device=gate.device,dtype=gate.dtype)
            nn.init.zeros_(self.router.weight)
            self.loop_gates=nn.ParameterList([nn.Parameter(torch.zeros((),device=gate.device,dtype=gate.dtype))])
            self.last_aux=None
            self.train(mlp.training)

        def _step(self,x):
            flat=x.reshape(-1,self.hidden_size)
            if self.active_groups<1 or self.active_groups>self.groups:
                raise ValueError("active_groups outside 1..groups")
            logits=self.router(flat).reshape(-1,self.groups,self.copies).float()
            choices=logits.argmax(-1)
            if self.active_groups==self.groups:
                kept=torch.ones_like(choices,dtype=torch.bool)
            else:
                # Deliberately experimental, not parity-preserving. Router
                # group maxima are uncalibrated salience estimates.
                selected=logits.max(-1).values.argsort(descending=True,stable=True)[:,:self.active_groups]
                kept=torch.zeros_like(choices,dtype=torch.bool).scatter_(1,selected,True)
            probabilities=logits.softmax(-1)
            y=torch.zeros_like(flat)
            for g,group in enumerate(self.experts):
                for c,expert in enumerate(group):
                    indices=torch.nonzero(kept[:,g] & (choices[:,g]==c),as_tuple=True)[0]
                    if indices.numel()==0:
                        continue
                    r=expert(flat.index_select(0,indices))
                    if self.training:
                        p=probabilities[indices,g,c]
                        r=r*(1+(p-p.detach())).to(r.dtype).unsqueeze(-1)
                    y=y.index_add(0,indices,r)
            if self.training:
                freq=F.one_hot(choices,self.copies).float().mean(0).detach()
                self.last_aux=self.copies*(freq*probabilities.mean(0)).sum(-1).mean()
            return y.reshape_as(x)

        def forward(self,x):
            y=self._step(x)
            # Stateless recurrence. At zero in eval, never evaluate the extra
            # step. During training the extra call exposes gate gradients.
            for scale in self.loop_gates:
                if self.training or scale.detach().item()!=0.0:
                    y=y+scale*self._step(y)
            return y

    return GroupedMLP()


def convert_runtime_model(model, layer_indices=None, groups=4, copies=2):
    """In-memory, verified-scope module surgery. Does not write a checkpoint."""
    layers=text_layers(model)
    if layer_indices is None:
        layer_indices=[i for i,(_,m) in layers.items() if layer_kind(m)=="full_attention"]
    if (not isinstance(layer_indices,(list,tuple)) or not layer_indices
            or len(set(layer_indices))!=len(layer_indices)
            or any(isinstance(i,bool) or not isinstance(i,int) or i not in layers for i in layer_indices)):
        raise ValueError("Invalid native layer indices")
    # Construct all replacements before modifying the model.
    patches=[(name,layer,make_grouped_mlp(layer.mlp,groups,copies))
             for i in sorted(layer_indices) for name,layer in [layers[i]]]
    for name,layer,replacement in patches:
        layer.mlp=replacement
    return [name+".mlp" for name,_,_ in patches]


def _sha256(path):
    import hashlib
    digest=hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk:=f.read(1024*1024):
            digest.update(chunk)
    return digest.hexdigest()



def _verify_source_fingerprints(base_model_dir,manifest):
    import hashlib
    info=_checkpoint_info(base_model_dir)
    expected=manifest.get("source_fingerprints")
    if not isinstance(expected,list) or not expected:
        raise ValueError("Derivative requires source shard fingerprints")
    indexed={}
    for item in expected:
        if (not isinstance(item,dict) or not isinstance(item.get("name"),str)
                or not _safe_checkpoint_filename(item["name"]) or item["name"] in indexed):
            raise ValueError("Invalid source fingerprint record")
        indexed[item["name"]]=item
    if set(indexed)!=set(info["weight_files"]):
        raise ValueError("Source shard names differ from surgery manifest")
    for name in info["weight_files"]:
        path=Path(info["directory"])/name
        item=indexed[name]
        if path.stat().st_size!=item.get("bytes") or _sha256(path)!=item.get("sha256"):
            raise ValueError(f"Source fingerprint mismatch: {name}")
    config_hash=hashlib.sha256(json.dumps(info["config"],sort_keys=True,separators=(",",":"),
                         ensure_ascii=False,allow_nan=False).encode("utf-8")).hexdigest()
    if config_hash!=manifest.get("source_config_canonical_sha256"):
        raise ValueError("Source config fingerprint mismatch")
    return info

def _load_derivative(candidate_file,base_model_dir,device,dtype,manifest_path=None,attention_backend="eager"):
    """Use exact native base graph + explicit surgery metadata and all derivative tensors.

    Never interpret arbitrary graph/config edits. Only grouped MoE plus
    shape-preserving tensor operations are accepted. Manifest source paths
    are data, not authority; caller explicitly chooses the local base.
    """
    candidate=Path(candidate_file)
    if candidate.suffix.lower()!=".safetensors" or not candidate.is_file() or candidate.is_symlink():
        raise ValueError("Expected regular local safetensors derivative")
    if base_model_dir is None:
        raise ValueError("base_model_dir is required for standalone derivative runtime")
    mp=Path(manifest_path or (str(candidate)+".manifest.json"))
    manifest=_safe_json(mp)
    if manifest.get("schema_version")!=1 or manifest.get("validation")!="export_metadata_verified":
        raise ValueError("Unsupported or unverified surgery manifest")
    expected_hash=manifest.get("output_sha256")
    if not isinstance(expected_hash,str) or len(expected_hash)!=64 or _sha256(candidate)!=expected_hash:
        raise ValueError("Derivative SHA-256 mismatch")
    _verify_source_fingerprints(base_model_dir,manifest)
    edits=manifest.get("edits")
    if not isinstance(edits,list):
        raise ValueError("Manifest has invalid edits")
    # Tensor edits on same names and shapes are permitted; incompatible
    # structural edits fail closed during exact state-key/shape validation.
    groups_by_prefix={}
    for edit in edits:
        if not isinstance(edit,dict):
            raise ValueError("Invalid edit in manifest")
        if edit.get("op") in ("grouped_moe","moe","swiglu_to_moe"):
            prefix=edit.get("prefix")
            if not isinstance(prefix,str) or not prefix.endswith(".mlp") or prefix in groups_by_prefix:
                raise ValueError("Invalid or duplicate grouped MLP prefix")
            groups,copies=edit.get("groups"),edit.get("copies")
            if any(isinstance(n,bool) or not isinstance(n,int) for n in (groups,copies)):
                raise ValueError("Invalid group/copy count")
            groups_by_prefix[prefix]=(groups,copies)
        elif edit.get("op") not in ("scale","add_scalar","zero","set_slice","replace","cast_dtype"):
            # Unknown graph rewrite semantics have not been validated.
            raise RuntimeUnavailable(f"Unsupported runtime edit {edit.get('op')!r}")
    model,info=_load_dense(base_model_dir,device,dtype,attention_backend)
    torch=_require("torch")
    if groups_by_prefix:
        if info["model_type"] not in ("qwen3_5","qwen3_5_text"):
            raise RuntimeUnavailable("Grouped adapter supports only native Qwen3.5")
        # HF's Qwen3.5 text-only class may serialize the shared language
        # backbone under model.language_model.* while its live module paths
        # use model.*. This is an explicit versioned mapping, not name guessing.
        def live_name(name):
            if info["model_type"]=="qwen3_5_text" and name.startswith("model.language_model."):
                return "model."+name[len("model.language_model."):]
            return name
        translated={live_name(prefix):values for prefix,values in groups_by_prefix.items()}
        if len(translated)!=len(groups_by_prefix):
            raise ValueError("Ambiguous serialized grouped prefixes")
        groups_by_prefix=translated
        allowed={name+".mlp":module for name,module in text_layers(model).values()}
        if not set(groups_by_prefix)<=set(allowed):
            raise ValueError("Manifest prefix not present in native graph")
        for prefix,(groups,copies) in groups_by_prefix.items():
            allowed[prefix].mlp=make_grouped_mlp(allowed[prefix].mlp,groups,copies)
    st=_require("safetensors")
    # safe_open maps the file; copy only one source tensor at a time.
    with st.safe_open(str(candidate),framework="pt",device="cpu") as opened:
        def live_tensor_name(name):
            if info["model_type"]=="qwen3_5_text" and name.startswith("model.language_model."):
                return "model."+name[len("model.language_model."):]
            return name
        names={live_tensor_name(name):name for name in opened.keys()}
        if len(names)!=len(opened.keys()):
            raise ValueError("Ambiguous serialized tensor names")
        serialized=set(names)
        target=model.state_dict()
        present=set(target)&serialized
        extra=serialized-set(target)
        # Native Qwen3.5 inference implementation excludes MTP.
        if info["model_type"] in ("qwen3_5","qwen3_5_text"):
            extra={name for name in extra if not name.startswith("mtp.")}
        if extra:
            raise RuntimeUnavailable(f"Derivative has unmapped tensors: {sorted(extra)[:5]}")
        # Tied embedding/output weight aliases can be omitted in the file.
        def identity(t):
            return (t.untyped_storage().data_ptr(),t.storage_offset(),tuple(t.shape),tuple(t.stride()))
        mapped_storage={identity(target[name]) for name in present}
        missing=[name for name in set(target)-present if identity(target[name]) not in mapped_storage]
        if missing:
            raise RuntimeUnavailable(f"Derivative lacks required tensors: {sorted(missing)[:5]}")
        with torch.no_grad():
            copied={}
            for name in sorted(present):
                source=opened.get_tensor(names[name])
                dst=target[name]
                if tuple(source.shape)!=tuple(dst.shape):
                    raise RuntimeUnavailable(f"Derivative shape incompatible: {name}")
                if source.is_floating_point()!=dst.is_floating_point() or (not dst.is_floating_point() and source.dtype!=dst.dtype):
                    raise RuntimeUnavailable(f"Derivative dtype incompatible: {name}")
                alias=identity(dst)
                if alias in copied:
                    if not torch.equal(dst,source.to(dtype=dst.dtype,device=dst.device)):
                        raise RuntimeUnavailable("Derivative writes inconsistent values to tied tensors")
                    continue
                dst.copy_(source)
                copied[alias]=name
                del source
    info={**info,"weight_files":[candidate.name],"weight_bytes":candidate.stat().st_size,
          "grouped_moe":bool(groups_by_prefix),"groups_by_prefix":groups_by_prefix,
          "candidate_sha256":expected_hash}
    return model,info


def load_runtime(model_dir: str|Path,device="cpu",dtype="float32",base_model_dir=None,
                 manifest_path=None, attention_backend="eager", **options):
    if options:
        raise ValueError(f"Unknown runtime options: {sorted(options)}")
    path=Path(model_dir)
    if path.is_file():
        return _load_derivative(path,base_model_dir,device,dtype,manifest_path,attention_backend)
    if base_model_dir is not None or manifest_path is not None:
        raise ValueError("Derivative options require a safetensors file")
    return _load_dense(path,device,dtype,attention_backend)
