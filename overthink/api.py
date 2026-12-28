"""Local-first HTTP workbench. No pickle execution or remote code loading."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import importlib.util
import os
from pathlib import Path
import re
import shutil
import threading
from typing import Any, Annotated, Literal
from urllib.parse import urlsplit
import uuid
import zipfile

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.background import BackgroundTask

from . import modelio, surgery, runtime, graph_runtime, research, diagnostics, text_export
from .path_policy import portable_component

PROJECT = Path(__file__).resolve().parents[1]
MAX_UPLOAD = int(os.environ.get("OVERTHINK_MAX_UPLOAD_BYTES", str(8 * 1024**3)))
MAX_JSON = 16 * 1024**2
MAX_ARTIFACT_JSON = 64 * 1024**2
MULTIPART_OVERHEAD = 32 * 1024**2
SAFE_NAME = re.compile(r"^[A-Za-z0-9._ +()-]{1,180}$")
MODEL_ARTIFACT = re.compile(
    r"^(?:config\.json|generation_config\.json|tokenizer(?:_config)?\.json|"
    r"special_tokens_map\.json|added_tokens\.json|vocab\.(?:json|txt)|merges\.txt|tokenizer\.model|spiece\.model|"
    r"chat_template\.jinja|preprocessor_config\.json|processor_config\.json|video_preprocessor_config\.json|"
    r".+\.(?:safetensors|gguf|onnx)|.+\.safetensors\.index\.json|"
    r".+\.safetensors\.manifest\.json|source_config\.json)$", re.I
)

def _fail(code: int, message: str):
    raise HTTPException(status_code=code, detail=message)

def _safe_filename(name: str | None) -> str:
    if not name or not SAFE_NAME.fullmatch(name) or name in {".", ".."}:
        _fail(400, "Invalid model filename")
    # Apply identical portable policy to uploads and native/CLI exports.
    if not portable_component(name):
        _fail(400, "Invalid model filename")
    if not MODEL_ARTIFACT.fullmatch(name):
        _fail(415, "Unsupported model artifact; executable and pickle files are not accepted")
    # Known metadata names have one canonical spelling on Windows/POSIX.
    # Duplicates are rejected after this normalization.
    folded=name.casefold()
    if folded in {"config.json","model.safetensors.index.json","source_config.json",*ACCESSORIES}:
        return folded
    return name

def _model_path(raw: str) -> Path:
    if not raw.strip() or len(raw) > 4096 or "\x00" in raw:
        _fail(400, "Invalid model path")
    candidate = Path(raw).expanduser()
    # Use only paths deliberately supplied by the caller, never filesystem discovery.
    try:
        resolved = candidate.resolve(strict=True)
    except (OSError, ValueError):
        _fail(404, "Model path not found")
    if resolved.is_file() and resolved.suffix.lower() not in {".safetensors", ".gguf", ".onnx"}:
        _fail(415, "Only Safetensors/GGUF/ONNX files or a model directory can be imported")
    if not (resolved.is_file() or resolved.is_dir()):
        _fail(415, "Path is not a model file or directory")
    return resolved

def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("x", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)

def _clean(value: Any) -> Any:
    # Engine outputs may include NumPy values/NaN, which are not valid JSON.
    if isinstance(value, np.ndarray):
        return _clean(value.tolist())
    if isinstance(value, np.generic):
        return _clean(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value

def _invoke(func, *args, **kwargs):
    try:
        return _clean(func(*args, **kwargs))
    except HTTPException:
        raise
    except (FileNotFoundError, KeyError) as exc:
        _fail(404, str(exc))
    except (ValueError, TypeError, OverflowError, OSError, NotImplementedError, RuntimeError) as exc:
        _fail(422, str(exc))
    except MemoryError:
        _fail(413, "Requested operation exceeded available memory")

# Fixed artifact names are the only metadata eligible for snapshots/bundles.
ACCESSORIES=("generation_config.json","tokenizer.json","tokenizer_config.json",
             "special_tokens_map.json","added_tokens.json","vocab.json","vocab.txt",
             "merges.txt","tokenizer.model","spiece.model","chat_template.jinja",
             "preprocessor_config.json","processor_config.json","video_preprocessor_config.json")

def _stat_identity(path: Path) -> dict:
    stat=path.lstat()
    return {"size":stat.st_size,"mtime_ns":stat.st_mtime_ns,
            "ctime_ns":stat.st_ctime_ns,"dev":stat.st_dev,"ino":stat.st_ino}

def _checkpoint_identity(path:Path,inspection:dict) -> dict:
    paths={Path(raw).resolve() for raw in inspection.get("files",[])}
    directory=path if path.is_dir() else path.parent
    result={str(p):_stat_identity(p) for p in sorted(paths)}
    # Include an absent sentinel for each named sidecar. An addition or
    # replacement after import (including a symlink) invalidates the snapshot.
    for filename in ("config.json","model.safetensors.index.json",*ACCESSORIES):
        p=directory/filename
        try:
            result[str(p)]=_stat_identity(p)
        except FileNotFoundError:
            result[str(p)]=None
    return result

def _brief(record: dict) -> dict:
    return {key: record[key] for key in ("id","name","format","parameters","bytes","parent_id","created_at","source_revision") if key in record}

class Registry:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.index = self.root / "registry.json"
        self.models = self.root / "models"
        self.lock = threading.RLock()
        self.root.mkdir(parents=True, exist_ok=True)
        self.models.mkdir(exist_ok=True)

    def _read(self) -> dict:
        if not self.index.exists():
            return {}
        try:
            data = json.loads(self.index.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError
            return data
        except (OSError, ValueError):
            raise HTTPException(500, "Model registry is unreadable; no records were modified")

    def new_id(self) -> str:
        return uuid.uuid4().hex

    def lookup(self, model_id: str) -> dict:
        with self.lock:
            record = self._read().get(model_id)
            if not record:
                _fail(404, "Unknown model ID")
            return record

    def list(self) -> list[dict]:
        with self.lock:
            return [_brief(r) for r in self._read().values()]

    def register(self, model_id: str, path: Path, inspection: dict, *, name: str | None = None,
                 parent_id: str | None = None, manifest: str | None = None,
                 source_revision: str | None = None, bundle_metadata: bool = False,
                 text_export_report: str | None = None) -> dict:
        from datetime import datetime, timezone
        record = {
            "id": model_id,
            "path": str(path.resolve()),
            "name": name or inspection.get("name", path.stem),
            "format": inspection.get("format","unknown"),
            "parameters": inspection.get("parameters",0),
            "bytes": inspection.get("bytes",0),
            "parent_id": parent_id,
            "manifest": manifest,
            "bundle_metadata": bundle_metadata,
            "source_identity": _checkpoint_identity(path,inspection),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        if source_revision:
            if not re.fullmatch(r"[0-9a-fA-F]{40}",source_revision):
                _fail(422,"Invalid source revision")
            record["source_revision"]=source_revision.lower()
        if manifest:
            manifest_file=Path(manifest).resolve()
            if not manifest_file.is_file():
                _fail(422,"Derivative manifest is missing")
            record["source_identity"][str(manifest_file)]=_stat_identity(manifest_file)
        if text_export_report:
            report_file=Path(text_export_report)
            if (report_file.is_symlink() or not report_file.is_file() or report_file.name!="text-export-report.json"
                    or report_file.parent.resolve()!=path.resolve()):
                _fail(422,"Standalone text export report missing")
            record["text_export_report"]=str(report_file.resolve())
            record["source_identity"][str(report_file.resolve())]=_stat_identity(report_file)
        with self.lock:
            records = self._read()
            if model_id in records:
                _fail(409, "Model ID already exists")
            records[model_id] = record
            _write_json(self.index, records)
        return {**inspection, **_brief(record)}

    def source_changed(self,record:dict) -> bool:
        saved=record.get("source_identity")
        if not saved:
            return False # older registry record; apply still validates actual bytes
        for raw,identity in saved.items():
            try:
                actual=_stat_identity(Path(raw))
            except FileNotFoundError:
                actual=None
            except OSError:
                return True
            if actual!=identity:
                return True
        return False

    def ensure_unchanged(self,record:dict):
        if self.source_changed(record):
            _fail(409,"Checkpoint changed since registration; re-import it before accessing this snapshot")

    def full(self, model_id: str) -> dict:
        record = self.lookup(model_id)
        inspection=_invoke(modelio.inspect_model,Path(record["path"]))
        # Metadata is freshly inspected; avoid clobbering it with stale list data.
        brief={k:v for k,v in _brief(record).items() if k not in {"format","parameters","bytes"}}
        return {**inspection,**brief,"source_changed":self.source_changed(record)}

class ImportBody(BaseModel):
    path: str = Field(max_length=4096)

class OperationsBody(BaseModel):
    operations: list[dict[str,Any]] = Field(min_length=1, max_length=64)

class ApplyBody(OperationsBody):
    name: str = Field(default="Derived model", min_length=1, max_length=180)
    background: bool = False

class TextExportBody(BaseModel):
    model_config=ConfigDict(extra="forbid")
    name: str = Field(default="Qwen3.5 text-only",min_length=1,max_length=180)
    background: bool = True

class HFImportBody(BaseModel):
    repo_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$")
    revision: str = Field(pattern=r"^[0-9a-fA-F]{40}$")
    download: bool = False
    background: bool = False

class RuntimeBody(BaseModel):
    device: str = Field(default="cpu",pattern=r"^(cpu|cuda(?::[0-9]+)?)$")
    dtype: Literal["float32","float16","bfloat16"] = "float32"
    attention_backend: Literal["eager","sdpa","flash_attention_2"] = "eager"

class ProbeBody(RuntimeBody):
    token_ids: list[list[int]] | None = Field(default=None,max_length=16)
    atol: float = Field(default=5e-4,ge=0,le=1)
    rtol: float = Field(default=5e-4,ge=0,le=1)
    steps: int = Field(default=3,ge=1,le=8)
    background: bool = False

ActivationModule=Annotated[str,Field(min_length=1,max_length=256,pattern=r"^[A-Za-z0-9_.]+$")]
ActivationIndex=Annotated[int,Field(strict=True,ge=0,le=2**31-1)]

class AblationBody(BaseModel):
    model_config=ConfigDict(extra="forbid")
    module: ActivationModule
    channels: list[ActivationIndex] = Field(min_length=1,max_length=32)

class ActivationBody(RuntimeBody):
    model_config=ConfigDict(extra="forbid")
    modules: list[ActivationModule] = Field(min_length=1,max_length=4)
    token_ids: list[ActivationIndex] = Field(min_length=1,max_length=64)
    max_samples: int = Field(default=256,ge=1,le=1024,strict=True)
    ablation: AblationBody | None = None
    background: bool = False

class ValidateBody(ProbeBody):
    base_id: str
    other_id: str

class CompareBody(BaseModel):
    base_id: str
    other_id: str

@dataclass
class Job:
    id: str
    status: str = "queued"
    phase: str = "queued"
    progress: float = 0
    result: Any = None
    error: str | None = None
    cancel: threading.Event = field(default_factory=threading.Event)

    def response(self):
        return {"id": self.id, "status": self.status, "phase": self.phase,
                "progress": self.progress, "result": self.result, "error": self.error,
                "cancel_requested": self.cancel.is_set()}

def _demo(path: Path):
    rng = np.random.default_rng(2026)
    tensors = [
        ("model.embed_tokens.weight", rng.normal(0,.2,(64,16)).astype("float32")),
        ("model.layers.0.input_layernorm.weight", np.ones(16,dtype=np.float32)),
        ("model.layers.0.self_attn.q_proj.weight", rng.normal(0,.2,(16,16)).astype("float32")),
        ("model.layers.0.self_attn.k_proj.weight", rng.normal(0,.2,(8,16)).astype("float32")),
        ("model.layers.0.self_attn.v_proj.weight", rng.normal(0,.2,(8,16)).astype("float32")),
        ("model.layers.0.self_attn.o_proj.weight", rng.normal(0,.2,(16,16)).astype("float32")),
        ("model.layers.0.mlp.gate_proj.weight", rng.normal(0,.2,(32,16)).astype("float32")),
        ("model.layers.0.mlp.up_proj.weight", rng.normal(0,.2,(32,16)).astype("float32")),
        ("model.layers.0.mlp.down_proj.weight", rng.normal(0,.2,(16,32)).astype("float32")),
        ("model.norm.weight", np.ones(16,dtype=np.float32)),
        ("lm_head.weight", rng.normal(0,.2,(64,16)).astype("float32")),
    ]
    modelio.write_safetensors(path, [(name,"F32",list(a.shape),a.tobytes(order="C")) for name,a in tensors])
    _write_json(path.parent/"config.json", {
        "model_type":"qwen3_5", "architectures":["Qwen3_5ForCausalLM"],
        "hidden_size":16, "intermediate_size":32, "num_hidden_layers":1,
        "num_attention_heads":2,"num_key_value_heads":1,"head_dim":8,
        "vocab_size":64, "tie_word_embeddings":False, "overthink_fixture": True,
        "note":"Deterministic synthetic tensor fixture; not a trained or runnable language model.",
    })

def _allowed_parts(source: Path, *, manifest: str | None = None, bundle_metadata: bool = False,
                   text_export_report: str | None = None) -> list[Path]:
    """Bundle exactly the inspected checkpoint shards plus associated metadata."""
    inspection = _invoke(modelio.inspect_model, source)
    directory = source if source.is_dir() else source.parent
    directory = directory.resolve()
    result = []
    for raw in inspection.get("files", []):
        p = Path(raw).resolve()
        if p.parent != directory or not p.is_file():
            _fail(422, "Checkpoint shard is not directly within the selected directory")
        result.append(p)
    if source.is_file() and source.resolve() not in result:
        _fail(422, "Inspected file no longer matches the registered checkpoint")
    names = []
    if inspection.get("config"):
        names.append("config.json")
        if source.is_dir() or manifest or bundle_metadata:
            names += ACCESSORIES
    if source.is_dir() and (directory/"model.safetensors.index.json").is_file():
        names.append("model.safetensors.index.json")
    # Explicit uploads may contain a single-shard index as well. Only include
    # the supported standard index, not arbitrary sibling JSON files.
    if bundle_metadata and len(result)==1 and (directory/"model.safetensors.index.json").is_file():
        verified=_invoke(modelio.inspect_model,directory)
        if {Path(p).resolve() for p in verified.get("files",[])} != set(result):
            _fail(422,"Uploaded index does not describe the selected model")
        names.append("model.safetensors.index.json")
    if manifest:
        p = Path(manifest)
        if (p.parent.resolve() == directory and p.is_file() and not p.is_symlink()
                and p.name.endswith(".safetensors.manifest.json")):
            names.append(p.name)
    if text_export_report:
        p=Path(text_export_report)
        if (p.parent.resolve()==directory and p.is_file() and not p.is_symlink()
                and p.name=="text-export-report.json"):
            names.append(p.name)
    for name in names:
        p = directory/name
        if p.is_file() and not p.is_symlink():
            result.append(p)
    return sorted(set(result))

class JsonBodyLimit:
    """Bound chunked JSON before parsing and uploads as their multipart stream arrives."""
    def __init__(self, app):
        self.app=app

    async def __call__(self,scope,receive,send):
        if scope.get("type")!="http" or scope.get("method") not in {"POST","PUT","PATCH","DELETE"}:
            return await self.app(scope,receive,send)
        if scope.get("path")=="/api/models/upload":
            total=0
            async def bounded_receive():
                nonlocal total
                message=await receive()
                total+=len(message.get("body",b""))
                if total>MAX_UPLOAD+MULTIPART_OVERHEAD:
                    # Starlette closes partially spooled UploadFiles when its
                    # parser receives an exception; FastAPI preserves HTTPException.
                    raise HTTPException(413,"Multipart request exceeds configured size")
                return message
            return await self.app(scope,bounded_receive,send)
        total=0
        chunks=[]
        while True:
            message=await receive()
            if message.get("type")!="http.request":
                return
            part=message.get("body",b"")
            total+=len(part)
            if total>MAX_JSON:
                return await JSONResponse(status_code=413,content={"detail":"JSON request exceeds configured size"})(scope,receive,send)
            chunks.append(part)
            if not message.get("more_body",False): break
        body=b"".join(chunks)
        sent=False
        async def replay():
            nonlocal sent
            if not sent:
                sent=True
                return {"type":"http.request","body":body,"more_body":False}
            return await receive()
        return await self.app(scope,replay,send)


def create_app(data_dir: str | Path | None = None, frontend_dir: str | Path | None = None) -> FastAPI:
    registry = Registry(Path(data_dir or os.environ.get("OVERTHINK_DATA_DIR",PROJECT/".overthink")))
    jobs: dict[str,Job] = {}
    job_lock = threading.RLock()
    work_lock = threading.RLock()
    executor = ThreadPoolExecutor(max_workers=1,thread_name_prefix="overthink-surgery")
    @asynccontextmanager
    async def lifespan(_app):
        yield
        with job_lock:
            for job in jobs.values():
                if job.status in {"queued","running"}:
                    job.cancel.set()
        executor.shutdown(wait=False,cancel_futures=True)
    app = FastAPI(title="Overthink Machine",version="0.1.0", lifespan=lifespan,
                  description="Checkpoint inspection, reversible surgery and explicit validation.")
    app.state.registry = registry
    app.add_middleware(JsonBodyLimit)

    trusted_hosts={"localhost","127.0.0.1","::1"}
    trusted_hosts.update(h.strip().lower() for h in os.environ.get("OVERTHINK_TRUSTED_HOSTS","").split(",") if h.strip())

    @app.middleware("http")
    async def guard(request: Request, call_next):
        # Mitigate DNS rebinding even for read-only endpoints; do not accept a
        # browser-controlled arbitrary Host just because Origin matches it.
        host = request.headers.get("host","")
        try:
            parsed = urlsplit("//"+host)
            is_test_client = parsed.hostname=="testserver" and request.client is not None and request.client.host=="testclient"
            valid_host = ((parsed.hostname in trusted_hosts or is_test_client) and not parsed.username
                          and not parsed.password and not parsed.path and not parsed.query
                          and not parsed.fragment)
            _ = parsed.port  # detect malformed port
        except ValueError:
            valid_host=False
        if not valid_host:
            return JSONResponse(status_code=403,content={"detail":"Untrusted Host header"})

        # No browser cross-site writes; CLI requests without Origin are accepted.
        if request.method in {"POST","PUT","PATCH","DELETE"}:
            origin = request.headers.get("origin")
            try:
                if origin and (urlsplit(origin).scheme not in {"http","https"}
                               or urlsplit(origin).netloc.lower()!=host.lower()):
                    return JSONResponse(status_code=403,content={"detail":"Cross-origin writes are disabled"})
                declared_size = int(request.headers.get("content-length","0"))
                max_request = MAX_UPLOAD + MULTIPART_OVERHEAD if request.url.path=="/api/models/upload" else MAX_JSON
                if declared_size<0 or declared_size>max_request:
                    return JSONResponse(status_code=413,content={"detail":"Request exceeds configured size"})
            except ValueError:
                return JSONResponse(status_code=400,content={"detail":"Malformed request headers"})
            if request.headers.get("sec-fetch-site") == "cross-site":
                return JSONResponse(status_code=403,content={"detail":"Cross-site writes are disabled"})
        return await call_next(request)

    def runtime_call(func,*args,**kwargs):
        try:
            return _clean(func(*args,**kwargs))
        except runtime.RuntimeUnavailable as exc:
            _fail(503,str(exc))
        except (ValueError,TypeError,KeyError,OSError,NotImplementedError,RuntimeError) as exc:
            _fail(422,str(exc))
        except MemoryError:
            _fail(413,"Runtime exceeded available memory")

    def enqueue(action):
        job=Job(uuid.uuid4().hex)
        with job_lock:
            if len([j for j in jobs.values() if j.status in {"queued","running"}])>=16:
                _fail(429,"Too many queued jobs")
            while len(jobs)>=256:
                removable=next((key for key,value in jobs.items() if value.status not in {"queued","running"}),None)
                if removable is None: break
                jobs.pop(removable)
            jobs[job.id]=job
        def worker():
            with job_lock:
                if job.cancel.is_set():
                    job.status,job.phase="cancelled","cancelled"
                    return
                job.status,job.phase,job.progress="running","starting",.05
            try:
                with work_lock:
                    if job.cancel.is_set():
                        raise InterruptedError("Cancelled before execution")
                    result=action(job)
                with job_lock:
                    if job.status=="complete":
                        return
                    if job.cancel.is_set():
                        job.status,job.phase="cancelled","cancelled"
                    else:
                        job.status,job.phase,job.progress="complete","complete",1
                        job.result=result
            except InterruptedError as exc:
                with job_lock:
                    job.status,job.phase,job.error="cancelled","cancelled",str(exc)
            except Exception as exc:
                with job_lock:
                    job.status,job.phase,job.error="failed","failed",str(getattr(exc,"detail",exc))
        executor.submit(worker)
        return {"job_id":job.id,**job.response()}

    @app.get("/api/health")
    def health():
        return {"status":"ok","service":"Overthink Machine","version":"0.1.0","local":True}

    @app.get("/api/capabilities")
    def capabilities():
        return {"formats":[
            {"format":"Safetensors","inspection":True,"surgery":True,"runtime_graph":False},
            {"format":"HF sharded Safetensors","inspection":True,"surgery":"export to separate model","runtime_graph":False},
            {"format":"GGUF","inspection":True,"tensor_values":"unquantized; approximate dequantized Q4_0/Q4_1/Q8_0 samples; other quantized types metadata only","surgery":False,"runtime_graph":False},
            {"format":"ONNX","inspection":importlib.util.find_spec("onnx") is not None,
             "surgery":False,"runtime_graph":False,"serialized_graph":True,
             "limitations":"Optional ONNX dependency; read-only graph, no execution or external weights."},
            {"format":"PyTorch pickle","inspection":False,"surgery":False,"runtime_graph":False},
        ], "operations":["scale","add_scalar","zero","set_slice","clone","rename","split","merge","permute","transpose","reshape","replace","cast_dtype","layer_swap","layer_drop","layer_clone","layer_reorder","compact_ffn","grouped_moe"],
            "validation":["tensor metadata","sampled numeric comparison","bounded rank-2 diagnostics (up to 64x64)","native activation samples / temporary in-memory ablation","surgery dry-run"],
            "unsupported":["arbitrary runtime graph execution","untrusted Python","quantized weight surgery"],
            "job_control":"asynchronous apply/HF import/validation; cancellation before registry commit",
            "runtime":runtime.available_capabilities(),
            "graph_runtime":graph_runtime.available_graph_capabilities(),
            "text_only_export":{"supported":True,"source_model_type":"qwen3_5","target_model_type":"qwen3_5_text",
                                "limitations":"Native unquantized tied Qwen3.5 conditional checkpoint only; vision/MTP omitted; native parity separately validated."}}

    @app.get("/api/research")
    def research_reports():
        return research.list_research()

    @app.get("/api/models")
    def models():
        return {"models":registry.list()}

    @app.post("/api/models/import")
    def import_model(body: ImportBody):
        path = _model_path(body.path)
        inspection = _invoke(modelio.inspect_model,path)
        return registry.register(registry.new_id(),path,inspection)

    @app.post("/api/models/hf-import")
    def hf_import(body: HFImportBody):
        def action(job=None):
            model_id=registry.new_id()
            folder=registry.models/model_id
            try:
                if job:
                    with job_lock:
                        if job.cancel.is_set(): raise InterruptedError("Cancelled before HF import")
                        job.phase,job.progress="loading pinned checkpoint",.2
                report=runtime_call(runtime.download_hf,body.repo_id,body.revision,folder,
                                    local_files_only=not body.download,max_bytes=MAX_UPLOAD)
                inspection=_invoke(modelio.inspect_model,folder)
                with job_lock:
                    if job and job.cancel.is_set():
                        raise InterruptedError("Cancelled before commit; staged HF checkpoint discarded")
                    registered=registry.register(model_id,folder,inspection,name=body.repo_id+"@"+body.revision[:7],
                                                 source_revision=body.revision)
                    registered["import"]=report
                    if job:
                        job.result=registered
                        job.status,job.phase,job.progress="complete","complete",1
                return registered
            except Exception:
                if folder.exists():
                    shutil.rmtree(folder,ignore_errors=True)
                raise
        if body.background:
            return enqueue(action)
        with work_lock:
            return action()

    @app.post("/api/models/demo")
    def demo_model():
        model_id = registry.new_id()
        folder = registry.models/model_id
        folder.mkdir()
        path = folder/"model.safetensors"
        try:
            _invoke(_demo,path)
            inspection = _invoke(modelio.inspect_model,path)
            return registry.register(model_id,path,inspection,name="Lumi • Tiny model fixture")
        except Exception:
            shutil.rmtree(folder,ignore_errors=True)
            raise

    @app.post("/api/models/upload")
    async def upload_model(files: list[UploadFile] = File(...)):
        if not files or len(files)>1024:
            _fail(400,"Upload 1–1024 model files")
        names = [_safe_filename(f.filename) for f in files]
        if len({n.casefold() for n in names}) != len(names):
            _fail(409,"Duplicate filenames")
        if not any(n.lower().endswith((".safetensors",".gguf",".onnx")) for n in names):
            _fail(415,"No Safetensors, GGUF or ONNX model file in upload")
        model_id = registry.new_id()
        folder = registry.models/model_id
        folder.mkdir()
        total=0
        try:
            for filename, upload in zip(names,files):
                with (folder/filename).open("xb") as handle:
                    while chunk := await upload.read(1024**2):
                        total += len(chunk)
                        if total > MAX_UPLOAD:
                            _fail(413,"Upload exceeds configured cumulative model size")
                        if filename.lower().endswith(".json") and handle.tell()+len(chunk)>MAX_ARTIFACT_JSON:
                            _fail(413,"JSON model metadata exceeds 64 MiB")
                        handle.write(chunk)
            fileset = [folder/f for f in names if f.lower().endswith((".safetensors",".gguf",".onnx"))]
            path = fileset[0] if len(fileset)==1 else folder
            inspection = await asyncio.to_thread(_invoke,modelio.inspect_model,path)
            # Preserve explicitly uploaded HF package metadata even for a single weight shard.
            if len(fileset)==1 and "model.safetensors.index.json" in {name.casefold() for name in names}:
                verified=await asyncio.to_thread(_invoke,modelio.inspect_model,folder)
                if {Path(p).resolve() for p in verified.get("files",[])} != {fileset[0].resolve()}:
                    _fail(422,"Uploaded index does not describe the selected model")
            return registry.register(model_id,path,inspection,name=fileset[0].stem if len(fileset)==1 else None,
                                     bundle_metadata=len(names)>len(fileset))
        except Exception:
            shutil.rmtree(folder,ignore_errors=True)
            raise
        finally:
            for f in files:
                await f.close()

    @app.get("/api/models/{model_id}")
    def get_model(model_id: str):
        return registry.full(model_id)

    def runtime_path(record:dict) -> Path:
        registry.ensure_unchanged(record)
        source=Path(record["path"])
        if source.is_dir():
            return source
        if source.suffix.lower()==".safetensors":
            folder=source.parent
            info=_invoke(modelio.inspect_model,folder)
            if {str(Path(p).resolve()) for p in info.get("files",[])} == {str(source.resolve())}:
                return folder
        _fail(422,"Runtime requires a compatible HF model directory matching the selected weight file")

    def runtime_target(record:dict):
        registry.ensure_unchanged(record)
        if record.get("manifest") and record.get("parent_id"):
            parent=runtime_path(registry.lookup(record["parent_id"]))
            if not (parent/"config.json").is_file():
                _fail(422,"Runtime for chained structural derivatives requires a supported native parent")
            manifest_path=Path(record["manifest"])
            try:
                if manifest_path.stat().st_size>MAX_JSON or manifest_path.is_symlink():
                    _fail(422,"Invalid runtime surgery manifest")
                manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
                operations={entry.get("op") for entry in manifest.get("edits",[]) if isinstance(entry,dict)}
            except (OSError,ValueError,TypeError):
                _fail(422,"Runtime surgery manifest cannot be parsed")
            is_graph=bool(operations & graph_runtime.GRAPH_OPS)
            return Path(record["path"]),{"base_model_dir":parent,"manifest_path":manifest_path},is_graph
        return runtime_path(record),{},False

    def text_export_source(record:dict):
        # Only a separately registered, compatible native directory can be
        # projected; arbitrary structural derivatives have no guessed mapping.
        if record.get("manifest"):
            _fail(422,"Text-only export requires an original native Qwen3.5 checkpoint")
        return runtime_path(record)

    @app.post("/api/models/{model_id}/text-only/plan")
    def text_only_plan(model_id:str):
        record=registry.lookup(model_id)
        source=text_export_source(record)
        p=_invoke(text_export.plan,source)
        registry.ensure_unchanged(record)
        kept=p["kept"];dropped=p["dropped"];cfg=p["new_config"]
        return {"supported":True,"source_parameters":p["source"]["parameters"],
                "text_parameters":sum(t["params"] for t in kept.values()),
                "removed_parameters":sum(t["params"] for t in dropped.values()),
                "source_tensors":p["source"]["tensor_count"],"text_tensors":len(kept),"removed_tensors":len(dropped),
                "removed_vision_parameters":sum(t["params"] for n,t in dropped.items() if n.startswith("model.visual.")),
                "removed_mtp_parameters":sum(t["params"] for n,t in dropped.items() if n.startswith("mtp.")),
                "new_config":{k:cfg[k] for k in ("model_type","architectures","num_hidden_layers","hidden_size",
                    "intermediate_size","vocab_size","tie_word_embeddings","mtp_num_hidden_layers")},
                "scope":"Exact model-specific tensor projection; no weight edits in plan. Vision/MTP removed intentionally; native text-only parity is separate."}

    @app.post("/api/models/{model_id}/text-only/export")
    def text_only_export(model_id:str,body:TextExportBody):
        record=registry.lookup(model_id)
        if not body.name.strip():_fail(422,"Derivative name cannot be empty")
        def action(job=None):
            source=text_export_source(record)
            if job:
                with job_lock:
                    if job.cancel.is_set():raise InterruptedError("Cancelled before text-only export")
                    job.phase,job.progress="exporting verified native text tensors",.25
            new_id=registry.new_id()
            folder=registry.models/new_id
            if folder.exists() or folder.is_symlink():_fail(409,"Destination is not new")
            committed=False
            created_identity=None
            try:
                report=_invoke(text_export.export,source,folder,revision=record.get("source_revision"))
                st=folder.lstat(); created_identity=(st.st_dev,st.st_ino)
                if not report.get("all_kept_payloads_byte_exact") or not report.get("source_unchanged"):
                    _fail(422,"Text-only export verification failed")
                if job:
                    with job_lock:
                        if job.cancel.is_set():raise InterruptedError("Cancelled before registration; staged text checkpoint discarded")
                        job.phase,job.progress="verifying standalone checkpoint",.8
                inspection=_invoke(modelio.inspect_model,folder)
                registry.ensure_unchanged(record)
                if inspection.get("config",{}).get("model_type")!="qwen3_5_text":
                    _fail(422,"Standalone text-only configuration missing")
                with job_lock:
                    if job and job.cancel.is_set():raise InterruptedError("Cancelled before commit")
                    registered=registry.register(new_id,folder,inspection,name=body.name.strip(),parent_id=model_id,
                        source_revision=record.get("source_revision"),bundle_metadata=True,
                        text_export_report=str(folder/"text-export-report.json"))
                    committed=True
                    registered["text_export"]=report
                    if job:
                        job.result=registered
                        job.status,job.phase,job.progress="complete","complete",1
                return registered
            finally:
                # Helper owns cleanup of a failed in-progress export. Only
                # remove the directory we successfully created and verified.
                if not committed and created_identity is not None:
                    try:
                        st=folder.lstat()
                        if not folder.is_symlink() and (st.st_dev,st.st_ino)==created_identity:
                            shutil.rmtree(folder)
                    except FileNotFoundError:pass
        if body.background:
            return enqueue(action)
        with work_lock:
            return action()

    @app.post("/api/models/{model_id}/runtime")
    def runtime_inspect(model_id:str,body:RuntimeBody):
        record=registry.lookup(model_id)
        candidate,options,is_graph=runtime_target(record)
        with work_lock:
            if is_graph:
                if body.attention_backend!="eager":
                    _fail(422,"Graph runtime only supports eager attention in this release")
                return runtime_call(graph_runtime.inspect_graph_runtime,candidate,
                                    device=body.device,dtype=body.dtype,**options)
            return runtime_call(runtime.inspect_runtime,candidate,device=body.device,dtype=body.dtype,
                                attention_backend=body.attention_backend,**options)

    def activation_runtime_kwargs(record:dict,body:RuntimeBody):
        candidate,options,is_graph=runtime_target(record)
        if is_graph and body.attention_backend!="eager":
            _fail(422,"Graph runtime only supports eager attention in this release")
        return candidate,{**options,"graph_execution":is_graph,"device":body.device,"dtype":body.dtype,
                          "attention_backend":body.attention_backend,"source_revision":record.get("source_revision")}

    @app.post("/api/models/{model_id}/activation-modules")
    def activation_modules(model_id:str,body:RuntimeBody):
        from . import activations
        record=registry.lookup(model_id)
        with work_lock:
            candidate,kwargs=activation_runtime_kwargs(record,body)
            result=runtime_call(activations.list_activation_modules,candidate,**kwargs)
            registry.ensure_unchanged(record)
            # Only manifest-backed native surgery reuses the original model.
            # A standalone text projection can be probed even if the historical
            # parent was moved or changed after its derivative was verified.
            if record.get("manifest") and record.get("parent_id"):
                registry.ensure_unchanged(registry.lookup(record["parent_id"]))
            return result

    @app.post("/api/models/{model_id}/activations")
    def activation_probe(model_id:str,body:ActivationBody):
        from . import activations
        record=registry.lookup(model_id)
        # Structural bounds before loading any model.
        if len(set(body.modules))!=len(body.modules):
            _fail(422,"Activation modules must be distinct")
        if body.ablation and (body.ablation.module not in body.modules or
                              len(set(body.ablation.channels))!=len(body.ablation.channels)):
            _fail(422,"Ablation must select a listed module and distinct channels")
        def action(job=None):
            if job:
                with job_lock:
                    if job.cancel.is_set():raise InterruptedError("Cancelled before activation diagnostic")
                    job.phase,job.progress="loading and inspecting native activations",.2
            candidate,kwargs=activation_runtime_kwargs(record,body)
            result=runtime_call(activations.inspect_activations,candidate,body.modules,body.token_ids,
                                max_samples=body.max_samples,ablation=body.ablation.model_dump() if body.ablation else None,
                                **kwargs)
            registry.ensure_unchanged(record)
            # Only manifest-backed native surgery reuses the original model.
            # A standalone text projection can be probed even if the historical
            # parent was moved or changed after its derivative was verified.
            if record.get("manifest") and record.get("parent_id"):
                registry.ensure_unchanged(registry.lookup(record["parent_id"]))
            return result
        if body.background:
            return enqueue(action)
        with work_lock:
            return action()

    def graph_probe(candidate:Path,options:dict,body:ProbeBody):
        if body.attention_backend!="eager":
            _fail(422,"Graph runtime only supports eager attention in this release")
        result=runtime_call(graph_runtime.validate_graph_execution,candidate,
                            token_ids=body.token_ids,device=body.device,dtype=body.dtype,
                            atol=body.atol,rtol=body.rtol,steps=body.steps,**options)
        return {**result,"validation_kind":"graph_execution_cache_consistency",
                "parity_with_original":"not_expected",
                "note":"Structural graph edits intentionally change network outputs; this validates cached vs fresh decoding within the derivative only."}

    @app.post("/api/models/{model_id}/validate-graph")
    def validate_graph(model_id:str,body:ProbeBody):
        record=registry.lookup(model_id)
        def action(job=None):
            if job:
                with job_lock:
                    if job.cancel.is_set(): raise InterruptedError("Cancelled before graph validation")
                    job.phase,job.progress="materializing and validating derivative graph",.2
            candidate,options,is_graph=runtime_target(record)
            if not is_graph:
                _fail(422,"Graph validation requires a registered structural layer/compact-FFN derivative")
            return graph_probe(candidate,options,body)
        if body.background:
            return enqueue(action)
        with work_lock:
            return action()

    @app.post("/api/validate")
    def validate(body:ValidateBody):
        base=registry.lookup(body.base_id)
        other=registry.lookup(body.other_id)
        def action(job=None):
            if job:
                with job_lock:
                    if job.cancel.is_set(): raise InterruptedError("Cancelled before runtime validation")
                    job.phase,job.progress="loading and validating runtime",.2
            candidate,options,is_graph=runtime_target(other)
            if is_graph:
                # A structural derivative is tested against its own fresh
                # prefix, not the original model's intentionally changed logits.
                if other.get("parent_id")!=base["id"]:
                    _fail(422,"Graph execution validation must reference the registered native parent")
                return graph_probe(candidate,options,body)
            if base.get("manifest") and not (Path(base["path"]).parent/"config.json").is_file():
                _fail(422,"Baseline must be a native compatible dense model directory")
            out=runtime_call(runtime.validate_runtime,runtime_path(base),candidate,
                                token_ids=body.token_ids,device=body.device,dtype=body.dtype,
                                atol=body.atol,rtol=body.rtol,attention_backend=body.attention_backend,**options)
            return {**out,"validation_kind":"baseline_logit_parity"}
        if body.background:
            return enqueue(action)
        with work_lock:
            return action()

    @app.get("/api/models/{model_id}/tensor")
    def get_tensor(model_id: str,name: str = Query(min_length=1,max_length=4096),
                   offset: int=Query(0,ge=0), limit: int=Query(256,ge=1,le=8192)):
        record=registry.lookup(model_id)
        registry.ensure_unchanged(record)
        return _invoke(modelio.tensor_view,Path(record["path"]),name,offset,limit)

    @app.get("/api/models/{model_id}/tensor/diagnostics")
    def tensor_diagnostics(model_id:str,name:str=Query(min_length=1,max_length=4096),
                           max_rows:int=Query(default=32,ge=1,le=64),max_cols:int=Query(default=32,ge=1,le=64)):
        record=registry.lookup(model_id)
        registry.ensure_unchanged(record)
        result=_invoke(diagnostics.matrix_diagnostics,Path(record["path"]),name,max_rows,max_cols)
        registry.ensure_unchanged(record)
        return result

    @app.post("/api/models/{model_id}/plan")
    def plan(model_id: str,body: OperationsBody):
        record=registry.lookup(model_id)
        registry.ensure_unchanged(record)
        result=_invoke(surgery.dry_run,Path(record["path"]),body.operations)
        return {**result,"model_id":model_id}

    def perform(model_id: str,body: ApplyBody,job: Job|None=None):
        source=registry.lookup(model_id)
        registry.ensure_unchanged(source)
        new_id=registry.new_id()
        folder=registry.models/new_id
        folder.mkdir()
        output=folder/"model.safetensors"
        def cancelled():
            return bool(job and job.cancel.is_set())
        def update(phase:str, progress:float):
            if job:
                with job_lock:
                    job.phase,job.progress=phase,progress
        try:
            update("planning",.1)
            if cancelled():
                raise InterruptedError("Cancelled before surgery")
            _invoke(surgery.dry_run,Path(source["path"]),body.operations)
            update("transforming",.25)
            if cancelled():
                raise InterruptedError("Cancelled before mutation")
            result=_invoke(surgery.apply_operations,Path(source["path"]),body.operations,output)
            update("validating",.8)
            if cancelled():
                raise InterruptedError("Cancelled before registration; staged export discarded")
            if not output.is_file():
                _fail(500,"Surgery did not produce a new weight file")
            # Preserve truthful config on non-structural edited checkpoints only.
            if isinstance(result,dict) and result.get("structural") is False:
                source_path=Path(source["path"])
                cfg_path=(source_path if source_path.is_dir() else source_path.parent)/"config.json"
                if cfg_path.is_file() and not cfg_path.is_symlink() and cfg_path.stat().st_size<=MAX_JSON:
                    shutil.copyfile(cfg_path,folder/"config.json")
                    for filename in ACCESSORIES:
                        accessory=cfg_path.parent/filename
                        if accessory.is_file() and not accessory.is_symlink() and accessory.stat().st_size<=64*1024**2:
                            shutil.copyfile(accessory,folder/filename)
            inspection=_invoke(modelio.inspect_model,output)
            registry.ensure_unchanged(source)
            manifest=result.get("manifest_path") if isinstance(result,dict) else None
            if manifest and not Path(manifest).is_file():
                manifest=None
            # Cancellation and registration serialized to provide precise commit boundary.
            with job_lock:
                if cancelled():
                    raise InterruptedError("Cancelled before commit")
                registered=registry.register(new_id,output,inspection,name=body.name,parent_id=model_id,manifest=manifest,
                                             source_revision=source.get("source_revision"))
                if job:
                    job.result=registered
                    job.status,job.phase,job.progress="complete","complete",1
            return registered
        except Exception:
            shutil.rmtree(folder,ignore_errors=True)
            raise

    @app.post("/api/models/{model_id}/apply")
    def apply(model_id: str,body: ApplyBody):
        registry.lookup(model_id)
        if not body.name.strip():
            _fail(400,"Derivative name cannot be empty")
        if not body.background:
            with work_lock:
                return perform(model_id,body)
        return enqueue(lambda job: perform(model_id,body,job))

    @app.get("/api/jobs/{job_id}")
    def job_status(job_id:str):
        with job_lock:
            job=jobs.get(job_id)
            if not job:
                _fail(404,"Unknown job")
            return job.response()

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id:str):
        with job_lock:
            job=jobs.get(job_id)
            if not job:
                _fail(404,"Unknown job")
            if job.status in {"queued","running"}:
                job.cancel.set()
            return job.response()

    @app.post("/api/compare")
    def compare(body: CompareBody):
        base=registry.lookup(body.base_id)
        other=registry.lookup(body.other_id)
        registry.ensure_unchanged(base)
        registry.ensure_unchanged(other)
        return _invoke(surgery.compare_models,Path(base["path"]),Path(other["path"]))

    @app.get("/api/models/{model_id}/history")
    def history(model_id:str):
        record=registry.lookup(model_id)
        manifest=None
        if record.get("manifest"):
            try:
                p=Path(record["manifest"])
                if p.is_file() and p.stat().st_size<=MAX_JSON:
                    manifest=json.loads(p.read_text(encoding="utf-8"))
            except (ValueError,OSError):
                _fail(422,"Surgery manifest not readable")
        chain=[]
        current=record
        seen=set()
        while current and current["id"] not in seen:
            seen.add(current["id"])
            chain.append(_brief(current))
            current=registry.lookup(current["parent_id"]) if current.get("parent_id") else None
        text_report=None
        if record.get("text_export_report"):
            registry.ensure_unchanged(record)
            try:
                p=Path(record["text_export_report"])
                if not p.is_symlink() and p.is_file() and p.stat().st_size<=MAX_JSON:
                    text_report=json.loads(p.read_text(encoding="utf-8"))
            except (ValueError,OSError):
                _fail(422,"Text-only export report not readable")
        return {"model_id":model_id,"manifest":manifest,"history":chain,"text_export":text_report}

    @app.get("/api/models/{model_id}/download")
    def download(model_id:str):
        r=registry.lookup(model_id)
        registry.ensure_unchanged(r)
        source=Path(r["path"])
        if not source.exists():
            _fail(404,"Source checkpoint no longer exists")
        parts=_allowed_parts(source,manifest=r.get("manifest"),bundle_metadata=r.get("bundle_metadata",False),
                             text_export_report=r.get("text_export_report"))
        if not parts:
            _fail(404,"No downloadable model artifacts")
        # A standalone tensor file can be returned directly. A derivative's manifest
        # travels with it, so a ZIP is required for reproducible surgery.
        safe_name=re.sub(r"[^A-Za-z0-9_.-]+","_",r["name"]).strip("._") or "model"
        if len(parts)==1:
            return FileResponse(parts[0],filename=safe_name+parts[0].suffix,media_type="application/octet-stream")
        if sum(p.stat().st_size for p in parts)>MAX_UPLOAD:
            _fail(413,"Bundle exceeds configured archive limit; use the local checkpoint path")
        temp=registry.root/f"download-{uuid.uuid4().hex}.zip"
        try:
            with zipfile.ZipFile(temp,"x",compression=zipfile.ZIP_STORED,allowZip64=True) as archive:
                for p in parts:
                    archive.write(p,arcname=p.name)
            registry.ensure_unchanged(r)
        except Exception:
            temp.unlink(missing_ok=True)
            raise
        return FileResponse(temp,filename=safe_name+".zip",media_type="application/zip",
                            background=BackgroundTask(temp.unlink,missing_ok=True))

    front=Path(frontend_dir).resolve() if frontend_dir else PROJECT/"frontend"/"dist"
    # Never serve the source tree or dependency directory (node_modules).
    # Optional explicit static directory is allowable if it contains built assets only.
    if (front/"dist"/"index.html").is_file():
        front=front/"dist"
    if (front/"index.html").is_file() and not (front/"node_modules").exists() and not (front/"package.json").exists():
        # Mount at / only after API routes; unknown paths do not expose unrelated local files.
        app.mount("/",StaticFiles(directory=front,html=True),name="workbench")
    else:
        @app.get("/")
        def index():
            return {"service":"Overthink Machine","docs":"/docs","ui":"Frontend not built. Run npm ci && npm run build in frontend, then restart the API."}
    return app

app=create_app()
