"""Bounded, pickle-free model inspection and Safetensors checkpoint primitives.

The public API treats local paths as trusted user-selected resources; callers must
restrict them to the model workspace. Individual tensor access validates the
format afresh and verifies the source file dimensions/offsets before reading.
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import re
import struct
import tempfile
from pathlib import Path
from typing import Iterable, Any

import numpy as np

from .path_policy import portable_component


MiB = 1024 ** 2
MAX_HEADER = 100 * MiB
MAX_CONFIG = 8 * MiB
MAX_TENSORS = 200_000
MAX_COMPUTE_BYTES = 256 * MiB
MAX_RAW_BYTES = 1024 * MiB
MAX_VIEW = 16384
CHUNK = MiB

# Safetensors dtype item sizes; float8/complex/new encodings are metadata/raw
# capable but numerical conversion is intentionally not simulated.
SIZES = {
    "BOOL": 1, "U8": 1, "I8": 1, "I16": 2, "U16": 2,
    "I32": 4, "U32": 4, "I64": 8, "U64": 8,
    "F16": 2, "BF16": 2, "F32": 4, "F64": 8,
    "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1, "F8_E4M3FN": 1,
    "F8_E4M3FNUZ": 1, "F8_E5M2FNUZ": 1,
    "C64": 8, "C128": 16,
}
NP_DTYPES = {
    "BOOL": "?", "U8": "u1", "I8": "i1", "U16": "<u2", "I16": "<i2",
    "U32": "<u4", "I32": "<i4", "U64": "<u8", "I64": "<i8",
    "F16": "<f2", "F32": "<f4", "F64": "<f8",
}

# GGML block sizes and bytes from the public GGUF layout for common types.
# Unknown block encodings are preserved as names only, never numerically read.
# Supported bounded numeric previews use official GGML block layout and math.
# https://github.com/ggml-org/ggml/blob/master/src/ggml-common.h
# https://github.com/ggml-org/ggml/blob/master/src/ggml-quants.c
GGUF_TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36), 10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292), 24: ("I8", 1, 1),
    25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8),
    28: ("F64", 1, 8), 30: ("BF16", 1, 2),
}


GGUF_DEQUANT_SAMPLE = {"Q4_0": 18, "Q4_1": 20, "Q8_0": 34}


class ModelFormatError(ValueError):
    """Invalid, unsupported or unsafe checkpoint."""


def _strict_pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ModelFormatError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _finite_json_float(value: str):
    number=float(value)
    if not math.isfinite(number):
        raise ModelFormatError("JSON floating-point value is not finite")
    return number


def _json_bytes(buffer: bytes):
    try:
        return json.loads(buffer, object_pairs_hook=_strict_pairs,
                          parse_float=_finite_json_float,
                          parse_constant=lambda value: (_ for _ in ()).throw(
                              ModelFormatError(f"Invalid JSON constant: {value}")))
    except ModelFormatError:
        raise
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise ModelFormatError("Malformed JSON header") from exc


def _load_json(path: Path, maximum: int = MAX_CONFIG):
    with path.open("rb") as fp:
        if os.fstat(fp.fileno()).st_size > maximum:
            raise ModelFormatError(f"JSON file exceeds size limit: {path.name}")
        data = fp.read(maximum + 1)
    if len(data) > maximum:
        raise ModelFormatError(f"JSON file exceeds size limit: {path.name}")
    return _json_bytes(data)


def _integer(x, label: str):
    if isinstance(x, bool) or not isinstance(x, int) or x < 0:
        raise ModelFormatError(f"Invalid {label}: expected nonnegative integer")
    return x


def _shape(shape):
    if not isinstance(shape, (list, tuple)) or len(shape) > 64:
        raise ModelFormatError("Invalid tensor shape")
    result = [_integer(x, "dimension") for x in shape]
    if any(x > (1 << 63) - 1 for x in result):
        raise ModelFormatError("Tensor dimension too large")
    params = math.prod(result)
    if params > (1 << 63) - 1:
        raise ModelFormatError("Tensor parameter count too large")
    return result, params


def _safe_member(directory: Path, name: str) -> Path:
    """Only direct regular shard files inside selected directory, no escape."""
    if (not portable_component(name) or Path(name).name != name):
        raise ModelFormatError("Invalid checkpoint shard path")
    candidate = directory / name
    resolved = candidate.resolve(strict=True)
    if resolved.parent != directory or not resolved.is_file():
        raise ModelFormatError("Checkpoint shard escapes model directory")
    return resolved


def _record(name, dtype, shape, params, nbytes, source, offset, *, readable=True,
            exact_bytes=True, quantized=False, **extra):
    return {
        "name": name, "shape": shape, "dtype": dtype, "params": params,
        "nbytes": nbytes, "source": str(source), "data_offset": offset,
        "offset": offset, "readable": readable, "exact_bytes": exact_bytes,
        "quantized": quantized, **extra,
    }


def _safetensors(path: Path):
    with path.open("rb") as fp:
        size = os.fstat(fp.fileno()).st_size
        prefix = fp.read(8)
        if len(prefix) != 8:
            raise ModelFormatError("Safetensors file is truncated")
        hlen = struct.unpack("<Q", prefix)[0]
        if hlen < 2 or hlen > MAX_HEADER or hlen > size - 8:
            raise ModelFormatError("Invalid Safetensors header length")
        header = _json_bytes(fp.read(hlen))
    if not isinstance(header, dict) or len(header) > MAX_TENSORS + 1:
        raise ModelFormatError("Invalid Safetensors header object")
    metadata = header.pop("__metadata__", {})
    if not isinstance(metadata, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in metadata.items()
    ):
        raise ModelFormatError("Invalid Safetensors metadata")
    records = []
    spans = []
    for name, value in header.items():
        if not name or len(name) > 4096 or not isinstance(value, dict):
            raise ModelFormatError("Invalid tensor descriptor")
        dtype = value.get("dtype")
        if not isinstance(dtype, str) or dtype not in SIZES:
            raise ModelFormatError(f"Unsupported Safetensors dtype: {dtype}")
        shape, params = _shape(value.get("shape"))
        bounds = value.get("data_offsets")
        if not isinstance(bounds, list) or len(bounds) != 2:
            raise ModelFormatError("Invalid tensor data offsets")
        start, end = (_integer(x, "offset") for x in bounds)
        nbytes = params * SIZES[dtype]
        if end < start or end - start != nbytes or end > size - 8 - hlen:
            raise ModelFormatError(f"Tensor data range/size mismatch: {name}")
        spans.append((start, end))
        records.append(_record(name, dtype, shape, params, nbytes, path,
                               8 + hlen + start,
                               readable=(dtype in NP_DTYPES or dtype == "BF16")))
    # Safetensors requires a contiguous, completely indexed buffer. Zero sized
    # tensors may share offsets; their intervals do not occupy bytes.
    cursor = 0
    for start, end in sorted(spans):
        if start != cursor:
            raise ModelFormatError("Overlapping or gapped Safetensors data offsets")
        cursor = end
    if cursor != size - 8 - hlen:
        raise ModelFormatError("Unindexed trailing Safetensors data")
    return records, metadata


class _GGReader:
    def __init__(self, fp):
        self.fp = fp
        self.size = os.fstat(fp.fileno()).st_size
    def read(self, n: int):
        if n < 0 or n > MAX_HEADER or self.fp.tell() + n > min(self.size, MAX_HEADER):
            raise ModelFormatError("GGUF header length invalid or truncated")
        out = self.fp.read(n)
        if len(out) != n:
            raise ModelFormatError("Truncated GGUF header")
        return out
    def get(self, pattern: str):
        return struct.unpack("<" + pattern, self.read(struct.calcsize("<" + pattern)))[0]
    def string(self, maximum=MAX_HEADER):
        n = self.get("Q")
        if n > maximum:
            raise ModelFormatError("GGUF string exceeds size limit")
        try:
            return self.read(n).decode("utf-8")
        except UnicodeError as exc:
            raise ModelFormatError("GGUF string is not UTF-8") from exc
    def value(self, kind: int, depth=0, keep=True):
        types = {0:"B", 1:"b", 2:"H", 3:"h", 4:"I", 5:"i",
                 6:"f", 7:"?", 10:"Q", 11:"q", 12:"d"}
        if kind in types:
            value = self.get(types[kind])
            if isinstance(value, float) and not math.isfinite(value):
                return None
            return value
        if kind == 8:
            return self.string()
        if kind == 9:
            if depth > 0:
                raise ModelFormatError("Nested GGUF arrays unsupported")
            elem, count = self.get("I"), self.get("Q")
            if count > 3_000_000:
                raise ModelFormatError("GGUF array exceeds element limit")
            if elem in types and not keep:
                self.read(count * struct.calcsize("<" + types[elem]))
                return {"length": count, "sample": []}
            sample = []
            for index in range(count):
                value = self.value(elem, depth + 1, keep=index < 16 and keep)
                if index < 16 and keep:
                    sample.append(value if not isinstance(value, str) or len(value) < 4096
                                  else value[:4096])
            return sample if count <= 16 else {"length": count, "sample": sample}
        raise ModelFormatError(f"Unknown GGUF metadata type: {kind}")


def _gguf(path: Path):
    with path.open("rb") as fp:
        rr = _GGReader(fp)
        if rr.read(4) != b"GGUF":
            raise ModelFormatError("Not a little-endian GGUF file")
        version = rr.get("I")
        if version not in (2, 3):
            raise ModelFormatError(f"Unsupported GGUF version: {version}")
        n, kv_count = rr.get("Q"), rr.get("Q")
        if n > MAX_TENSORS or kv_count > MAX_TENSORS:
            raise ModelFormatError("GGUF descriptor count exceeds limit")
        metadata = {}
        for _ in range(kv_count):
            key, kind = rr.string(4096), rr.get("I")
            if key in metadata:
                raise ModelFormatError("Duplicate GGUF metadata key")
            value = rr.value(kind, keep=not key.startswith("tokenizer."))
            if isinstance(value, str) and len(value) > 65536:
                value = value[:65536]
            metadata[key] = value
            if fp.tell() > MAX_HEADER:
                raise ModelFormatError("GGUF header exceeds size limit")
        info = []
        names = set()
        for _ in range(n):
            name, ndim = rr.string(4096), rr.get("I")
            if not name or name in names or ndim > 64:
                raise ModelFormatError("Invalid or duplicate GGUF tensor")
            names.add(name)
            # GGML stores dimensions fastest-first; ndarray/API shape uses
            # conventional row-major order (reverse).
            shape, params = _shape([rr.get("Q") for _ in range(ndim)][::-1])
            ggtype, offset = rr.get("I"), rr.get("Q")
            info.append((name, shape, params, ggtype, offset))
        alignment = metadata.get("general.alignment", 32)
        if (not isinstance(alignment, int) or isinstance(alignment, bool)
                or alignment < 1 or alignment > 1024 * 1024 or alignment & (alignment - 1)):
            raise ModelFormatError("Invalid GGUF alignment")
        data_start = (fp.tell() + alignment - 1) // alignment * alignment
        file_size = rr.size
    records = []
    ordered = sorted(info, key=lambda o: o[-1])
    for i, (name, shape, params, ggtype, offset) in enumerate(ordered):
        start = data_start + offset
        next_offset = (data_start + ordered[i + 1][-1]
                       if i + 1 < len(ordered) else file_size)
        if offset % alignment or start > file_size or next_offset < start or next_offset > file_size:
            raise ModelFormatError(f"Invalid GGUF data range: {name}")
        type_info = GGUF_TYPES.get(ggtype)
        if type_info is None:
            dtype, nbytes, exact = f"GGML_{ggtype}", next_offset - start, False
            if params and nbytes == 0:
                raise ModelFormatError(f"Unknown GGUF tensor has no byte span: {name}")
            readable = False
            quantized = True
            block = block_bytes = None
        else:
            dtype, block, block_bytes = type_info
            if params % block or (block > 1 and (not shape or shape[-1] % block)):
                raise ModelFormatError(f"GGUF tensor must have aligned quantization block: {name}")
            nbytes, exact = (params // block) * block_bytes, True
            if nbytes > next_offset - start:
                raise ModelFormatError(f"GGUF tensor overlaps or is truncated: {name}")
            quantized = block > 1
            readable = ((block == 1 and (dtype in NP_DTYPES or dtype == "BF16"))
                        or dtype in GGUF_DEQUANT_SAMPLE)
        dequantized = dtype in GGUF_DEQUANT_SAMPLE
        records.append(_record(name, dtype, shape, params, nbytes, path, start,
                               readable=readable, exact_bytes=exact,
                               quantized=quantized, ggml_type=ggtype,
                               block_elements=block, block_bytes=block_bytes,
                               approximate=dequantized,
                               numeric_view="dequantized_sample" if dequantized else ("stored_values" if readable else "metadata_only")))
    return records, metadata


_LAYER_RE = re.compile(r"(?:^|\.)(?:layers?|blocks?|blk|h|layer|block)\.(\d+)(?:\.|$)")


def _group_name(name):
    found = _LAYER_RE.search(name)
    if found:
        return name[:found.end()].strip(".")
    lname = name.lower()
    if any(tag in lname for tag in ("embed", "wte", "tok_embeddings", "token_embd", "word_embedding")):
        return "embeddings"
    if any(tag in lname for tag in ("lm_head", "output.weight", "output_proj", "head.weight")):
        return "output"
    if "norm" in lname:
        return "normalization"
    return name.split(".")[0] if "." in name else "other"


def _architecture(tensors, config, fmt, metadata):
    text_cfg = config.get("text_config", config)
    if not isinstance(text_cfg, dict):
        text_cfg = {}
    family = next((v for v in (config.get("model_type"),text_cfg.get("model_type"),
                   metadata.get("general.architecture")) if isinstance(v,str) and 0<len(v)<=256),"unknown")
    configured = text_cfg.get("num_hidden_layers", text_cfg.get("n_layer"))
    hidden = text_cfg.get("hidden_size", text_cfg.get("n_embd"))
    if fmt == "gguf":
        configured = metadata.get(f"{family}.block_count", configured)
        hidden = metadata.get(f"{family}.embedding_length", hidden)
    groups: dict[str, dict] = {}
    layer_types = text_cfg.get("layer_types", [])
    for t in tensors:
        key = _group_name(t["name"])
        m = _LAYER_RE.search(t["name"])
        # A numeric-looking tensor name is only a hint, not an arbitrary
        # precision layer ID for UI/JSON consumers.
        layer_index = int(m.group(1)) if m and len(m.group(1))<=9 else None
        entry = groups.setdefault(key, {
            "id": key, "label": key, "layer_index": layer_index,
            "tensor_count": 0, "parameters": 0, "bytes": 0, "tensors": [],
        })
        entry["tensor_count"] += 1
        entry["parameters"] += t["params"]
        entry["bytes"] += t["nbytes"]
        entry["tensors"].append(t["name"])
        if (layer_index is not None and isinstance(layer_types, list) and layer_index < len(layer_types)
                and isinstance(layer_types[layer_index], str)):
            entry["type"] = layer_types[layer_index]
    def order(item):
        if item["id"] == "embeddings": return (0, 0, item["id"])
        if item["layer_index"] is not None: return (1, item["layer_index"], item["id"])
        if item["id"] == "output": return (4, 0, item["id"])
        if item["id"] == "normalization": return (3, 0, item["id"])
        return (2, 0, item["id"])
    sorted_groups = sorted(groups.values(), key=order)
    inferred_count = len({x["layer_index"] for x in sorted_groups if x["layer_index"] is not None})
    nodes = [{k: x[k] for k in ("id","label","tensor_count","parameters","layer_index")}
             | {"type": x.get("type", "layer" if x["layer_index"] is not None else x["id"])}
             for x in sorted_groups]
    # These are ordering hints, NOT observed computational dependencies.
    edges = [{"source": a["id"], "target": b["id"], "kind": "inferred_order"}
             for a,b in zip(nodes, nodes[1:])]
    return {"source": "config_and_tensor_names" if config else "tensor_names_and_metadata",
            "verified_runtime_graph": False, "family": family,
            "hidden_size": hidden if type(hidden) is int and 0<hidden<2**53 else None,
            "layer_count": configured if type(configured) is int and 0<=configured<2**53 else inferred_count,
            "inferred_layer_count": inferred_count, "groups": sorted_groups,
            "nodes": nodes, "edges": edges,
            "note": "Grouping and connections are inferred; not a verified execution graph."}


def inspect_model(path: str | Path) -> dict:
    """Read only headers/configs; do not deserialize or materialize tensors."""
    source = Path(path).expanduser().resolve(strict=True)
    directory = source if source.is_dir() else source.parent
    config = {}
    if (directory / "config.json").is_file():
        cfg = _load_json(_safe_member(directory, "config.json"))
        if not isinstance(cfg, dict):
            raise ModelFormatError("Model config must be a JSON object")
        config = cfg
    files: list[Path] = []
    records = []
    metadata = {}
    architecture = None
    if source.is_file() and source.suffix.lower() == ".onnx":
        from .onnx_adapter import inspect
        fmt = "onnx"
        files = [source]
        records, metadata, architecture = inspect(source)
    elif source.is_file() and source.suffix.lower() == ".gguf":
        fmt = "gguf"
        files = [source]
        records, metadata = _gguf(source)
    elif source.is_file() and source.suffix.lower() == ".safetensors":
        fmt = "safetensors"
        files = [source]
        records, metadata = _safetensors(source)
    elif source.is_dir():
        fmt = "safetensors"
        index = directory / "model.safetensors.index.json"
        if index.is_file():
            obj = _load_json(_safe_member(directory, index.name), MAX_HEADER)
            weight_map = obj.get("weight_map") if isinstance(obj, dict) else None
            if not isinstance(weight_map, dict) or not weight_map or len(weight_map) > MAX_TENSORS:
                raise ModelFormatError("Invalid sharded Safetensors index")
            if not all(isinstance(x, str) for x in weight_map.values()):
                raise ModelFormatError("Invalid Safetensors index shard name")
            for name in sorted(set(weight_map.values())):
                # Only index-identified direct safetensors files.
                shard = _safe_member(directory, name)
                if shard.suffix.lower() != ".safetensors":
                    raise ModelFormatError("Index refers to unsupported checkpoint file")
                files.append(shard)
                items, meta = _safetensors(shard)
                metadata.update(meta)
                for t in items:
                    if weight_map.get(t["name"]) != name:
                        raise ModelFormatError("Index and shard headers disagree")
                    records.append(t)
            if set(weight_map) != {x["name"] for x in records}:
                raise ModelFormatError("Some indexed tensors are absent from shard headers")
        else:
            candidates = sorted(directory.glob("*.safetensors"))
            if len(candidates) > 1:
                raise ModelFormatError("Multiple Safetensors files; provide a shards index or select a file")
            if not candidates:
                ggufs = sorted(directory.glob("*.gguf"))
                if len(ggufs) == 1:
                    fmt = "gguf"
                    files = [_safe_member(directory, ggufs[0].name)]
                    records, metadata = _gguf(files[0])
                elif not ggufs and len(onnxs := sorted(directory.glob("*.onnx"))) == 1:
                    from .onnx_adapter import inspect
                    fmt = "onnx"
                    files = [_safe_member(directory, onnxs[0].name)]
                    records, metadata, architecture = inspect(files[0])
                else:
                    raise ModelFormatError("Select a Safetensors checkpoint, indexed HF folder, GGUF or ONNX file")
            else:
                files = [_safe_member(directory, candidates[0].name)]
                records, metadata = _safetensors(files[0])
    else:
        raise ModelFormatError("Unsupported checkpoint format; pickle/PT files are disabled")
    if len(records) > MAX_TENSORS or len({t["name"] for t in records}) != len(records):
        raise ModelFormatError("Duplicate tensor names or too many tensors")
    records.sort(key=lambda t: t["name"])
    params = sum(t["params"] for t in records)
    nbytes = sum(t["nbytes"] for t in records)
    return {
        "name": source.name, "path": str(source), "format": fmt,
        "tensors": records, "tensor_count": len(records),
        "parameters": params, "bytes": nbytes, "file_bytes": sum(p.stat().st_size for p in files),
        "files": [str(p) for p in files], "config": config, "metadata": metadata,
        "architecture": architecture or _architecture(records, config, fmt, metadata),
        "quantized": any(t["quantized"] for t in records),
        "editable": fmt == "safetensors",
        "bytes_exact": all(t["exact_bytes"] for t in records),
    }


def _tensor(path, name):
    model = inspect_model(path)
    for t in model["tensors"]:
        if t["name"] == name:
            return model, t
    raise KeyError(f"Tensor not found: {name}")


def _range(t, offset=0, amount=None):
    size = SIZES.get(t["dtype"])
    if not size:
        raise ModelFormatError("Numerical access unsupported for this dtype")
    amount = t["params"] - offset if amount is None else amount
    if offset > t["params"] or amount < 0 or offset + amount > t["params"]:
        raise ModelFormatError("Tensor sample outside bounds")
    return t["data_offset"] + offset * size, amount * size


def _read_exact(t, offset, length):
    with Path(t["source"]).open("rb") as fp:
        if fp.seek(offset) != offset:
            raise ModelFormatError("Unable to seek tensor data")
        data = fp.read(length)
    if len(data) != length:
        raise ModelFormatError("Tensor changed or truncated")
    return data


def _decode(raw, dtype):
    if dtype == "BF16":
        return (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << np.uint32(16)).view(np.float32)
    if dtype not in NP_DTYPES:
        raise ModelFormatError(f"Numerical access unsupported: {dtype}")
    return np.frombuffer(raw, dtype=np.dtype(NP_DTYPES[dtype])).copy()


def _gguf_dequant_sample(t, offset: int, count: int):
    """Decode only the quantization blocks intersecting one bounded flat sample.

    GGML Q4 layouts: lower nibbles encode positions 0..15, upper nibbles
    positions 16..31. Q8_0 stores signed int8 in order. The two-byte scale
    (plus Q4_1 minimum) is little-endian IEEE FP16. Float32 reconstructed
    values approximate the original tensor, not its pre-quantization bits.
    """
    dtype = t["dtype"]
    blockbytes = GGUF_DEQUANT_SAMPLE.get(dtype)
    if (blockbytes is None or count < 0 or count > MAX_VIEW or offset < 0
            or offset + count > t["params"] or t.get("block_elements") != 32
            or t.get("block_bytes") != blockbytes or not t["shape"]
            or t["shape"][-1] % 32):
        raise ModelFormatError("Invalid or unsupported quantized numerical sample")
    if not count:
        return np.empty(0,dtype=np.float32),0,0
    first = offset // 32
    last = (offset + count + 31) // 32
    nblocks = last - first
    nbytes = nblocks * blockbytes
    if last * blockbytes > t["nbytes"]:
        raise ModelFormatError("Quantized sample exceeds tensor storage range")
    raw = _read_exact(t,t["data_offset"] + first * blockbytes,nbytes)
    blocks = np.frombuffer(raw,dtype=np.uint8).reshape(nblocks,blockbytes)
    d = blocks[:,:2].copy().view("<f2").astype(np.float32)
    with np.errstate(invalid="ignore", over="ignore"):
        if dtype == "Q8_0":
            values = blocks[:,2:].view(np.int8).astype(np.float32) * d
        else:
            packed = blocks[:,4:] if dtype == "Q4_1" else blocks[:,2:]
            values = np.concatenate((packed & 15,packed >> 4),axis=1).astype(np.float32)
            if dtype == "Q4_0":
                values = (values - 8) * d
            else:
                minimum = blocks[:,2:4].copy().view("<f2").astype(np.float32)
                values = values * d + minimum
    begin = offset - first * 32
    return values.reshape(-1)[begin:begin+count].copy(),nblocks,nbytes


def read_tensor(path: str | Path, name: str) -> np.ndarray:
    model, t = _tensor(path, name)
    if model["format"] == "gguf" and t["quantized"]:
        raise ModelFormatError("GGUF quantized tensors support bounded tensor_view only, not full materialization")
    if not t["readable"]:
        raise ModelFormatError(f"Quantized or unsupported tensor dtype: {t['dtype']}")
    # BF16 expands to float32 in memory.
    bytes_out = t["nbytes"] * (2 if t["dtype"] == "BF16" else 1)
    if max(bytes_out, t["nbytes"]) > MAX_COMPUTE_BYTES:
        raise ModelFormatError("Tensor exceeds bounded compute limit; inspect a sample instead")
    if model["format"] == "onnx":
        from .onnx_adapter import sample
        return sample(Path(t["source"]),name,0,t["params"]).reshape(t["shape"])
    start, length = _range(t)
    return _decode(_read_exact(t, start, length), t["dtype"]).reshape(t["shape"])


def stream_tensor(path: str | Path, name: str):
    model, t = _tensor(path, name)
    if model["format"] != "safetensors":
        raise ModelFormatError("This format is read-only; raw Safetensors export unsupported")
    def chunks():
        with Path(t["source"]).open("rb") as fp:
            fp.seek(t["data_offset"])
            remaining = t["nbytes"]
            while remaining:
                data = fp.read(min(CHUNK, remaining))
                if not data:
                    raise ModelFormatError("Tensor changed or truncated")
                remaining -= len(data)
                yield data
    return t["dtype"], t["shape"], chunks()


def raw_tensor(path: str | Path, name: str):
    model, t = _tensor(path, name)
    if model["format"] != "safetensors":
        raise ModelFormatError("This format is read-only; raw Safetensors export unsupported")
    if t["nbytes"] > MAX_RAW_BYTES:
        raise ModelFormatError("Tensor exceeds raw materialization limit; stream instead")
    return t["dtype"], t["shape"], _read_exact(t, t["data_offset"], t["nbytes"])


def tensor_view(path: str | Path, name: str, offset: int = 0, limit: int = 256) -> dict:
    model, t = _tensor(path, name)
    if not t["readable"]:
        raise ModelFormatError(f"Numerical view unsupported for dtype: {t['dtype']}")
    offset, limit = _integer(offset, "offset"), _integer(limit, "limit")
    if limit < 1 or limit > MAX_VIEW:
        raise ModelFormatError(f"Tensor view limit must be 1..{MAX_VIEW}")
    if offset > t["params"]:
        raise ModelFormatError("Tensor view offset beyond tensor")
    count = min(limit, t["params"] - offset)
    dequantized = model["format"] == "gguf" and t["dtype"] in GGUF_DEQUANT_SAMPLE
    blocks_read = compressed_bytes_read = None
    if dequantized:
        a,blocks_read,compressed_bytes_read = _gguf_dequant_sample(t,offset,count)
    elif model["format"] == "onnx":
        from .onnx_adapter import sample
        a = sample(Path(t["source"]),name,offset,count)
    else:
        start, length = _range(t, offset, count)
        a = _decode(_read_exact(t, start, length), t["dtype"])
    f = a.astype(np.float64)
    finite = np.isfinite(f)
    usable = f[finite]
    stats = {"scope": "full" if count == t["params"] else "sample",
             "count": count, "finite_count": int(finite.sum()), "nan_count": int(np.isnan(f).sum()),
             "inf_count": int(np.isinf(f).sum()), "zero_count": int((f == 0).sum()),
             "sparsity": float((f == 0).sum() / count) if count else None,
             "mean": None, "std": None, "min": None, "max": None, "norm": None}
    if usable.size:
        # Scale before computing norm/mean/std to avoid overflow with finite F64.
        mx = float(np.max(np.abs(usable)))
        scaled = usable / mx if mx else usable
        def safe(value):
            value = float(value)
            return value if math.isfinite(value) else None
        stats.update(mean=safe(float(np.mean(scaled)) * mx), std=safe(float(np.std(scaled)) * mx),
                     min=float(usable.min()), max=float(usable.max()),
                     norm=safe(float(np.linalg.norm(scaled)) * mx))
        # np.histogram can overflow or throw for finite extreme magnitudes
        # (e.g. all values exactly 1e100). Compute bin indices in [-1,1],
        # with a single intentional bin in the constant-value case.
        low, high = float(scaled.min()), float(scaled.max())
        if low == high:
            hist = np.array([usable.size])
            edges = np.array([float(usable.min()), float(usable.max())])
        else:
            bins = 24
            idx = np.clip(((scaled - low) / (high - low) * bins).astype(np.int64), 0, bins - 1)
            hist = np.bincount(idx, minlength=bins)
            edges = np.linspace(low, high, bins + 1) * mx
        histogram = {"counts": hist.tolist(),
                     "edges": [safe(x) for x in edges]}
    else:
        histogram = {"counts": [], "edges": []}
    # Preserve integer values; JSON clients may round >2^53 (raw bytes are exact).
    values = [v if bool(ok) else None for v,ok in zip(a.tolist(),finite)]
    cols = max(1, min(16, t["shape"][-1] if t["shape"] else 1, count or 1))
    rows = (count + cols - 1) // cols
    matrix = [values[i:i+cols] for i in range(0, count, cols)]
    if matrix and len(matrix[-1]) != cols:
        matrix[-1] += [None] * (cols - len(matrix[-1]))
    result = {"name": t["name"], "shape": t["shape"], "dtype": t["dtype"],
              "params": t["params"], "nbytes": t["nbytes"], "offset": offset,
              "limit": limit, "count": count, "values": values, "stats": stats,
              "histogram": histogram, "heatmap": {"rows": rows, "cols": cols, "values": matrix},
              "sampled": count != t["params"], "total": t["params"]}
    if dequantized:
        result.update(approximate=True,numeric_view="dequantized_sample",storage_dtype=t["dtype"],value_dtype="F32",
                      blocks_read=blocks_read,compressed_bytes_read=compressed_bytes_read,
                      value_semantics="Float32 reconstruction of stored quantized blocks; original unquantized weights are not recoverable.")
        stats["precision"] = "Decoded quantized values are approximations of pre-quantization weights; physical storage bytes are separate metadata."
    if t["dtype"] in ("I64", "U64"):
        result["exact_values"] = [str(v) for v in a.tolist()]
        stats["precision"] = "Float64 summaries may round 64-bit integer values; exact_values are decimal strings."
    return result


def encode_tensor(array, dtype: str) -> bytes:
    a = np.asarray(array)
    if dtype == "BF16":
        # Float32 to BF16 round-to-nearest-even, with NaNs kept NaN.
        with np.errstate(over="ignore", invalid="ignore"):
            converted = np.asarray(a, dtype="<f4")
        v = converted.view("<u4")
        bias = np.uint32(0x7FFF) + ((v >> np.uint32(16)) & np.uint32(1))
        rounded = ((v + bias) >> np.uint32(16)).astype("<u2")
        nan = ((v & np.uint32(0x7F800000)) == np.uint32(0x7F800000)) & (
            (v & np.uint32(0x007FFFFF)) != 0)
        rounded = np.where(nan, (v >> np.uint32(16)).astype("<u2") | np.uint16(0x40),
                           rounded).astype("<u2")
        # Detect finite inputs becoming infinity, including BF16 rounding.
        bfloat_infinite = ((rounded & np.uint16(0x7FFF)) == np.uint16(0x7F80))
        if a.dtype.kind in "fiu" and np.any(np.isfinite(a) & bfloat_infinite):
            raise ModelFormatError("Cannot encode finite value overflowing BF16")
        return rounded.tobytes(order="C")
    if dtype not in NP_DTYPES:
        raise ModelFormatError(f"Cannot encode unsupported dtype: {dtype}")
    target = np.dtype(NP_DTYPES[dtype])
    if target.kind in "iu" and a.dtype.kind in "ifub":
        bounds = np.iinfo(target)
        # NumPy casts out-of-range float/int with wraparound, reject.
        if a.dtype.kind == "f":
            # An int64 max converted to float64 rounds up to 2**63.
            # Exclusive power-of-two upper boundary avoids wrap at this edge.
            outside = (np.any(a < float(bounds.min))
                       or np.any(a >= float(int(bounds.max) + 1)))
        else:
            outside = np.any(a < bounds.min) or np.any(a > bounds.max)
        if not np.all(np.isfinite(a)) or outside:
            raise ModelFormatError("Cannot encode out-of-range integer tensor")
        if a.dtype.kind == "f" and not np.all(a == np.trunc(a)):
            raise ModelFormatError("Cannot silently truncate fractional values to integer dtype")
    with np.errstate(over="ignore", invalid="ignore"):
        result = np.asarray(a, dtype=target)
    if target.kind == "f" and a.dtype.kind in "fiu" and np.any(np.isfinite(a) & ~np.isfinite(result)):
        raise ModelFormatError("Cannot encode finite value overflowing destination dtype")
    return result.tobytes(order="C")


def write_safetensors(path: str | Path, tensors: Iterable[tuple[str,str,list[int],Any]],
                      metadata: dict[str,str] | None = None, *, publication_identity: bool = False):
    """Write a new file, accepting streamed chunks. No overwrite, no pickle."""
    out = Path(path).expanduser()
    if not portable_component(out.name):
        raise ModelFormatError("Unsafe portable output filename")
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Refusing to overwrite: {out}")
    parent = out.parent.resolve(strict=True)
    out = parent / out.name
    header: dict[str,dict] = {}
    if metadata is not None:
        if not isinstance(metadata, dict) or not all(
                isinstance(k, str) and isinstance(v, str) for k,v in metadata.items()):
            raise ModelFormatError("Invalid Safetensors metadata")
        header["__metadata__"] = dict(metadata)
    offset = 0
    payload_path = final_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=parent, prefix=".tensor-payload-", delete=False) as payload:
            payload_path = Path(payload.name)
            for name, dtype, shape, raw in tensors:
                if (not isinstance(name, str) or not name or len(name) > 4096 or name == "__metadata__"
                        or name in header or len(header) - int("__metadata__" in header) >= MAX_TENSORS):
                    raise ModelFormatError("Invalid/duplicate tensor name or too many tensors")
                if dtype not in SIZES:
                    raise ModelFormatError(f"Unsupported Safetensors dtype: {dtype}")
                shape, params = _shape(shape)
                expected = params * SIZES[dtype]
                iterable = [raw] if isinstance(raw, (bytes, bytearray, memoryview)) else raw
                written = 0
                for chunk in iterable:
                    if not isinstance(chunk, (bytes, bytearray, memoryview)):
                        raise ModelFormatError("Tensor payload must be bytes")
                    written += len(chunk)
                    if written > expected:
                        raise ModelFormatError(f"Incorrect tensor payload size: {name}")
                    payload.write(chunk)
                if written != expected:
                    raise ModelFormatError(f"Incorrect tensor payload size: {name}")
                header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset+expected]}
                offset += expected
        encoded = json.dumps(header, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
        encoded += b" " * ((-len(encoded)) % 8)
        if len(encoded) > MAX_HEADER:
            raise ModelFormatError("Output header exceeds size limit")
        with tempfile.NamedTemporaryFile(dir=parent, prefix=".model-write-", delete=False) as final:
            final_path = Path(final.name)
            final.write(struct.pack("<Q", len(encoded)))
            final.write(encoded)
            with payload_path.open("rb") as payload:
                while data := payload.read(CHUNK):
                    final.write(data)
            final.flush()
            os.fsync(final.fileno())
        # Hardlink is atomic and fails if someone creates the destination while
        # the transaction is being prepared. Temp and destination share a FS.
        st = final_path.lstat()
        os.link(final_path, out)
        return (out,(st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns)) if publication_identity else out
    finally:
        for temp in (payload_path, final_path):
            if temp:
                with contextlib.suppress(FileNotFoundError):
                    temp.unlink()
