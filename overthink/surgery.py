"""Reversible, validated Safetensors transformations.

The source is immutable; every apply creates a derivative and manifest.
Structural edits do NOT imply an executable HF architecture: the caller must
implement and validate a matching runtime, especially after grouped MoE.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Any
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
import time

import numpy as np

from . import modelio
from .path_policy import portable_component

MAX_OPS = 64
MAX_TENSORS = 50_000
MAX_EDIT_BYTES = 256 * 1024 * 1024
MAX_EXPERTS = 64
_FLOAT = {"F16", "BF16", "F32", "F64"}
_RAW_DTYPES = {
    "BOOL": "?", "U8": "u1", "I8": "i1", "U16": "<u2", "I16": "<i2",
    "U32": "<u4", "I32": "<i4", "U64": "<u8", "I64": "<i8",
    "F16": "<f2", "BF16": "<u2", "F32": "<f4", "F64": "<f8",
    # FP8 raw storage can be cloned/sliced losslessly, but never arithmetically.
    "F8_E4M3": "u1", "F8_E5M2": "u1", "F8_E8M0": "u1",
    "F8_E4M3FN": "u1", "F8_E4M3FNUZ": "u1", "F8_E5M2FNUZ": "u1",
    "C64": "<c8", "C128": "<c16",
}
_DTYPE_SIZE = {k: np.dtype(v).itemsize for k, v in _RAW_DTYPES.items()}


class SurgeryError(ValueError):
    """Invalid operation; no source checkpoint is modified."""


def _name(value: Any, label: str = "tensor") -> str:
    if not isinstance(value, str) or not value or len(value) > 1024 or value == "__metadata__" or any(ord(c) < 32 for c in value):
        raise SurgeryError(f"Invalid {label}")
    return value


def _number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SurgeryError(f"{label} must be a finite number")
    try:
        result = float(value)
    except OverflowError as error:
        raise SurgeryError(f"{label} must be finite") from error
    if not math.isfinite(result):
        raise SurgeryError(f"{label} must be finite")
    return result


def _integer(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SurgeryError(f"{label} must be an integer")
    return value


def _boolean(request: dict, key: str, default: bool = False) -> bool:
    value = request.get(key, default)
    if not isinstance(value, bool):
        raise SurgeryError(f"{key} must be a boolean")
    return value


def _shape_count(shape: tuple[int, ...] | list[int]) -> int:
    return math.prod(shape)


@dataclass(frozen=True)
class _Tensor:
    dtype: str
    shape: tuple[int, ...]
    nbytes: int
    raw: Callable[[], bytes | Iterable[bytes]]
    label: str

    @property
    def params(self) -> int:
        return _shape_count(self.shape)

    def meta(self, name: str) -> dict[str, Any]:
        return {"name": name, "shape": list(self.shape), "dtype": self.dtype,
                "params": self.params, "nbytes": self.nbytes}


def _read_bytes(tensor: _Tensor) -> bytes:
    if tensor.nbytes > MAX_EDIT_BYTES:
        raise SurgeryError(f"Tensor {tensor.label} exceeds {MAX_EDIT_BYTES // 1024**2} MiB edit limit")
    raw = tensor.raw()
    data = raw if isinstance(raw, bytes) else b"".join(raw)
    if len(data) != tensor.nbytes:
        raise SurgeryError(f"Unexpected source byte count for {tensor.label}")
    return data


def _raw_array(node: _Tensor) -> np.ndarray:
    if node.dtype not in _RAW_DTYPES:
        raise SurgeryError(f"No supported raw dtype for {node.dtype}")
    return np.frombuffer(_read_bytes(node), dtype=np.dtype(_RAW_DTYPES[node.dtype])).reshape(node.shape)


def _numeric_array(node: _Tensor) -> np.ndarray:
    arr = _raw_array(node)
    if node.dtype == "BF16":
        return (arr.astype(np.uint32) << 16).astype("<u4").view("<f4")
    if node.dtype not in _FLOAT and not (node.dtype.startswith("I") or node.dtype.startswith("U") or node.dtype == "BOOL"):
        raise SurgeryError(f"Numeric edits are unsupported for dtype {node.dtype}")
    return arr


def _encode_numeric(array: np.ndarray, dtype: str) -> bytes:
    """Reject overflows and non-finite results, unless input already contains them.

    Arithmetic caller rejects non-finite source values so edited tensors are
    never silently made invalid. Raw structural operations preserve bits.
    """
    if not np.all(np.isfinite(array)):
        raise SurgeryError("Numeric edit would produce NaN/Inf")
    if dtype in _FLOAT:
        with np.errstate(over="ignore", invalid="ignore"):
            raw = modelio.encode_tensor(array, dtype)
        # BF16 rounding can overflow a finite FP32 number, so verify stored bits.
        if dtype == "BF16":
            raw_values = np.frombuffer(raw, dtype="<u2").astype(np.uint32)
            decoded = (raw_values << 16).astype("<u4").view("<f4")
        else:
            decoded = np.frombuffer(raw, dtype=_RAW_DTYPES[dtype])
        if not np.all(np.isfinite(decoded)):
            raise SurgeryError(f"Numeric edit cannot be represented in {dtype}")
        return raw
    if dtype not in _RAW_DTYPES or dtype.startswith("F8"):
        raise SurgeryError(f"Numeric edits are unsupported for dtype {dtype}")
    target = np.dtype(_RAW_DTYPES[dtype])
    if dtype == "BOOL":
        if not np.all((array == 0) | (array == 1)):
            raise SurgeryError("BOOL edits must be 0 or 1")
    else:
        info = np.iinfo(target)
        if np.any(array != np.trunc(array)) or np.any(array < info.min) or np.any(array > info.max):
            raise SurgeryError(f"Edit is fractional or out of range for {dtype}")
    return np.asarray(array, dtype=target).tobytes(order="C")


def _edit_cap(*nodes: _Tensor) -> None:
    # Limit each tensor and the aggregate for operations that concatenate.
    if sum(n.nbytes for n in nodes) > MAX_EDIT_BYTES:
        raise SurgeryError(f"Operation exceeds {MAX_EDIT_BYTES // 1024**2} MiB working tensor limit")


def _new_node(dtype: str, shape: tuple[int, ...], raw: Callable[[], bytes | Iterable[bytes]], label: str) -> _Tensor:
    if dtype not in _DTYPE_SIZE:
        raise SurgeryError(f"Unsupported transformation dtype {dtype}")
    nbytes = _shape_count(shape) * _DTYPE_SIZE[dtype]
    if nbytes > MAX_EDIT_BYTES:
        raise SurgeryError(f"Edited tensor {label} exceeds the working tensor limit")
    return _Tensor(dtype, shape, nbytes, raw, label)


def _axis(value: Any, rank: int) -> int:
    index = _integer(value, "axis")
    if index < 0:
        index += rank
    if not 0 <= index < rank:
        raise SurgeryError("Axis out of range")
    return index


def _slice_node(node: _Tensor, axis: int, lo: int, hi: int, label: str) -> _Tensor:
    _edit_cap(node)
    shape = list(node.shape)
    shape[axis] = hi - lo
    def raw() -> bytes:
        arr = _raw_array(node)
        slices = [slice(None)] * arr.ndim
        slices[axis] = slice(lo, hi)
        return np.ascontiguousarray(arr[tuple(slices)]).tobytes()
    return _new_node(node.dtype, tuple(shape), raw, label)


def _select_node(node:_Tensor,axis:int,indices:list[int],label:str)->_Tensor:
    _edit_cap(node)
    shape=list(node.shape)
    shape[axis]=len(indices)
    choices=tuple(indices)
    def raw():
        return np.ascontiguousarray(np.take(_raw_array(node),choices,axis=axis)).tobytes()
    return _new_node(node.dtype,tuple(shape),raw,label)


def _concat_node(nodes: list[_Tensor], axis: int, label: str) -> _Tensor:
    if len(nodes) < 2:
        raise SurgeryError("Merge requires at least two tensors")
    _edit_cap(*nodes)
    first = nodes[0]
    shape = list(first.shape)
    if any(n.dtype != first.dtype or len(n.shape) != len(shape) for n in nodes):
        raise SurgeryError("Merge requires matching dtype and rank")
    for n in nodes[1:]:
        if any(n.shape[i] != shape[i] for i in range(len(shape)) if i != axis):
            raise SurgeryError("Merge shape mismatch outside concatenation axis")
    shape[axis] = sum(n.shape[axis] for n in nodes)
    def raw() -> bytes:
        return np.concatenate([_raw_array(n) for n in nodes], axis=axis).tobytes(order="C")
    return _new_node(first.dtype, tuple(shape), raw, label)


def _scalar_bytes(value: int | float, dtype: str) -> bytes:
    if dtype in _FLOAT:
        return _encode_numeric(np.array([value], dtype=np.float64), dtype)
    if dtype == "BOOL":
        if value not in (0, 1):
            raise SurgeryError("BOOL edits must be 0 or 1")
        return bytes([int(value)])
    if dtype not in _RAW_DTYPES or not dtype.startswith(("I", "U")):
        raise SurgeryError(f"Slice values unsupported for {dtype}")
    target = np.dtype(_RAW_DTYPES[dtype])
    info = np.iinfo(target)
    # Python integer comparison avoids rounding 2**63-1 to 2**63 in float.
    if value != math.trunc(value) or int(value) < int(info.min) or int(value) > int(info.max):
        raise SurgeryError(f"Slice value is not representable in {dtype}")
    return np.asarray([int(value)], dtype=target).tobytes()


def _chunks(node: _Tensor, size: int = 1024 * 1024):
    """Iterate aligned chunks even for a lazily evaluated source expression."""
    raw = node.raw()
    iterable = (raw[i:i+size] for i in range(0, len(raw), size)) if isinstance(raw, bytes) else raw
    pending = b""
    seen = 0
    for part in iterable:
        if pending:
            part = pending + part
        # Accept generator chunks of arbitrary length, process in bounded slices.
        aligned = len(part) - (len(part) % _DTYPE_SIZE[node.dtype])
        for pos in range(0, aligned, size):
            chunk = part[pos:min(aligned,pos+size)]
            seen += len(chunk)
            yield chunk
        pending = part[aligned:]
    if pending or seen != node.nbytes:
        raise SurgeryError(f"Unexpected source byte count for {node.label}")


def _arithmetic_node(node: _Tensor, op: str, value: int | float, start: int | None = None, stop: int | None = None) -> _Tensor:
    if op in {"scale", "add_scalar"} and node.dtype not in _FLOAT:
        raise SurgeryError("Arithmetic scaling/addition is supported only on floating point tensors; quantized/integer weights require an architecture-specific converter")
    if node.dtype not in _RAW_DTYPES or node.dtype.startswith(("F8", "C")):
        raise SurgeryError(f"Numeric edits unsupported for {node.dtype}")
    scalar = _scalar_bytes(value, node.dtype) if op == "set_slice" else b""
    def raw():
        if op == "zero":
            remaining = node.nbytes
            while remaining:
                amount = min(remaining, 1024 * 1024)
                yield bytes(amount)
                remaining -= amount
            return
        offset = 0
        itemsize = _DTYPE_SIZE[node.dtype]
        for chunk in _chunks(node):
            if op == "set_slice":
                # Preserve every untouched bit, including NaNs, large integers and signed zeros.
                end = offset + len(chunk) // itemsize
                lo, hi = max(offset, start), min(end, stop)
                if hi > lo:
                    left, right = (lo-offset)*itemsize, (hi-offset)*itemsize
                    chunk = chunk[:left] + scalar*(hi-lo) + chunk[right:]
                yield chunk
                offset = end
                continue
            arr = np.frombuffer(chunk, dtype=_RAW_DTYPES[node.dtype])
            if node.dtype == "BF16":
                arr = (arr.astype(np.uint32) << 16).astype("<u4").view("<f4")
            arr = arr.astype(np.float64)
            if not np.all(np.isfinite(arr)):
                raise SurgeryError("Arithmetic source contains NaN/Inf; inspect and repair it explicitly")
            with np.errstate(over="ignore", invalid="ignore"):
                if op == "scale":
                    arr *= value
                else:
                    arr += value
            yield _encode_numeric(arr, node.dtype)
    return _Tensor(node.dtype, node.shape, node.nbytes, raw, node.label)


def _source_nodes(path: str | Path) -> tuple[dict[str, _Tensor], dict[str, Any]]:
    path = Path(path)
    info = modelio.inspect_model(path)
    fmt = str(info.get("format", "")).lower()
    if fmt != "safetensors" or not all(t.get("dtype") in _DTYPE_SIZE for t in info["tensors"]):
        raise SurgeryError("Surgery only supports known Safetensors dtypes; GGUF, ONNX and incompatible quantization are inspection-only")
    nodes = {}
    for meta in info["tensors"]:
        name = _name(meta["name"])
        if name in nodes:
            raise SurgeryError(f"Duplicate tensor name {name}")
        def source_raw(name=name):
            # Use a generator for unedited large tensors, avoiding eager checkpoint loading.
            if hasattr(modelio, "stream_tensor"):
                return modelio.stream_tensor(path, name)[2]
            return modelio.raw_tensor(path, name)[2]
        nodes[name] = _Tensor(meta["dtype"], tuple(meta["shape"]), int(meta["nbytes"]), source_raw, name)
    return nodes, info


def _decoder_layers(nodes: dict[str,_Tensor], prefix: str | None) -> tuple[str,dict[int,dict[str,_Tensor]]]:
    candidates = {}
    pattern = re.compile(r"^(.*(?:\.|^)layers)\.([0-9]+)\.(.+)$")
    for name,node in nodes.items():
        match = pattern.match(name)
        if not match:
            continue
        head,index,suffix = match.groups()
        # This is a decoder-only plan; vision/audio/encoder/MTP layouts have
        # independent counts and must not be accidentally remapped.
        lowered = head.lower().split(".")
        if any(part.startswith(("vision","visual","audio","encoder","mtp")) for part in lowered):
            continue
        number=int(index)
        if str(number)!=index:  # avoid ambiguous padded layer IDs
            raise SurgeryError("Numbered decoder layer contains a noncanonical index")
        candidates.setdefault(head,{}).setdefault(number,{})[suffix]=node
    if prefix is None:
        if len(candidates)!=1:
            raise SurgeryError("Provide the exact decoder layer prefix (multiple or no candidates)")
        prefix=next(iter(candidates))
    prefix=_name(prefix,"layer prefix").rstrip(".")
    if prefix not in candidates:
        raise SurgeryError("Unsupported or unknown numbered decoder layer prefix")
    layers=candidates[prefix]
    if sorted(layers)!=list(range(len(layers))) or not layers:
        raise SurgeryError("Decoder tensor layers must be contiguous and numbered from zero")
    return prefix,layers


def _initial_graph(info:dict,prefix:str,layers:dict) -> dict:
    cfg=info.get("config",{})
    if not isinstance(cfg,dict):
        cfg={}
    is_text=isinstance(cfg.get("text_config"),dict)
    text_cfg=cfg["text_config"] if is_text else cfg
    field_prefix="text_config." if is_text else ""
    count=text_cfg.get("num_hidden_layers")
    if count is not None and (isinstance(count,bool) or count!=len(layers)):
        raise SurgeryError("Config decoder layer count differs from numbered tensor layers")
    types=text_cfg.get("layer_types")
    verified=isinstance(types,list)
    if verified:
        if len(types)!=len(layers) or not all(isinstance(t,str) and t for t in types):
            raise SurgeryError("config.layer_types does not match decoder tensor layer count")
        types=list(types)
    else:
        types=[]
        for i in range(len(layers)):
            keys=layers[i].keys()
            if any(k.startswith(("linear_attn.","linear_attention.")) for k in keys):
                types.append("linear_attention")
            elif any(k.startswith(("self_attn.","attention.","attn.")) for k in keys):
                types.append("full_attention")
            else:
                types.append("unknown")
    return {"prefix":prefix,"original_count":len(layers),"original_types":types.copy(),
            "current_types":types.copy(),"origins":list(range(len(layers))),
            "field_prefix":field_prefix,"explicit_layer_types":verified,
            "layer_types_provenance":"configuration" if verified else "tensor_name_inference"}


def _layer_order(op:str,request:dict,size:int) -> list[int]:
    if op=="layer_swap":
        a=_integer(request.get("a"),"a")
        b=_integer(request.get("b"),"b")
        if not 0<=a<size or not 0<=b<size or a==b:
            raise SurgeryError("Swap requires two distinct valid layer indices")
        order=list(range(size))
        order[a],order[b]=order[b],order[a]
        return order
    if op=="layer_drop":
        i=_integer(request.get("index"),"index")
        if not 0<=i<size or size<=1:
            raise SurgeryError("Drop requires a valid layer; cannot remove the last layer")
        return [n for n in range(size) if n!=i]
    if op=="layer_clone":
        i=_integer(request.get("index"),"index")
        position=_integer(request.get("insert_at",size),"insert_at")
        if not 0<=i<size or not 0<=position<=size:
            raise SurgeryError("Clone requires a valid source index and insertion position")
        order=list(range(size))
        order.insert(position,i)
        return order
    order=request.get("order")
    if not isinstance(order,list) or len(order)!=size:
        raise SurgeryError("Reorder requires all decoder layer indices")
    order=[_integer(n,"index") for n in order]
    if sorted(order)!=list(range(size)):
        raise SurgeryError("Reorder must be a permutation of all layer indices")
    return order


def _remap_layers(nodes:dict[str,_Tensor],prefix:str,layers:dict,order:list[int]):
    old_names={f"{prefix}.{i}.{suffix}" for i,tensors in layers.items() for suffix in tensors}
    updated={name:t for name,t in nodes.items() if name not in old_names}
    for new,old in enumerate(order):
        for suffix,node in layers[old].items():
            name=f"{prefix}.{new}.{suffix}"
            if name in updated:
                raise SurgeryError(f"Layer remap collision: {name}")
            updated[name]=node
    return updated


def _graph_manifest(state:dict) -> dict:
    current=state["current_types"]
    prefix=state["field_prefix"]
    proposed=[{"path":prefix+"num_hidden_layers","value":len(current)}]
    if state["explicit_layer_types"]:
        proposed.append({"path":prefix+"layer_types","value":current})
    return {"prefix":state["prefix"],"original_count":state["original_count"],
            "final_count":len(current),"original_layer_types":state["original_types"],
            "final_layer_types":current,"layer_types_provenance":state["layer_types_provenance"],
            "final_to_original_layer":state["origins"],"proposed_config_patch":proposed,
            "status":"graph_plan_requires_runtime_adapter",
            "warnings":["Config patch is a proposal, not an executable derivative config. Validate all layer-specific caches, auxiliary heads and state schedules in a matching runtime."]}


def _operations(path: str | Path, operations: list[dict[str, Any]]) -> tuple[dict[str, _Tensor], dict[str, Any]]:
    if not isinstance(operations, list) or not operations or len(operations) > MAX_OPS:
        raise SurgeryError(f"Provide 1–{MAX_OPS} operations")
    nodes, info = _source_nodes(path)
    original = sum(n.params for n in nodes.values())
    original_bytes = sum(n.nbytes for n in nodes.values())
    edits: list[dict[str, Any]] = []
    graph_states: dict[str,dict] = {}
    warnings: list[str] = []
    structural = False
    precision_changed = False

    def get(name: Any) -> _Tensor:
        name = _name(name)
        if name not in nodes:
            raise SurgeryError(f"Unknown tensor: {name}")
        return nodes[name]

    def free(name: Any) -> str:
        name = _name(name, "destination")
        if name in nodes:
            raise SurgeryError(f"Destination tensor already exists: {name}")
        return name

    def add_warning(w: str) -> None:
        if w not in warnings:
            warnings.append(w)

    for op_index, request in enumerate(operations):
        if not isinstance(request, dict):
            raise SurgeryError(f"Operation {op_index + 1} must be an object")
        op = request.get("op")
        if not isinstance(op, str):
            raise SurgeryError("Missing op name")
        edit: dict[str, Any] = {"op": op}
        if op in {"scale", "add_scalar", "zero", "set_slice"}:
            name = _name(request.get("tensor"))
            node = get(name)
            if op == "scale":
                value = _number(request.get("factor"), "factor")
            elif op in {"add_scalar", "set_slice"}:
                raw_value = request.get("value")
                value = _number(raw_value, "value")
                if op == "set_slice" and isinstance(raw_value, int) and not isinstance(raw_value, bool):
                    value = raw_value
            else:
                value = 0.0
            start = stop = None
            if op == "set_slice":
                start = _integer(request.get("start"), "start")
                stop = _integer(request.get("stop"), "stop")
                if not 0 <= start < stop <= node.params:
                    raise SurgeryError("Flat slice must obey 0 <= start < stop <= flattened tensor size")
                edit.update({"start": start, "stop": stop})
            nodes[name] = _arithmetic_node(node, op, value, start, stop)
            edit.update({"tensor": name, "shape": list(node.shape), "dtype": node.dtype, "value": value})
            add_warning("Value edits preserve storage shapes, not model behavior. Run runtime validation before use.")
        elif op == "cast_dtype":
            name = _name(request.get("tensor"))
            node = get(name)
            target = request.get("dtype")
            allowed = {"F32", "F16", "BF16"}
            if not isinstance(target,str) or target not in allowed or node.dtype not in allowed:
                raise SurgeryError("cast_dtype supports only F32, F16 and BF16 source/target")
            if target == node.dtype:
                raise SurgeryError("cast_dtype target equals source dtype")
            def cast_raw(node=node,target=target):
                for chunk in _chunks(node):
                    a = np.frombuffer(chunk,dtype=_RAW_DTYPES[node.dtype])
                    if node.dtype == "BF16":
                        a = (a.astype(np.uint32)<<16).astype("<u4").view("<f4")
                    # Reject non-finite input and finite values overflowing target.
                    yield _encode_numeric(a,target)
            nodes[name] = _Tensor(target,node.shape,node.params*_DTYPE_SIZE[target],cast_raw,name)
            edit.update({"tensor":name,"shape":list(node.shape),"source_dtype":node.dtype,"dtype":target,
                         "source_bytes":node.nbytes,"bytes":nodes[name].nbytes})
            precision_changed = True
            add_warning("Precision conversion rounds values and can underflow; apply rejects NaN/Inf and overflow. Mixed checkpoint storage dtypes do not guarantee lower inference memory or latency. Native runtime compatibility must be validated.")
        elif op in {"clone", "rename"}:
            name = _name(request.get("tensor"))
            node = get(name)
            new = free(request.get("new_name"))
            nodes[new] = node
            if op == "rename":
                del nodes[name]
            edit.update({"tensor": name, "new_name": new, "shape": list(node.shape), "dtype": node.dtype})
            structural = True
        elif op in {"permute", "transpose"}:
            name = _name(request.get("tensor"))
            node = get(name)
            rank = len(node.shape)
            axes = request.get("axes")
            if op == "transpose" and axes is None:
                if rank != 2:
                    raise SurgeryError("Default transpose only supports rank 2; supply axes")
                axes = [1,0]
            if not isinstance(axes,list) or len(axes)!=rank:
                raise SurgeryError("Permutation axes must match tensor rank")
            axes = [_axis(a,rank) for a in axes]
            if len(set(axes))!=rank:
                raise SurgeryError("Permutation axes must be distinct")
            _edit_cap(node)
            shape = tuple(node.shape[a] for a in axes)
            def permuted(node=node, axes=tuple(axes)):
                return np.ascontiguousarray(_raw_array(node).transpose(axes)).tobytes()
            nodes[name] = _new_node(node.dtype,shape,permuted,name)
            edit.update({"tensor":name,"axes":axes,"shape":list(shape)})
            structural = True
        elif op == "reshape":
            name = _name(request.get("tensor"))
            node = get(name)
            shape = request.get("shape")
            if not isinstance(shape,list) or len(shape)>32:
                raise SurgeryError("Reshape shape must be a list (rank <=32)")
            shape = tuple(_integer(d,"dimension") for d in shape)
            if any(d<0 for d in shape) or _shape_count(shape)!=node.params:
                raise SurgeryError("Reshape must preserve the number of elements")
            nodes[name] = _Tensor(node.dtype,shape,node.nbytes,node.raw,name)
            edit.update({"tensor":name,"shape":list(shape)})
            structural = True
        elif op == "replace":
            name = _name(request.get("tensor"))
            node = get(name)
            if "from_tensor" in request:
                other_name = _name(request.get("from_tensor"))
                other = get(other_name)
                if (node.dtype,node.shape)!=(other.dtype,other.shape):
                    if not _boolean(request,"allow_shape_change"):
                        raise SurgeryError("Replacement dtype/shape must match unless allow_shape_change=true")
                    structural = True
                nodes[name] = other
                edit.update({"tensor":name,"from_tensor":other_name,"shape":list(other.shape),"dtype":other.dtype})
            else:
                values = request.get("values")
                if not isinstance(values,list) or len(values)!=node.params or len(values)>65536:
                    raise SurgeryError("Replace values require an exact flat element list (max 65,536 items)")
                raw = bytearray()
                for v in values:
                    _number(v,"value")
                    raw.extend(_scalar_bytes(v,node.dtype))
                payload = bytes(raw)
                nodes[name] = _Tensor(node.dtype,node.shape,node.nbytes,lambda payload=payload: payload,name)
                edit.update({"tensor":name,"shape":list(node.shape),"dtype":node.dtype,"values":len(values)})
            add_warning("Value replacements can alter numerical behavior; runtime validation is required.")
        elif op == "split":
            name = _name(request.get("tensor"))
            node = get(name)
            axis = _axis(request.get("axis", 0), len(node.shape))
            names = request.get("names") or request.get("new_names")
            if not isinstance(names, list) or len(names) < 2 or len(names) > MAX_EXPERTS:
                raise SurgeryError("split needs a list of 2–64 distinct names")
            names = [free(n) for n in names]
            if len(set(names)) != len(names):
                raise SurgeryError("Duplicate split destination")
            sizes = request.get("sizes")
            if sizes is None:
                if node.shape[axis] % len(names):
                    raise SurgeryError("Equal split requires divisibility; specify sizes")
                sizes = [node.shape[axis] // len(names)] * len(names)
            if not isinstance(sizes, list) or len(sizes) != len(names):
                raise SurgeryError("sizes must match names")
            sizes = [_integer(s, "size") for s in sizes]
            if any(s <= 0 for s in sizes) or sum(sizes) != node.shape[axis]:
                raise SurgeryError("Split sizes must be positive and sum to the source axis")
            i = 0
            for new, size in zip(names, sizes):
                nodes[new] = _slice_node(node, axis, i, i + size, new)
                i += size
            if not _boolean(request,"keep_original"):
                del nodes[name]
            edit.update({"tensor": name, "axis": axis, "names": names, "sizes": sizes})
            structural = True
        elif op == "merge":
            names = request.get("tensors")
            if not isinstance(names, list) or len(names) < 2 or len(names) > MAX_EXPERTS or len(set(map(str, names))) != len(names):
                raise SurgeryError("merge needs 2–64 distinct tensor names")
            names = [_name(n) for n in names]
            operands = [get(n) for n in names]
            axis = _axis(request.get("axis", 0), len(operands[0].shape))
            new = free(request.get("new_name"))
            nodes[new] = _concat_node(operands, axis, new)
            if not _boolean(request,"keep_original"):
                for n in names:
                    del nodes[n]
            edit.update({"tensors": names, "new_name": new, "axis": axis, "shape": list(nodes[new].shape)})
            structural = True
        elif op in {"layer_swap","layer_drop","layer_clone","layer_reorder"}:
            prefix,layers = _decoder_layers(nodes,request.get("prefix"))
            if prefix not in graph_states:
                graph_states[prefix]=_initial_graph(info,prefix,layers)
            state=graph_states[prefix]
            if len(state["current_types"])!=len(layers):
                raise SurgeryError("Layer plan conflicts with a prior tensor structure change")
            order=_layer_order(op,request,len(layers))
            previous_types=state["current_types"].copy()
            nodes=_remap_layers(nodes,prefix,layers,order)
            state["current_types"]=[previous_types[i] for i in order]
            state["origins"]=[state["origins"][i] for i in order]
            edit.update({"prefix":prefix,"before_count":len(layers),"after_count":len(order),
                         "new_to_previous_layer":order,"before_layer_types":previous_types,
                         "after_layer_types":state["current_types"].copy(),
                         "runtime_compatible":False})
            structural=True
            add_warning("Whole-layer edits remap all numbered decoder tensors. They do not preserve function; proposed layer count/types need a dedicated graph adapter and state-cache revalidation. Auxiliary head schedules and shared weights may need manual changes.")
        elif op == "compact_ffn":
            prefix = _name(request.get("prefix"),"prefix").rstrip(".")
            names=[f"{prefix}.{part}_proj.weight" for part in ("gate","up","down")]
            gate,up,down=[get(n) for n in names]
            if any(len(n.shape)!=2 or n.dtype not in _FLOAT for n in (gate,up,down)):
                raise SurgeryError("Compact SwiGLU requires rank-2 floating projections")
            if gate.shape!=up.shape or down.shape!=(gate.shape[1],gate.shape[0]) or len({gate.dtype,up.dtype,down.dtype})!=1:
                raise SurgeryError("Incompatible SwiGLU gate/up/down dimensions or dtype")
            if any(f"{prefix}.{part}_proj.bias" in nodes for part in ("gate","up","down")):
                raise SurgeryError("Compact FFN supports bias-free SwiGLU only")
            width,hidden=gate.shape
            if "indices" in request:
                values=request["indices"]
                if not isinstance(values,list) or len(values)<1 or len(values)>=width:
                    raise SurgeryError("Provide a nonempty subset of fewer than all FFN channel indices")
                indices=[_integer(v,"channel index") for v in values]
                if len(set(indices))!=len(indices) or min(indices)<0 or max(indices)>=width:
                    raise SurgeryError("Compact FFN channels must be distinct and in range")
                selection="explicit_indices"
            else:
                keep=_integer(request.get("width"),"width")
                if not 1<=keep<width:
                    raise SurgeryError("Compact FFN width must be between 1 and original width-1")
                if request.get("selection","first")!="first":
                    raise SurgeryError("Only explicit indices or first-channel dense baseline supported")
                indices=list(range(keep))
                selection="first_channels_baseline"
            for n,node,axis in zip(names,(gate,up,down),(0,0,1)):
                nodes[n]=_select_node(node,axis,indices,n)
            edit.update({"prefix":prefix,"selection":selection,"original_width":width,
                         "compact_width":len(indices),"hidden":hidden,"selected_indices":indices,
                         "modified_shapes":{n:list(nodes[n].shape) for n in names},
                         "runtime_compatible":False})
            structural=True
            add_warning("Compact FFN removes unselected channels exactly; it does not preserve the original function. The architecture must instantiate the changed intermediate widths. Compare against MoE with matched active width, and validate end-to-end quality after calibration/distillation.")
        elif op in {"grouped_moe", "moe", "swiglu_to_moe"}:
            prefix = _name(request.get("prefix"), "prefix").rstrip(".")
            if not prefix:
                raise SurgeryError("Invalid SwiGLU prefix")
            groups = _integer(request.get("groups", 4), "groups")
            copies = _integer(request.get("copies", 2), "copies")
            if groups < 2 or copies < 2 or groups * copies > MAX_EXPERTS:
                raise SurgeryError("Grouped MoE requires groups/copies >= 2, at most 64 total experts")
            names = [f"{prefix}.{part}_proj.weight" for part in ("gate", "up", "down")]
            gate, up, down = [get(n) for n in names]
            if any(len(n.shape) != 2 or n.dtype not in _FLOAT for n in (gate, up, down)):
                raise SurgeryError("SwiGLU projections must be floating rank-2 weights")
            if gate.shape != up.shape or down.shape != (gate.shape[1], gate.shape[0]) or len({gate.dtype, up.dtype, down.dtype}) != 1:
                raise SurgeryError("Incompatible SwiGLU gate/up/down dimensions or dtype")
            if any(f"{prefix}.{part}_proj.bias" in nodes for part in ("gate", "up", "down")):
                raise SurgeryError("This transformation supports bias-free SwiGLU only")
            width, hidden = gate.shape
            if width <= 0 or hidden <= 0 or width % groups:
                raise SurgeryError("SwiGLU intermediate width must be positive and divisible by groups")
            part_width = width // groups
            new_names = [f"{prefix}.experts.{g}.{c}.{part}" for g in range(groups)
                         for c in range(copies) for part in ("gate", "up", "down")]
            router = f"{prefix}.router.weight"
            loop = f"{prefix}.loop_gates.0"
            for n in new_names + [router, loop]:
                free(n)
            # Each group has independent copies; summing one copy from every group
            # retains the source function modulo numerical accumulation rounding.
            for g in range(groups):
                lo, hi = g * part_width, (g + 1) * part_width
                pieces = [_slice_node(n, axis, lo, hi, f"{prefix}.{g}.{part}")
                          for n, axis, part in zip((gate, up, down), (0, 0, 1), ("gate", "up", "down"))]
                for c in range(copies):
                    for part, piece in zip(("gate", "up", "down"), pieces):
                        nodes[f"{prefix}.experts.{g}.{c}.{part}"] = piece
            router_shape = (groups * copies, hidden)
            router_size = _shape_count(router_shape) * _DTYPE_SIZE[gate.dtype]
            nodes[router] = _new_node(gate.dtype, router_shape, lambda size=router_size: bytes(size), router)
            nodes[loop] = _new_node(gate.dtype, (), lambda size=_DTYPE_SIZE[gate.dtype]: bytes(size), loop)
            for n in names:
                del nodes[n]
            edit.update({"prefix": prefix, "groups": groups, "copies": copies,
                         "expert_count": groups * copies, "active_experts": groups, "expert_width": part_width,
                         "router": router, "loop_gate": loop,
                         "removed": names, "created": new_names + [router, loop]})
            structural = True
            add_warning("Grouped MoE preserves each original FFN channel across one selected expert per group at initialization. Independent top-k is not equivalent. A custom grouped-sum runtime and full-logit/cache validation are required.")
        else:
            raise SurgeryError(f"Unknown operation: {op}")
        if len(nodes) > MAX_TENSORS:
            raise SurgeryError("Result exceeds tensor count limit")
        edits.append(edit)

    if structural:
        add_warning("Structural edits alter tensor names/shapes/graph. Standard HF/GGUF loaders cannot infer the derivative graph; use an explicit runtime adapter. Original config is not a derivative config.")
    result = sum(n.params for n in nodes.values())
    result_bytes = sum(n.nbytes for n in nodes.values())
    plan = {"ok": True, "source": str(path), "source_format": info["format"],
            "original_parameters": original, "parameters": result, "parameter_delta": result - original,
            "original_bytes": original_bytes, "bytes": result_bytes, "byte_delta": result_bytes - original_bytes,
            "tensor_count": len(nodes), "structural": structural,
            "ops": len(edits), "edits": edits, "warnings": warnings, "operations": operations,
            "graph_edits": [_graph_manifest(state) for state in graph_states.values()],
            "validation": "metadata_preflight_only", "precision_changed": precision_changed,
            "runtime_compatible": not structural and not precision_changed,
            "tensors": [n.meta(name) for name, n in nodes.items()]}
    return nodes, plan


def dry_run(path: str | Path, operations: list[dict[str, Any]]) -> dict[str, Any]:
    """Validate an edit plan and predict output metadata without reading full data."""
    _, plan = _operations(path, operations)
    return plan


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def apply_operations(path: str | Path, operations: list[dict[str, Any]], output_path: str | Path) -> dict[str, Any]:
    """Export a new derivative; existing files must not be replaced."""
    source = Path(path).resolve()
    output = Path(output_path)
    if not portable_component(output.name):
        raise SurgeryError("Unsafe portable derivative filename")
    if output.suffix.lower() != ".safetensors":
        raise SurgeryError("Derivative output path must end in .safetensors")
    if output.resolve() == source or (source.is_dir() and source in output.resolve().parents):
        raise SurgeryError("Do not place derivative inside source checkpoint")
    manifest = Path(str(output) + ".manifest.json")
    if output.exists() or output.is_symlink() or manifest.exists() or manifest.is_symlink():
        raise FileExistsError("Derivative or manifest already exists")
    if not output.parent.is_dir():
        raise SurgeryError("Output parent directory must exist")
    source_info = modelio.inspect_model(source)
    config_bytes = json.dumps(source_info.get("config",{}), sort_keys=True, separators=(",",":"),
                              ensure_ascii=False, allow_nan=False).encode("utf-8")
    source_config_sha256 = hashlib.sha256(config_bytes).hexdigest()
    sources = [Path(p) for p in source_info.get("files", [])]
    def identity(p: Path):
        try:
            st = p.stat()
        except FileNotFoundError:
            return None
        return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    source_dir = source if source.is_dir() else source.parent
    # Track absence as well, because a concurrently added config or index can
    # alter interpretation. Fingerprints themselves remain weight-shard only.
    sidecars = [source_dir / "config.json", source_dir / "model.safetensors.index.json"]
    originals = {p: identity(p) for p in sources + sidecars}
    if any(originals[p] is None for p in sources):
        raise SurgeryError("Source weights disappeared while planning")
    nodes, plan = _operations(source, operations)
    if (modelio.inspect_model(source) != source_info
            or any(identity(p) != before for p,before in originals.items())):
        raise SurgeryError("Source model changed while being planned; retry with an immutable snapshot")
    # Fingerprint each model shard so the sidecar can reproduce the exact input,
    # not just a filename. Never expose upload/download credentials.
    fingerprints = [{"name": p.name, "bytes": originals[p][2], "sha256": _file_hash(p)} for p in sources]
    if any(identity(p) != before for p,before in originals.items()):
        raise SurgeryError("Source model changed while being fingerprinted; retry with an immutable snapshot")
    # Preserve original format metadata for shape-preserving edits; structural
    # transforms receive explicit derivative flags instead of stale graph metadata.
    metadata = dict(source_info.get("metadata", {})) if not plan["structural"] else {}
    metadata = {k:v for k,v in metadata.items() if isinstance(k,str) and isinstance(v,str)}
    metadata.update({"overthink.schema":"1","overthink.structural":str(plan["structural"]).lower(),
                     "overthink.runtime_validation":"not_run"})
    # Writer may need a data spool plus final file; reserve generous overhead.
    free = shutil.disk_usage(output.parent).free
    if free < 2 * plan["bytes"] + 1024 * 1024:
        raise SurgeryError("Not enough free space for derivative and temporary spool")
    # The writer's publication is atomic and refuses overwrite.
    # If manifest publication fails after file creation, remove only our staged export.
    published_identity = None
    staged_path: Path | None = None
    def is_our_output():
        try:
            st = output.lstat()
            return published_identity is not None and (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns) == published_identity
        except FileNotFoundError:
            return False
    try:
        _, published_identity = modelio.write_safetensors(output, ((n, v.dtype, list(v.shape), v.raw()) for n, v in nodes.items()), metadata=metadata, publication_identity=True)
        if not is_our_output():
            raise SurgeryError("Derivative changed immediately after publication")
        if any(identity(p) != before for p,before in originals.items()):
            raise SurgeryError("Source model changed during export; derivative discarded")
        verified = modelio.inspect_model(output)
        expected = {n: (v.dtype, list(v.shape), v.nbytes) for n, v in nodes.items()}
        actual = {t["name"]: (t["dtype"], t["shape"], t["nbytes"]) for t in verified["tensors"]}
        if actual != expected:
            raise SurgeryError("Export verification failed: metadata differs from plan")
        report = {**plan, "output_path": str(output), "manifest_path": str(manifest),
                  "validation": "export_metadata_verified", "runtime_validation": "not_run",
                  "output_sha256": _file_hash(output), "source_fingerprints": fingerprints,
                  "source_config_canonical_sha256": source_config_sha256,
                  "created_at_unix": time.time(),
                  "schema_version": 1}
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=output.parent,
                                         prefix=".surgery-manifest-", delete=False) as temp:
            staged_path = Path(temp.name)
            json.dump(report, temp, ensure_ascii=False, indent=2, allow_nan=False)
            temp.write("\n")
            temp.flush()
            os.fsync(temp.fileno())
        # Avoid attaching our manifest to a concurrently replaced derivative.
        if not is_our_output():
            raise SurgeryError("Derivative changed during export verification")
        # hardlink ensures no replacement even under a concurrent creation race
        os.link(staged_path, manifest)
        return report
    except Exception:
        # Best-effort cleanup only if still our published inode; never unlink a
        # replacement file observed during ordinary concurrent modifications.
        if is_our_output():
            output.unlink(missing_ok=True)
        raise
    finally:
        if staged_path is not None:
            staged_path.unlink(missing_ok=True)


def _sample_values(path: str | Path, name: str, size: int, limit: int) -> list:
    # Use bounded tensor_view, retaining Python integer precision.
    n = min(size, limit)
    if n == 0:
        return []
    view = modelio.tensor_view(path, name, offset=0, limit=n)
    return view["values"]


def compare_models(path_a: str | Path, path_b: str | Path, sample_limit: int = 256, max_numeric: int = 100) -> dict[str, Any]:
    """Structural diff plus bounded sampled numeric differences.

    'changed' means a metadata difference or sampled value change. Equal samples
    never prove full checkpoint equality. We explicitly label that limitation.
    """
    sample_limit = _integer(sample_limit, "sample_limit")
    max_numeric = _integer(max_numeric, "max_numeric")
    if not 1 <= sample_limit <= 1024 or not 0 <= max_numeric <= 500:
        raise SurgeryError("Comparison limits exceeded")
    a = modelio.inspect_model(path_a)
    b = modelio.inspect_model(path_b)
    am = {t["name"]: t for t in a["tensors"]}
    bm = {t["name"]: t for t in b["tensors"]}
    common = sorted(am.keys() & bm.keys())
    added = sorted(bm.keys() - am.keys())
    removed = sorted(am.keys() - bm.keys())
    changed: list[str] = []
    numeric: list[dict[str, Any]] = []
    warnings = ["Numeric comparisons sample only leading flattened values; equal samples do not prove full equality."]
    attempted = 0
    for name in common:
        x, y = am[name], bm[name]
        if x["shape"] != y["shape"] or x["dtype"] != y["dtype"]:
            changed.append(name)
            continue
        dequantized = (x.get("numeric_view") == "dequantized_sample" and y.get("numeric_view") == "dequantized_sample")
        if (attempted >= max_numeric or not x.get("readable") or not y.get("readable")
                or (not dequantized and (x["dtype"] not in _RAW_DTYPES or x["dtype"].startswith(("F8", "C"))))):
            continue
        if dequantized and "Quantized comparisons use approximate decoded values, not original unquantized weights or encoded bytes." not in warnings:
            warnings.append("Quantized comparisons use approximate decoded values, not original unquantized weights or encoded bytes.")
        attempted += 1
        try:
            vx = _sample_values(path_a, name, int(x["params"]), sample_limit)
            vy = _sample_values(path_b, name, int(y["params"]), sample_limit)
            pairs = [(i,j) for i,j in zip(vx,vy) if i is not None and j is not None]
            integer = x["dtype"].startswith(("I","U")) or x["dtype"] == "BOOL"
            difference = [abs(int(i)-int(j)) if integer else abs(float(i)-float(j)) for i,j in pairs]
            invalid = len(vx) - len(pairs)
            max_abs = max(difference,default=0)
            # Mean uses max-normalized sum to avoid overflows with finite F64.
            if not math.isfinite(max_abs):
                mean_abs = None
                max_abs = None
            else:
                mean_abs = (max_abs * (sum(d/max_abs for d in difference)/len(difference))) if max_abs and difference else 0.0
            if any(d != 0 for d in difference) or invalid:
                changed.append(name)
            numeric.append({"name": name, "shape": x["shape"], "dtype": x["dtype"],
                            "max_abs": max_abs, "mean_abs": mean_abs, "samples": len(vx),
                            "nonfinite_samples": invalid, "approximate": dequantized})
        except Exception as error:
            warnings.append(f"Skipped numeric diff of {name}: {error}")
    original_parameters = sum(t["params"] for t in am.values())
    parameters = sum(t["params"] for t in bm.values())
    return {"ok": True, "same_shapes": not added and not removed and all(am[n]["shape"] == bm[n]["shape"] for n in common),
            "common": common, "added": added, "removed": removed, "changed": changed,
            "original_parameters": original_parameters, "parameters": parameters,
            "parameter_delta": parameters - original_parameters, "numeric": numeric, "warnings": warnings,
            "validation": "sampled_comparison"}
