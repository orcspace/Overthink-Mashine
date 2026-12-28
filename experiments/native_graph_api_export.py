"""Exercise the actual local API for a single native decoder layer drop.

The derivative, registry and raw files stay in an explicitly selected directory
outside the repository. Output only aggregate provenance and checks.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import struct
import time
from fastapi.testclient import TestClient
from overthink.api import create_app

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        while chunk:=f.read(4*1024**2):h.update(chunk)
    return h.hexdigest()

def header(path):
    with path.open("rb") as f:
        length=struct.unpack("<Q",f.read(8))[0]
        if length>64*1024**2:raise ValueError("Header too large")
        h=json.loads(f.read(length))
    return 8+length,{k:v for k,v in h.items() if k!="__metadata__"}

def raw_equal(src,dst,source_name,target_name):
    ss,st=header(src); ds,dt=header(dst)
    a=st[source_name];b=dt[target_name]
    if any(a[k]!=b[k] for k in ("dtype","shape")):return False
    lo,hi=a["data_offsets"];lo2,hi2=b["data_offsets"]
    if hi-lo!=hi2-lo2:return False
    with src.open("rb") as f,dst.open("rb") as g:
        f.seek(ss+lo);g.seek(ds+lo2)
        remain=hi-lo
        while remain:
            n=min(remain,4*1024**2)
            if f.read(n)!=g.read(n):return False
            remain-=n
    return True

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True);p.add_argument("--registry",type=Path,required=True)
    p.add_argument("--report",type=Path,required=True);p.add_argument("--index",type=int,default=12)
    a=p.parse_args()
    repo=Path(__file__).resolve().parents[1]; registry=a.registry.resolve()
    if registry==repo or repo in registry.parents or registry.exists():
        raise ValueError("Choose a new registry outside the repository")
    weights=list(a.source.glob("*.safetensors"))
    if len(weights)!=1:raise ValueError("One local shard required by this experiment")
    source=weights[0]; cfg=a.source/"config.json"; cfg_before=digest(cfg); src_before=digest(source)
    start=time.perf_counter()
    with TestClient(create_app(registry),base_url="http://localhost") as client:
        r=client.post("/api/models/import",json={"path":str(a.source.resolve())});r.raise_for_status()
        base=r.json(); mid=base["id"]
        prefix=next(t["name"].split(".0.mlp.gate_proj.weight")[0] for t in base["tensors"] if t["name"].endswith(".layers.0.mlp.gate_proj.weight"))
        req={"operations":[{"op":"layer_drop","prefix":prefix,"index":a.index}]}
        r=client.post(f"/api/models/{mid}/plan",json=req);r.raise_for_status();plan=r.json()
        t=time.perf_counter()
        r=client.post(f"/api/models/{mid}/apply",json={**req,"name":"Graph layer drop probe"});r.raise_for_status();out=r.json()
        apply_seconds=time.perf_counter()-t
        did=out["id"]; dst=registry/"models"/did/"model.safetensors"
        hist=client.get(f"/api/models/{did}/history");hist.raise_for_status();h=hist.json()
        m=h["manifest"]; graph=m["graph_edits"][0]
        if graph!=plan["graph_edits"][0] or graph["final_count"]!=graph["original_count"]-1:
            raise RuntimeError("Plan and applied graph differ")
        origins=graph["final_to_original_layer"]
        source_meta={t["name"]:t for t in base["tensors"]}; dest_meta={t["name"]:t for t in out["tensors"]}
        all_src=set(source_meta); expect={}
        for name in all_src:
            if name.startswith(prefix+"."):
                index,suffix=name[len(prefix)+1:].split(".",1)
                old=int(index)
                if old in origins:expect[f"{prefix}.{origins.index(old)}.{suffix}"]=name
            else:expect[name]=name
        if set(dest_meta)!=set(expect):raise RuntimeError("Derivative tensor remap mismatch")
        for dest,src in expect.items():
            if any(dest_meta[dest][k]!=source_meta[src][k] for k in ("dtype","shape","params","nbytes")):
                raise RuntimeError("Remapped tensor metadata mismatch")
        # Every tensor, not sampled values: exact payload equality across all remaps.
        checked=0
        for dest,src in expect.items():
            if not raw_equal(source,dst,src,dest):raise RuntimeError("Derivative byte mismatch")
            checked+=1
        src_after=digest(source);cfg_after=digest(cfg)
        assert src_before==src_after==m["source_fingerprints"][0]["sha256"]
        assert cfg_before==cfg_after
        out_hash=digest(dst)
        assert out_hash==m["output_sha256"]
        canonical=hashlib.sha256(json.dumps(json.loads(cfg.read_text()),sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
        assert canonical==m["source_config_canonical_sha256"]
        params_removed=sum(t["params"] for n,t in source_meta.items() if n.startswith(f"{prefix}.{a.index}."))
        assert base["parameters"]-out["parameters"]==params_removed
        assert len(h["history"])==2 and h["history"][1]["id"]==mid
        assert not (dst.parent/"config.json").exists()
        report={"source":"Qwen/Qwen3.5-0.8B official local checkpoint",
            "operation":"layer_drop","removed_original_index":a.index,"source_count":graph["original_count"],"final_count":graph["final_count"],
            "removed_layer_type":graph["original_layer_types"][a.index],"final_layer_types":graph["final_layer_types"],
            "final_to_original_layer":origins,"proposed_config_patch":graph["proposed_config_patch"],
            "source_parameters":base["parameters"],"derivative_parameters":out["parameters"],"removed_parameters":params_removed,
            "source_tensors":len(source_meta),"derivative_tensors":len(dest_meta),"all_remapped_tensor_payloads_exact":checked==len(dest_meta),
            "verified_tensor_count":checked,"source_unchanged":True,"source_weight_sha256":src_after,
            "source_config_sha256":cfg_after,"derivative_sha256":out_hash,"history_chain_length":len(h["history"]),
            "config_is_proposal_only":True,"runtime_validation":"not_run","parity_with_original":"not_expected",
            "apply_seconds":apply_seconds,"total_seconds":time.perf_counter()-start}
        a.report.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        print(json.dumps(report,indent=2),flush=True)
        # Internal handoff only, no persisted public local paths or identity.
        print("INTERNAL",mid,did,str(dst),flush=True)
if __name__=="__main__":main()
