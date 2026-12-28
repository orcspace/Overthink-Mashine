"""Agent-friendly CLI, direct local model operations and loopback HTTP serve."""
from __future__ import annotations
import argparse
import ipaddress
import json
from pathlib import Path
import sys
from . import modelio, surgery, runtime

def _clean(value):
    import numpy as np
    if isinstance(value,np.ndarray): return _clean(value.tolist())
    if isinstance(value,np.generic): return _clean(value.item())
    if isinstance(value,float) and not np.isfinite(value): return None
    if isinstance(value,Path): return str(value)
    if isinstance(value,dict): return {str(k):_clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)): return [_clean(v) for v in value]
    return value

def _print(value):
    print(json.dumps(_clean(value),ensure_ascii=False,indent=2,allow_nan=False))

def _ops(value:str):
    p=Path(value)
    if not value.lstrip().startswith("[") and p.is_file():
        value=p.read_text(encoding="utf-8")
    operations=json.loads(value)
    if not isinstance(operations,list) or not operations or not all(isinstance(o,dict) for o in operations):
        raise ValueError("Operations must be a nonempty JSON list of objects")
    return operations

def parser():
    p=argparse.ArgumentParser(prog="overthink",description="Local model engineering workbench")
    sub=p.add_subparsers(dest="command",required=True)
    q=sub.add_parser("inspect",help="Inspect local model and tensors")
    q.add_argument("path",type=Path)
    q=sub.add_parser("tensor",help="Read bounded flattened tensor values and statistics")
    q.add_argument("path",type=Path); q.add_argument("name")
    q.add_argument("--offset",type=int,default=0); q.add_argument("--limit",type=int,default=256)
    q=sub.add_parser("plan",help="Dry-run surgery; no weights changed")
    q.add_argument("path",type=Path); q.add_argument("operations",help="JSON array or file")
    q=sub.add_parser("apply",help="Apply explicitly supplied operations to a NEW output")
    q.add_argument("path",type=Path); q.add_argument("operations"); q.add_argument("output",type=Path)
    q=sub.add_parser("compare",help="Compare checkpoint metadata and sampled weights")
    q.add_argument("baseline",type=Path); q.add_argument("modified",type=Path)
    q=sub.add_parser("hf-import",help="Import a pinned HF revision (cache only unless --download)")
    q.add_argument("repo_id"); q.add_argument("revision"); q.add_argument("destination",type=Path)
    q.add_argument("--download",action="store_true")
    q=sub.add_parser("runtime",help="Actually load a supported native model and inspect runtime")
    q.add_argument("path",type=Path); q.add_argument("--device",default="cpu"); q.add_argument("--dtype",default="float32")
    q=sub.add_parser("validate",help="Compare native runtime prefill and cached-decode logits")
    q.add_argument("baseline",type=Path); q.add_argument("modified",type=Path)
    q.add_argument("--device",default="cpu"); q.add_argument("--dtype",default="float32")
    q.add_argument("--token-ids",help="JSON array of numeric token-id sequences")
    q.add_argument("--grouped-moe",action="store_true",help="Candidate is grouped-surgery safetensors and sidecar manifest")
    q=sub.add_parser("serve",help="Serve API and frontend on a loopback interface")
    q.add_argument("--host",default="127.0.0.1"); q.add_argument("--port",default=8765,type=int)
    q.add_argument("--data-dir",type=Path)
    return p

def main(argv=None):
    args=parser().parse_args(argv)
    try:
        if args.command=="inspect":
            _print(modelio.inspect_model(args.path))
        elif args.command=="tensor":
            if not 0<=args.offset or not 1<=args.limit<=8192:
                raise ValueError("Offset must be nonnegative; limit must be 1–8192")
            _print(modelio.tensor_view(args.path,args.name,args.offset,args.limit))
        elif args.command=="plan":
            _print(surgery.dry_run(args.path,_ops(args.operations)))
        elif args.command=="apply":
            _print(surgery.apply_operations(args.path,_ops(args.operations),args.output))
        elif args.command=="compare":
            _print(surgery.compare_models(args.baseline,args.modified))
        elif args.command=="hf-import":
            _print(runtime.download_hf(args.repo_id,args.revision,args.destination,local_files_only=not args.download))
        elif args.command=="runtime":
            _print(runtime.inspect_runtime(args.path,device=args.device,dtype=args.dtype))
        elif args.command=="validate":
            opts={"base_model_dir":args.baseline} if args.grouped_moe else {}
            _print(runtime.validate_runtime(args.baseline,args.modified,
                                             token_ids=json.loads(args.token_ids) if args.token_ids else None,
                                             device=args.device,dtype=args.dtype,**opts))
        elif args.command=="serve":
            import uvicorn
            from .api import create_app
            if args.host!="localhost" and not ipaddress.ip_address(args.host).is_loopback:
                raise ValueError("Only loopback binding is supported by default; remote authentication is not implemented")
            if not 1<=args.port<=65535:
                raise ValueError("Invalid port")
            uvicorn.run(create_app(args.data_dir),host=args.host,port=args.port)
        return 0
    except (ValueError, OSError, KeyError, TypeError, NotImplementedError, RuntimeError, MemoryError) as exc:
        print(json.dumps({"error":str(exc)},ensure_ascii=False),file=sys.stderr)
        return 1

if __name__=="__main__":
    raise SystemExit(main())
