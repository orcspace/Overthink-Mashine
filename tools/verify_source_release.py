"""Local pre-publication source checks. Never uploads or starts CI.

Scans only the current committed Git tree, not the user's filesystem. Detects
common secret patterns and weight/audio artifacts; a pass is not a security
certification or a substitute for review of an intended public audience.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import PurePosixPath

FORBIDDEN_SUFFIXES={".safetensors",".gguf",".bin",".pt",".pth",".ckpt",".onnx",".npz",
                    ".npy",".pkl",".pickle",".zip",".pem",".key",".p12",".pfx",".wav",
                    ".flac",".mp3",".ogg",".m4a",".log"}
FORBIDDEN_DIRS={".overthink","models","checkpoints","exports","weights","hf_cache",
                "node_modules",".venv","venv","__pycache__",".cache"}
SECRET_PATTERNS=(
    re.compile(rb"ghp_[A-Za-z0-9]{30,}"),
    re.compile(rb"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(rb"hf_[A-Za-z0-9]{30,}"),
    re.compile(rb"sk-[A-Za-z0-9]{30,}"),
    re.compile(rb"BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY"),
)


def git(*args):
    return subprocess.check_output(["git",*args])


def verify():
    entries=git("ls-tree","-r","-z","HEAD").decode("utf-8").split("\0")
    found=[]
    count=0; total=0
    for line in entries:
        if not line:continue
        metadata, filename=line.split("\t",1)
        mode,kind,sha=metadata.split()
        path=PurePosixPath(filename)
        count+=1
        if kind!="blob" or mode not in ("100644","100755"):
            found.append({"file":filename,"reason":"unexpected object/nonregular mode"})
            continue
        if path.suffix.lower() in FORBIDDEN_SUFFIXES or any(part in FORBIDDEN_DIRS for part in path.parts[:-1]) or (path.name.startswith(".env") and path.name!=".env.example"):
            found.append({"file":filename,"reason":"blocked artifact filename"})
        raw=git("cat-file","blob",sha);total+=len(raw)
        if b"\0" in raw:
            found.append({"file":filename,"reason":"binary blob; manual review required"})
        if filename!="frontend/package-lock.json" and any(p.search(raw) for p in SECRET_PATTERNS):
            found.append({"file":filename,"reason":"credential-like token; manual review required"})
        if filename.startswith(("docs/","benchmarks/","experiments/")) and b"/workspace/scratch/" in raw:
            found.append({"file":filename,"reason":"internal absolute path"})
    return {"commit":git("rev-parse","HEAD").decode().strip(),"tracked_files":count,"tracked_blob_bytes":total,
            "issues":found,"passed":not found,
            "scope":"Committed tree only; common token/artifact checks, not comprehensive disclosure assurance."}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.parse_args()
    result=verify()
    print(json.dumps(result,indent=2))
    return 0 if result["passed"] else 1


if __name__=="__main__":raise SystemExit(main())
