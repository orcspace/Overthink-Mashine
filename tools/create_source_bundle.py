"""Create a source + optional prebuilt UI ZIP from the verified committed tree.

The bundle contains no model weights, node_modules, virtual environment,
downloaded samples, registry or secret files. It is NOT an installer binary.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import zipfile

from verify_source_release import verify


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output",type=Path)
    ap.add_argument("--remote-commit",help="Verified public GitHub commit SHA")
    ap.add_argument("--built-ui",action="store_true",help="Include current frontend/dist; rebuild before bundling")
    args=ap.parse_args()
    audit=verify()
    if not audit["passed"]:
        raise SystemExit("Source audit failed; refusing to bundle")
    if args.output.exists():raise FileExistsError(args.output)
    assets={}
    if args.built_ui:
        # Verify tracked frontend source/config is clean relative to HEAD.
        status=subprocess.check_output(["git","status","--porcelain","--untracked-files=no","--","frontend"]).decode()
        if status.strip():raise SystemExit("Commit frontend source before bundling a build")
        root=Path("frontend/dist")
        if not (root/"index.html").is_file():raise SystemExit("Run npm run build first")
        for p in sorted(root.rglob("*")):
            if p.is_symlink():raise SystemExit("Unexpected symlink in dist")
            if p.is_file():
                if p.suffix.lower() not in {".html",".js",".css",".svg",".png",".webp",".woff",".woff2",".ico"}:
                    raise SystemExit("Unexpected built asset: "+p.name)
                raw=p.read_bytes()
                if len(raw)>8*1024**2:raise SystemExit("Unexpected large frontend asset")
                assets[p.as_posix()]=raw
    src=subprocess.check_output(["git","archive","--format=zip","HEAD"])
    prefix="Overthink-Mashine/"
    with zipfile.ZipFile(io.BytesIO(src)) as original, zipfile.ZipFile(args.output,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=9) as dest:
        for name in original.namelist():
            if name.endswith("/"):continue
            dest.writestr(prefix+name,original.read(name))
        for name,raw in assets.items():dest.writestr(prefix+name,raw)
        info={"scope":"Committed source and optional prebuilt UI; model weights and dependencies are absent.",
              "local_tree_commit":audit["commit"],"remote_commit":args.remote_commit,
              "source_files":audit["tracked_files"],
              "frontend_asset_sha256":{name:hashlib.sha256(raw).hexdigest() for name,raw in assets.items()}}
        dest.writestr(prefix+"BUNDLE_INFO.json",json.dumps(info,indent=2)+"\n")
    with zipfile.ZipFile(args.output) as z:
        if z.testzip() is not None:raise RuntimeError("Bundle CRC verification failed")
        names=z.namelist()
        if len(set(names))!=len(names):raise RuntimeError("Duplicate archive paths")
    print(json.dumps({"file":args.output.name,"bytes":args.output.stat().st_size,"files":len(names),
                      "sha256":hashlib.sha256(args.output.read_bytes()).hexdigest(),"verified":True},indent=2))


if __name__=="__main__":main()
