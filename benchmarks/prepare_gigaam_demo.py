"""Opt-in pinned GigaAM-v4 RNN-T asset staging; no model execution.

Official MIT HF revision, safetensors weights only. Model code is downloaded as
plain text for static review; never execute or auto-import it here. ~492MB.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request

REPO='ai-sage/GigaAM-v4';REV='9fe3ebf50c9e0cce5eed60d546938632238b6a96'
FILES={
    'LICENSE':(1061,'d02ed0afc408cb4ed5eb34b233096ad8c3db8b6751cd9385276a6725dbf92925'),
    'README.md':(4912,None),
    'config.json':(2826,'05bc09964ee47e29c1e926ef01d70978e3d686d102f1ca0324067bead88682ca'),
    'modeling_gigaam.py':(177771,'dc0b2b56e98c55dddcce2ec6400ea8df3958883a700c153a869577bcf4f52db8'),
    'e2e_tokenizer.model':(14686,'f547bcb38e071694ef1ddb25d9d40c86b4ab88cd0b16ab9fd52f27dd52c48e39'),
    'raw_tokenizer.model':(15374,'dcbe2598d1b374065091832970593a06065d498a43fbb1787de73e180d0556bc'),
    'vad_config.json':(767,None),
    'vad.safetensors':(5378188,'fd8dfeba717992416d7f76689977c4ae9e9cc99737c1853ed625355b9f2bf692'),
    'model.safetensors':(486276070,'2c38690c38edbd9dfc2190f1a2dacdcfbea2a692078457fc145a6034c031840a'),
}


def hash_file(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        while b:=f.read(1024**2):h.update(b)
    return h.hexdigest()


def stage(out,reviewed=None):
    out.mkdir(parents=False,exist_ok=False);manifest={}
    for name,(size,expected) in FILES.items():
        path=out/name
        # Reuse reviewed local source/docs rather than fetch same bytes twice.
        if reviewed and (reviewed/name).is_file() and name in ('LICENSE','README.md','config.json','modeling_gigaam.py'):
            shutil.copyfile(reviewed/name,path)
        else:
            url=f'https://huggingface.co/{REPO}/resolve/{REV}/{name}'
            n=0
            with urllib.request.urlopen(url,timeout=180) as r,path.open('xb') as f:
                while b:=r.read(min(1024**2,size+1-n)):
                    n+=len(b)
                    if n>size:raise ValueError('Pinned file larger than expected')
                    f.write(b)
        digest=hash_file(path)
        if path.stat().st_size!=size or expected is not None and digest!=expected:raise ValueError('Pinned asset size/hash mismatch: '+name)
        manifest[name]={'bytes':size,'sha256':digest,'official_expected_sha256':expected}
        print('STAGED',name,size,flush=True)
    report={'repo':REPO,'revision':REV,'license':'MIT','files':manifest,'total_bytes':sum(x['bytes'] for x in manifest.values()),
            'note':'No model execution; source code separately reviewed before explicitly importing a pinned local class.'}
    (out/'asset_manifest.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--reviewed-source-dir',type=Path);a=p.parse_args();stage(a.output_dir,a.reviewed_source_dir)
