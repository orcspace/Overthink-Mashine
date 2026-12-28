"""Export only a proven redundant serialized native Qwen3 tied lm_head.

This is not generic tensor deletion or an architecture rewrite. It requires a
single regular Safetensors model, config model_type=qwen3 and tie_word_embeddings
literally true, matching embedding/output dtype/shape and full SHA-256. A new
standalone local directory retains config/tokenizer and every other tensor byte
exactly. Streams data directly into one staged output file (no second payload
spool), verifies every retained tensor and source identity before publication.
Native load/logit parity is separate. No network or source overwrite.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from overthink import modelio
from overthink.path_policy import portable_component

EMBED='model.embed_tokens.weight';ALIAS='lm_head.weight';MANIFEST='overthink_tied_alias_manifest.json'
WEIGHTS='model.safetensors'; META=('config.json','generation_config.json','tokenizer.json','tokenizer_config.json','vocab.json','merges.txt','special_tokens_map.json','chat_template.jinja')
CHUNK=1024*1024


def sha_file(path):
    h=hashlib.sha256()
    with path.open('rb') as handle:
        while block:=handle.read(CHUNK):h.update(block)
    return h.hexdigest()


def identity(path):
    s=path.stat();return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)


def region_hash(handle,offset,length,target=None):
    handle.seek(offset);remaining=length;h=hashlib.sha256()
    while remaining:
        block=handle.read(min(CHUNK,remaining))
        if not block:raise ValueError('Source tensor truncated while streaming')
        remaining-=len(block);h.update(block)
        if target is not None:target.write(block)
    return h.hexdigest()


def export_tied_alias(source,destination,expected_source_sha=None):
    source=Path(source).resolve(strict=True); raw_dest=Path(destination)
    if not source.is_dir() or not raw_dest.parent.is_dir() or not portable_component(raw_dest.name):raise ValueError('Require source directory and portable new destination directory')
    dest=raw_dest.parent.resolve(strict=True)/raw_dest.name
    if dest.exists() or dest.is_symlink() or source==dest or source in dest.parents:raise ValueError('Destination must be new and outside source directory')
    weight=source/WEIGHTS
    if not weight.is_file() or weight.is_symlink() or (source/'model.safetensors.index.json').exists():raise ValueError('Only one unsharded regular model.safetensors supported')
    cfg_path=source/'config.json'
    if not cfg_path.is_file() or cfg_path.is_symlink():raise ValueError('Regular Qwen3 config required')
    files=[weight]+[source/name for name in META if (source/name).exists() or (source/name).is_symlink()]
    if any(not path.is_file() or path.is_symlink() for path in files):raise ValueError('Symlink/nonregular source artifact refused')
    before={p:identity(p) for p in files}
    info=modelio.inspect_model(source); cfg=info['config']
    if info['format']!='safetensors' or info['files']!=[str(weight)] or cfg.get('model_type')!='qwen3' or cfg.get('tie_word_embeddings') is not True:
        raise ValueError('Native Qwen3 configuration must explicitly declare tied word embeddings')
    tensors={r['name']:r for r in info['tensors']}
    if set((EMBED,ALIAS))-set(tensors):raise ValueError('Both stored embedding and lm_head required')
    a,b=tensors[EMBED],tensors[ALIAS]
    if any(a[k]!=b[k] for k in ('dtype','shape','nbytes')):raise ValueError('Tied alias dtype/shape/byte count mismatch')
    if len(a['shape'])!=2 or a['shape']!=[cfg.get('vocab_size'),cfg.get('hidden_size')]:raise ValueError('Embedding shape conflicts with Qwen3 config')
    source_sha=sha_file(weight)
    if expected_source_sha is not None and source_sha!=expected_source_sha:raise ValueError('Pinned source SHA mismatch')
    with weight.open('rb') as handle:
        ah=region_hash(handle,a['data_offset'],a['nbytes']);bh=region_hash(handle,b['data_offset'],b['nbytes'])
    if ah!=bh:raise ValueError('Full embedding/lm_head payload SHA differs; cannot remove alias')
    retained=[x for x in info['tensors'] if x['name']!=ALIAS]
    kept_bytes=sum(x['nbytes'] for x in retained)
    if shutil.disk_usage(dest.parent).free<kept_bytes+sum(p.stat().st_size for p in files if p!=weight)+16*1024**2:
        raise ValueError('Insufficient free disk for one staged derivative')
    # Construct one exact contiguous header from inspected records. Metadata
    # remains same strings; no custom tensor codec or architecture assumptions.
    header={};offset=0
    if info.get('metadata'):header['__metadata__']=dict(info['metadata'])
    for r in sorted(retained,key=lambda x:(x['data_offset'],x['nbytes'])):
        header[r['name']]={'dtype':r['dtype'],'shape':r['shape'],'data_offsets':[offset,offset+r['nbytes']]};offset+=r['nbytes']
    encoded=json.dumps(header,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode();encoded+=b' '*(-len(encoded)%8)
    if len(encoded)>modelio.MAX_HEADER:raise ValueError('Output header exceeds cap')
    stage=Path(tempfile.mkdtemp(dir=dest.parent,prefix='.qwen3-alias-stage-'))
    links=[];created_dest=False
    try:
        copied_hashes={}
        with weight.open('rb') as src,(stage/WEIGHTS).open('xb') as out:
            out.write(struct.pack('<Q',len(encoded)));out.write(encoded)
            for name in header:
                if name=='__metadata__':continue
                r=tensors[name];copied_hashes[name]=region_hash(src,r['data_offset'],r['nbytes'],out)
            out.flush();os.fsync(out.fileno())
        metadata_fingerprints={}
        for path in files:
            if path==weight:continue
            target=stage/path.name;shutil.copyfile(path,target)
            original_sha=sha_file(path)
            if sha_file(target)!=original_sha:raise ValueError('Source metadata copy verification failed')
            metadata_fingerprints[path.name]={'bytes':path.stat().st_size,'sha256':original_sha}
        out_info=modelio.inspect_model(stage)
        out_tensors={r['name']:r for r in out_info['tensors']}
        if set(out_tensors)!=set(copied_hashes) or set(out_tensors)!=set(tensors)-{ALIAS}:
            raise ValueError('Unexpected tensor set after alias-only export')
        with (stage/WEIGHTS).open('rb') as handle,weight.open('rb') as original:
            for name,new in out_tensors.items():
                old=tensors[name]
                if any(new[k]!=old[k] for k in ('dtype','shape','nbytes')):raise ValueError('Retained tensor metadata changed')
                h=region_hash(handle,new['data_offset'],new['nbytes'])
                source_h=region_hash(original,old['data_offset'],old['nbytes'])
                if h!=copied_hashes[name] or h!=source_h:raise ValueError('Retained tensor bytes changed')
        if any(identity(p)!=before[p] for p in files) or sha_file(weight)!=source_sha:
            raise ValueError('Source changed during export; staged derivative discarded')
        report={'scope':'Qwen3 tied alias serialization dedup only, native reload/parity separate',
                'source_weight_sha256':source_sha,'source_tensors':len(tensors),'source_stored_elements':info['parameters'],
                'removed_tensor':ALIAS,'removed_elements':b['params'],'removed_bytes':b['nbytes'],'retained_embedding':EMBED,
                'source_embedding_sha256':ah,'redundant_alias_sha256':bh,'config_tie_word_embeddings':True,
                'derivative_tensors':len(out_tensors),'derivative_stored_elements':out_info['parameters'],
                'derivative_weight_bytes':(stage/WEIGHTS).stat().st_size,'derivative_weight_sha256':sha_file(stage/WEIGHTS),
                'retained_tensors_verified_byte_exact':len(copied_hashes),'metadata_artifacts_byte_exact':metadata_fingerprints,
                'source_unchanged':True,'native_runtime_validation':'not_run','no_weights_published':True}
        (stage/MANIFEST).write_text(json.dumps(report,indent=2)+'\n')
        # Exclusive directory creation followed by hardlinks from the verified
        # stage: no rename-over-existing-empty-dir race on POSIX. Manifest is
        # published last; no source overwrite. If any link fails, remove only
        # links we created, not unrelated files from another writer.
        dest.mkdir();created_dest=True
        for path in sorted(stage.iterdir(),key=lambda p:(p.name==MANIFEST,p.name)):
            target=dest/path.name;os.link(path,target);links.append((target,identity(target)))
        if {p.name for p in dest.iterdir()}!={p.name for p in stage.iterdir()}:raise ValueError('Concurrent unexpected destination contents')
        return report
    except Exception:
        if created_dest:
            for path,s in reversed(links):
                try:
                    if identity(path)==s:path.unlink()
                except FileNotFoundError:pass
            try:dest.rmdir()
            except OSError:pass
        raise
    finally:shutil.rmtree(stage,ignore_errors=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--destination',type=Path,required=True)
    p.add_argument('--expected-source-sha',required=True);p.add_argument('--report',type=Path,required=True)
    args=p.parse_args()
    if args.report.exists():raise FileExistsError('Refusing report overwrite')
    r=export_tied_alias(args.source,args.destination,args.expected_source_sha)
    args.report.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2),flush=True)

if __name__=='__main__':main()
