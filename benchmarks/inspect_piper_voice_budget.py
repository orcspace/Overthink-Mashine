"""Bounded optional Piper voice inventory, not synthesis or model execution.

Fetches two explicitly pinned current medium voices with CC0 training chain,
verifies source cards, counts serialized ONNX tensors (including constants).
Writes weights/cards only to an explicitly new scratch directory.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import urllib.request

REPO='rhasspy/piper-voices';REV='b35e8d70c72a6e090b48d2886a80bce91d8a9593'
VOICES=[('ru','ru/ru_RU/denis/medium','ru_RU-denis-medium',418,6196),('en','en/en_US/joe/medium','en_US-joe-medium',423,6284)]
MODEL_BYTES=63_221_984


def fetch(url,path,size):
    h=hashlib.sha256();count=0
    with urllib.request.urlopen(url,timeout=90) as r,path.open('xb') as f:
        while chunk:=r.read(min(1024**2,size+1-count)):
            count+=len(chunk)
            if count>size:raise RuntimeError('Pinned file too large')
            h.update(chunk);f.write(chunk)
    if count!=size:raise RuntimeError('Pinned file length mismatch')
    return {'bytes':count,'sha256':h.hexdigest()}


def inventory(path):
    import onnx
    # Exactly this bounded, known local file; external data deliberately disabled.
    if path.stat().st_size!=MODEL_BYTES:raise ValueError('Unexpected model size')
    model=onnx.load_model(str(path),load_external_data=False)
    totals={'dense_initializers':0,'dense_initializer_elements':0,'attribute_tensors':0,'attribute_tensor_elements':0,
            'sparse_tensors':0,'sparse_storage_elements':0,'dtype_elements':{},'external_tensor_count':0,'graph_count':0}
    def tensor(t,category):
        n=math.prod(t.dims)
        if n<0:raise RuntimeError('Negative tensor dimensions')
        if t.external_data or t.data_location==onnx.TensorProto.EXTERNAL:totals['external_tensor_count']+=1
        totals[category]+=1
        if category=='dense_initializers':totals['dense_initializer_elements']+=n
        elif category=='attribute_tensors':totals['attribute_tensor_elements']+=n
        elif category=='sparse_tensors':totals['sparse_storage_elements']+=n
        key=onnx.TensorProto.DataType.Name(t.data_type);totals['dtype_elements'][key]=totals['dtype_elements'].get(key,0)+n
    def sparse(s):
        tensor(s.values,'sparse_tensors');tensor(s.indices,'sparse_tensors')
    def attribute(a):
        if a.HasField('t'):tensor(a.t,'attribute_tensors')
        for t in a.tensors:tensor(t,'attribute_tensors')
        if a.HasField('sparse_tensor'):sparse(a.sparse_tensor)
        for s in a.sparse_tensors:sparse(s)
        if a.HasField('g'):graph(a.g)
        for g in a.graphs:graph(g)
    def nodes(ns):
        for n in ns:
            for a in n.attribute:attribute(a)
    def graph(g):
        totals['graph_count']+=1
        for t in g.initializer:tensor(t,'dense_initializers')
        for s in g.sparse_initializer:sparse(s)
        nodes(g.node)
    graph(model.graph)
    for f in model.functions:
        nodes(f.node)
        for a in f.attribute_proto:attribute(a)
    if totals['external_tensor_count']:raise RuntimeError('External tensors unexpected for pinned Piper voices')
    totals['all_serialized_tensor_elements']=totals['dense_initializer_elements']+totals['attribute_tensor_elements']+totals['sparse_storage_elements']
    totals['onnx_ir_version']=model.ir_version;totals['top_level_nodes']=len(model.graph.node)
    return totals


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--scratch',required=True,type=Path);p.add_argument('--report',required=True,type=Path);a=p.parse_args()
    if a.report.exists():raise FileExistsError('Require new report')
    a.scratch.mkdir(parents=False,exist_ok=False);voices=[]
    base_url=f'https://huggingface.co/{REPO}/resolve/{REV}/nl/nl_BE/rdh/medium/MODEL_CARD'
    with urllib.request.urlopen(base_url,timeout=90) as response:base_card=response.read(4097)
    if len(base_card)>4096 or b'CC0 1.0 Universal' not in base_card or b'Trained from scratch' not in base_card:raise RuntimeError('Base voice card does not match expected CC0 training')
    (a.scratch/'rdh-MODEL_CARD').write_bytes(base_card)
    base_provenance={'url':base_url,'bytes':len(base_card),'sha256':hashlib.sha256(base_card).hexdigest(),'dataset_license':'CC0 1.0 Universal','training':'from scratch'}
    for lang,prefix,name,cardbytes,configbytes in VOICES:
        base=f'https://huggingface.co/{REPO}/resolve/{REV}/{prefix}'
        root=a.scratch/lang;root.mkdir();files={}
        for filename,size in [('MODEL_CARD',cardbytes),(name+'.onnx.json',configbytes),(name+'.onnx',MODEL_BYTES)]:
            files[filename]=fetch(base+'/'+filename,root/filename,size)
        card=(root/'MODEL_CARD').read_text(encoding='utf-8')
        if 'License: CC0' not in card or 'rdh base model' not in card or 'lessac' in card.casefold():raise RuntimeError('Voice card does not match expected CC0 training chain')
        counts=inventory(root/(name+'.onnx'))
        row={'language':lang,'voice':name,'card':f'https://huggingface.co/{REPO}/blob/{REV}/{prefix}/MODEL_CARD','files':files,
             'training_dataset_license':'CC0','base':'rdh medium (CC0)','inventory':counts}
        voices.append(row);print(lang,counts,flush=True)
    report={'model_repo':REPO,'revision':REV,'repo_license_label':'MIT (voice-specific dataset/training chain separately verified)',
            'runtime_code_license':'GPL-3.0 (OHF-Voice/piper1-gpl; separate compliance obligations)',
            'voices':voices,'base_voice_provenance':base_provenance,'both_serialized_tensor_elements':sum(v['inventory']['all_serialized_tensor_elements'] for v in voices),
            'downloaded_bytes':len(base_card)+sum(f['bytes'] for v in voices for f in v['files'].values()),
            'limits':['All serialized ONNX tensor elements including constants, not an audited training parameter count; conservative deployment tensor budget, no inference run.',
                      'Two voice weights counted even if one resident at a time; external data forbidden. Runtime code license separate from voice training data licenses.',
                      'No TTS quality, timing, streaming, code-switching or commercial legal guarantee from inventory.']}
    a.report.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main()
