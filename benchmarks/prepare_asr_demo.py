"""Fetch a bounded public CC-BY-4.0 FLEURS demo and pinned MIT Whisper tiny CT2.

Network opt-in script, no arbitrary URL parameters, no full archive download.
Writes public sample WAVs and model assets only to an explicitly chosen local
scratch directory; never extract tar paths or commit the assets.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import tarfile
import urllib.request

DATASET='google/fleurs'
DATASET_REV='70bb2e84b976b7e960aa89f1c648e09c59f894dd'
MODEL='Systran/faster-whisper-tiny'
MODEL_REV='d90ca5fe260221311c53c58e660288d3deb8d356'
MODEL_FILES={'config.json':2249,'model.bin':75538270,'tokenizer.json':2203239,'vocabulary.txt':459861,'README.md':1991}
TAR_CAP=20*1024**2
TSV_CAP=2*1024**2
WAV_CAP=2*1024**2

class LimitedReader:
    def __init__(self,raw,limit):self.raw=raw;self.remaining=limit;self.read_bytes=0
    def read(self,n=-1):
        n=self.remaining if n<0 else min(n,self.remaining)
        if n<=0:return b''
        x=self.raw.read(n);self.remaining-=len(x);self.read_bytes+=len(x);return x


def open_url(url,range_cap=None):
    headers={'User-Agent':'Overthink-public-ASR-demo/1.0'}
    if range_cap:headers['Range']=f'bytes=0-{range_cap-1}'
    return urllib.request.urlopen(urllib.request.Request(url,headers=headers),timeout=90)


def download_model(root):
    out=root/'model';out.mkdir()
    result={}
    for name,size in MODEL_FILES.items():
        url=f'https://huggingface.co/{MODEL}/resolve/{MODEL_REV}/{name}'
        path=out/name;digest=hashlib.sha256();total=0
        with open_url(url) as raw,path.open('xb') as f:
            while chunk:=raw.read(min(1024**2,size+1-total)):
                total+=len(chunk)
                if total>size:raise RuntimeError('Model file exceeds pinned byte count')
                digest.update(chunk);f.write(chunk)
        if total!=size:raise RuntimeError('Model download truncated')
        result[name]={'bytes':total,'sha256':digest.hexdigest()}
        print('MODEL',name,total,flush=True)
    return result


def sample_language(root,config,language,count):
    base=f'https://huggingface.co/datasets/{DATASET}/resolve/{DATASET_REV}/data/{config}'
    with open_url(base+'/dev.tsv') as raw:
        data=raw.read(TSV_CAP+1)
    if len(data)>TSV_CAP:raise RuntimeError('TSV metadata exceeds cap')
    refs={}
    for row in csv.reader(io.StringIO(data.decode('utf-8')),delimiter='\t',quoting=csv.QUOTE_NONE):
        if len(row)!=7:continue
        ident,filename,raw_text,transcription,chars,samples,gender=row
        try:duration=int(samples)/16000
        except ValueError:continue
        if 2<=duration<=15 and transcription.strip():refs[filename]=(ident,transcription,duration)
    out=root/'audio';out.mkdir(exist_ok=True);chosen=[];seen=set()
    with open_url(base+'/audio/dev.tar.gz',range_cap=TAR_CAP) as raw:
        limited=LimitedReader(raw,TAR_CAP)
        with tarfile.open(fileobj=limited,mode='r|gz') as archive:
            for member in archive:
                basename=Path(member.name).name
                if not member.isfile() or basename not in refs or not 0<member.size<=WAV_CAP:continue
                ident,reference,duration=refs[basename]
                if ident in seen:continue
                wav=archive.extractfile(member).read(WAV_CAP+1)
                if len(wav)!=member.size:raise RuntimeError('Invalid tar member payload')
                # Names are generated locally, not archive member paths.
                path=out/f'{language}-{len(chosen)+1}.wav';path.write_bytes(wav)
                chosen.append({'language':language,'path':str(path.relative_to(root)),'dataset_config':config,'split':'dev','id':ident,
                               'source_filename':basename,'reference':reference,'metadata_duration_seconds':duration,
                               'audio_sha256':hashlib.sha256(wav).hexdigest(),'audio_bytes':len(wav)})
                seen.add(ident);print('AUDIO',language,basename,len(wav),flush=True)
                if len(chosen)>=count:break
        compressed=limited.read_bytes
    if len(chosen)<count:raise RuntimeError('Could not collect requested distinct bounded demo samples')
    return chosen,{'tsv_bytes':len(data),'tar_compressed_bytes_read':compressed,'tar_cap':TAR_CAP,'tsv_sha256':hashlib.sha256(data).hexdigest()}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',required=True,type=Path);p.add_argument('--samples-per-language',type=int,default=3);p.add_argument('--skip-model',action='store_true');a=p.parse_args()
    if not 1<=a.samples_per_language<=5:raise ValueError('Select 1..5 samples per language')
    a.output_dir.mkdir(parents=False,exist_ok=False)
    samples=[];counts={}
    for config,language in [('en_us','en'),('ru_ru','ru')]:
        rows,budget=sample_language(a.output_dir,config,language,a.samples_per_language);samples.extend(rows);counts[language]=budget
    model=download_model(a.output_dir) if not a.skip_model else None
    manifest={'dataset':DATASET,'dataset_revision':DATASET_REV,'dataset_license':'CC-BY-4.0','dataset_card':f'https://huggingface.co/datasets/{DATASET}/blob/{DATASET_REV}/README.md',
              'model':MODEL,'model_revision':MODEL_REV,'model_license':'MIT','model_card':f'https://huggingface.co/{MODEL}/blob/{MODEL_REV}/README.md',
              'samples':samples,'network_payload_read_by_language':counts,'model_files':model,
              'sampling_rule':'First distinct sentence IDs in archive order, dev only, metadata duration 2–15 seconds; no model-based selection.'}
    (a.output_dir/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')

if __name__=='__main__':main()
