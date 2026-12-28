"""Pinned reviewed local GigaAM-v4 RNN-T CPU native stateful ASR probe.

Uses the six already prepared CC-BY FLEURS clips; no model download or remote
code dispatch in inference. Paces stored audio packets to emulate arrival for
stateful native 160/640 ms future-context streaming; not live microphone audio.
Run only in explicitly allocated memory slot (~3 GiB monitored default).
"""
from __future__ import annotations
import argparse
import ast
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import resource
import socket
import subprocess
import sys
import time

from benchmarks.prepare_gigaam_demo import REPO,REV,FILES,hash_file
from benchmarks.voice_asr_probe import verified_demo
from benchmarks.voice_latency import word_errors,percentile

EXPECTED_TARGETS={'gigaam.decoding.RNNTGreedyDecoding','gigaam.encoder.ZapformerEncoder','gigaam.decoder.RNNTHead','gigaam.preprocess.FeatureExtractor'}
REVIEWED_SOURCE_SHA=FILES['modeling_gigaam.py'][1]


def static_validate_assets(root):
    root=root.resolve(strict=True);m=json.loads((root/'asset_manifest.json').read_text())
    if (m['repo'],m['revision'])!=(REPO,REV):raise ValueError('Require pinned official GigaAM source')
    for name,(size,expected) in FILES.items():
        path=(root/name).resolve(strict=True)
        if path.parent!=root or path.stat().st_size!=size:raise ValueError('GigaAM asset path/size mismatch')
        actual=hash_file(path)
        if actual!=m['files'][name]['sha256'] or expected and actual!=expected:raise ValueError('Pinned GigaAM hash mismatch')
    source=(root/'modeling_gigaam.py').read_text(encoding='utf-8')
    if hash_file(root/'modeling_gigaam.py')!=REVIEWED_SOURCE_SHA:raise ValueError('Unreviewed GigaAM Python source')
    tree=ast.parse(source)
    # The known pinned source was reviewed; additional guard against dynamic
    # expression execution primitive calls. `.eval()` is ordinary Torch mode.
    if any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id in {'eval','exec','compile','__import__'} for n in ast.walk(tree)):
        raise ValueError('Unexpected dynamic execution primitive')
    config=json.loads((root/'config.json').read_text())
    targets=set()
    def check(node):
        if isinstance(node,dict):
            for k,v in node.items():
                if k=='_target_':targets.add(v)
                check(v)
        elif isinstance(node,list):
            for x in node:check(x)
        elif isinstance(node,str) and '${' in node:raise ValueError('Dynamic config interpolation unsupported')
    check(config['cfg'])
    if targets!=EXPECTED_TARGETS or set(config['cfg']['decodings'])!={'raw','e2e'}:raise ValueError('Unexpected pinned model architecture')
    return root,m,config


def deny_network():
    # Defense-in-depth for reviewed local inference subprocess: deny outbound
    # Python socket connections and DNS, and enforce offline HF local-only load.
    os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1';os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
    connect=socket.socket.connect;connect_ex=socket.socket.connect_ex
    def guarded(self,address):
        if self.family in (socket.AF_INET,socket.AF_INET6):raise RuntimeError('Network disabled in local GigaAM probe')
        return connect(self,address)
    def guarded_ex(self,address):
        if self.family in (socket.AF_INET,socket.AF_INET6):raise RuntimeError('Network disabled in local GigaAM probe')
        return connect_ex(self,address)
    socket.socket.connect=guarded;socket.socket.connect_ex=guarded_ex
    def no_dns(*args,**kwargs):raise RuntimeError('DNS disabled in local GigaAM probe')
    socket.getaddrinfo=no_dns


def load_local_class(source):
    # Explicit reviewed local class import, NOT AutoModel/trust_remote_code.
    spec=importlib.util.spec_from_file_location('_reviewed_gigaam_v4',source)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    return module.GigaAMModel,module.GigaAMConfig


def parameter_ledger(root):
    from overthink import modelio
    result={}
    for name in ('model.safetensors','vad.safetensors'):
        m=modelio.inspect_model(root/name);dtypes={}
        for t in m['tensors']:
            item=dtypes.setdefault(t['dtype'],{'elements':0,'bytes':0});item['elements']+=t['params'];item['bytes']+=t['nbytes']
        result[name]={'serialized_tensor_elements':m['parameters'],'tensor_storage_bytes':m['bytes'],'dtype_breakdown':dtypes,'tensors':m['tensor_count']}
    return result


def summarize(rows,mode):
    result={}
    for lang in ('en','ru'):
        rr=[r for r in rows if r['language']==lang];g={}
        for key in (('asr_complete_ms','component_rtf') if mode=='offline' else ('first_raw_partial_audio_ms','first_raw_partial_wall_ms','first_e2e_partial_audio_ms','first_e2e_partial_wall_ms','final_after_audio_end_ms','total_compute_ms','compute_rtf','packet_compute_p95_ms')):
            vs=[r[key] for r in rr if r.get(key) is not None]
            g[key]={'n':len(vs),'p50':percentile(vs,.5),'p95':percentile(vs,.95)}
        for head in ('raw','e2e'):
            errors=sum(r['outputs'][head]['word_errors'] for r in rr);words=sum(r['outputs'][head]['reference_words'] for r in rr)
            g[head]={'word_errors':errors,'reference_words':words,'micro_wer':errors/words,'clips':len(rr)}
        result[lang]=g
    return result


def result_row(row,outputs):
    return {'language':row['language'],'id':row['id'],'source_filename':row['source_filename'],'audio_sha256':row['audio_sha256'],
            'reference':row['reference'],'outputs':{head:{'hypothesis':text,**word_errors(row['reference'],text)} for head,text in outputs.items()}}


def worker(root,demo,threads,paced,report_path,commands_dir=None):
    deny_network();root,manifest,config=static_validate_assets(root);demo,m=verified_demo(demo)
    ledger=parameter_ledger(root)
    import torch
    import transformers
    import torchaudio
    import soundfile as sf
    import numpy as np
    torch.set_num_threads(threads);torch.set_num_interop_threads(1)
    model_cls,config_cls=load_local_class(root/'modeling_gigaam.py')
    cfg=config_cls.from_dict(config)
    # HF Transformers 5.3 meta initialization is incompatible with native
    # torchaudio MelScale's scalar-valued filterbank validation. Construct the
    # reviewed class on real CPU and strict-copy local Safetensors one tensor at
    # a time instead. Pin local tokenizer paths explicitly; no cached-file lookup.
    cfg._tokenizer_paths={name:str(root/name) for name in ('e2e_tokenizer.model','raw_tokenizer.model')}
    cfg.local_files_only=True
    start=time.perf_counter_ns()
    model=model_cls(cfg).to(dtype=torch.float32).eval()
    from safetensors import safe_open
    target=model.state_dict(keep_vars=True)
    with safe_open(str(root/'model.safetensors'),framework='pt',device='cpu') as source,torch.no_grad():
        keys=set(source.keys());expected=set(target)
        if keys!=expected:raise RuntimeError(f'Native checkpoint mapping mismatch: missing={sorted(expected-keys)[:15]}, extra={sorted(keys-expected)[:15]}')
        for name in sorted(keys):
            tensor=source.get_tensor(name)
            if tensor.shape!=target[name].shape:raise RuntimeError('Native checkpoint shape mismatch: '+name)
            target[name].copy_(tensor);del tensor
    del target
    load_ms=(time.perf_counter_ns()-start)/1e6
    params=sum(p.numel() for p in model.parameters());buffers=sum(b.numel() for b in model.buffers())
    language_conditioning=model.model.language_embedding is not None
    data=[]
    for row in m['samples']:
        t=time.perf_counter_ns();wave,rate=sf.read(str(demo/row['path']),dtype='float32',always_2d=False);decode_ms=(time.perf_counter_ns()-t)/1e6
        if rate!=16000 or wave.ndim!=1 or not 0<len(wave)<=20*rate or not np.isfinite(wave).all():raise ValueError('Expected finite 16kHz mono bounded FLEURS clip')
        data.append((row,torch.from_numpy(np.ascontiguousarray(wave)),decode_ms))
    report={'status':'in_progress','source':manifest,'asset_tensor_ledger':ledger,'loaded_model_unique_parameters':params,'loaded_model_buffer_elements':buffers,
            'source_sha256':REVIEWED_SOURCE_SHA,'config_target_allowlist':sorted(EXPECTED_TARGETS),'device':'CPU Linux cloud','architecture':platform.machine(),
            'versions':{'torch':torch.__version__,'transformers':transformers.__version__,'torchaudio':torchaudio.__version__,'sentencepiece':importlib.metadata.version('sentencepiece')},
            'threads':threads,'model_dtype':str(next(model.parameters()).dtype),'model_load_ms':load_ms,'runtime_loading':'Reviewed native real CPU constructor and strict per-tensor Safetensors copy; HF 5.3 meta MelScale constructor incompatible','language_conditioning_available':language_conditioning,
            'language_note':'Dataset language used for scoring. GigaAM-v4 pinned config lacks language conditioning (bilingual recognizer auto language behavior); no forced language effect assumed.',
            'dataset':{k:m[k] for k in ('dataset','dataset_revision','dataset_license','dataset_card','sampling_rule')},'offline':[], 'streaming':{},
            'limits':['Six small public read-speech dev clips; not a representative WER or command accuracy claim.',
                      'Native stateful ASR uses prerecorded packet arrival, not microphone/device/endpointing. Paced replay timing is wall-clock under simulated availability.',
                      'Same 160-ms packets for 160/640-ms model future contexts; no future packets before scheduled availability.',
                      'Model full-context and streaming raw/e2e heads scored on same normalized references, no numeral normalization.',
                      'No actual GigaAM VAD execution, no TTS/LLM, no target hardware inference claim. Local pinned weights and reviewed source only.']}
    def save(status):
        report['status']=status;report['worker_peak_rss_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        report_path.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    save('loaded')
    print('GIGAAM LOADED',params,load_ms,flush=True)
    with torch.inference_mode():
        for row,wave,decode_ms in data:
            t=time.perf_counter_ns();lengths=torch.tensor([len(wave)])
            encoded,encoded_lengths=model.model(wave[None],lengths,language=row['language']);decoded=model.model.decode(encoded,encoded_lengths)
            elapsed=(time.perf_counter_ns()-t)/1e6;outputs={head:decoded[head][0] for head in ('raw','e2e')}
            r=result_row(row,outputs);r.update(audio_seconds=len(wave)/16000,audio_decode_ms=decode_ms,asr_complete_ms=elapsed,component_rtf=(decode_ms+elapsed)/(len(wave)/16))
            report['offline'].append(r);print('OFFLINE',row['language'],row['id'],round(elapsed,1),r['outputs']['raw']['word_errors'],r['outputs']['e2e']['word_errors'],flush=True);save('offline_partial')
        report['offline_summary']=summarize(report['offline'],'offline');save('offline_complete')
        original_chunk=model.model.encoder.chunk_size
        for context in (160,640):
            rows=[];report['streaming'][str(context)]={'rows':rows,'packet_duration_ms':160,'future_context_ms':context,'paced_input':paced}
            for row,wave,decode_ms in data:
                stream=model.create_stream(future_context_ms=context,language=row['language']);assert stream.future_context_ms==context
                duration=len(wave)/16000;pieces={'raw':[],'e2e':[]};first={head:None for head in pieces};packets=[];compute_total=0.;seen=0
                t0=time.perf_counter_ns()
                for packet in wave.split(2560):
                    seen+=len(packet);available_ms=seen/16
                    if paced:
                        delay=(t0+available_ms*1e6-time.perf_counter_ns())/1e9
                        if delay>0:time.sleep(delay)
                    start=time.perf_counter_ns();partial=stream.transcribe_partial(packet);done=time.perf_counter_ns();compute=(done-start)/1e6;compute_total+=compute
                    wall=(done-t0)/1e6
                    for head in pieces:
                        delta=partial[head].text;pieces[head].append(delta)
                        if delta.strip() and first[head] is None:first[head]={'audio_ms':available_ms,'wall_ms':wall}
                    packets.append({'audio_available_ms':available_ms,'compute_ms':compute,'callback_wall_ms':wall,'lag_after_scheduled_arrival_ms':wall-available_ms if paced else None})
                start=time.perf_counter_ns();tail=stream.flush();done=time.perf_counter_ns();flush_compute=(done-start)/1e6;compute_total+=flush_compute;wall=(done-t0)/1e6
                for head in pieces:
                    delta=tail[head].text;pieces[head].append(delta)
                    if delta.strip() and first[head] is None:first[head]={'audio_ms':duration*1000,'wall_ms':wall,'only_at_flush':True}
                outputs={head:''.join(parts) for head,parts in pieces.items()};r=result_row(row,outputs)
                def f(head,key):return first[head][key] if first[head] else None
                r.update(audio_seconds=duration,audio_decode_ms=decode_ms,first_raw_partial_audio_ms=f('raw','audio_ms'),first_raw_partial_wall_ms=f('raw','wall_ms'),
                         first_e2e_partial_audio_ms=f('e2e','audio_ms'),first_e2e_partial_wall_ms=f('e2e','wall_ms'),first_raw_only_at_flush=bool(first['raw'] and first['raw'].get('only_at_flush')),
                         first_e2e_only_at_flush=bool(first['e2e'] and first['e2e'].get('only_at_flush')),total_wall_ms=wall,flush_compute_ms=flush_compute,
                         final_after_audio_end_ms=max(0.,wall-duration*1000) if paced else None,total_compute_ms=compute_total,compute_rtf=compute_total/(duration*1000),
                         packet_compute_p95_ms=percentile([p['compute_ms'] for p in packets],.95),packets=packets)
                rows.append(r);print('STREAM',context,row['language'],row['id'],round(compute_total,1),r['first_raw_partial_audio_ms'],r['outputs']['raw']['word_errors'],flush=True);save('streaming_partial')
            report['streaming'][str(context)]['summary']=summarize(rows,'streaming');save('streaming_context_complete')
        model.model.encoder.chunk_size=original_chunk
    save('core_complete')
    if commands_dir is not None:
        from benchmarks.voice_command_probe import eval_gigaam
        try:
            report['synthetic_commands']=eval_gigaam(model,commands_dir);report['synthetic_commands_status']='complete'
        except Exception as exc:
            report['synthetic_commands_status']='failed';report['synthetic_commands_error']=f'{type(exc).__name__}: {exc}'
    save('complete')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model-dir',required=True,type=Path);p.add_argument('--demo-dir',required=True,type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--threads',type=int,default=4);p.add_argument('--rss-limit-mib',type=int,default=2800);p.add_argument('--unpaced',action='store_true');p.add_argument('--commands-dir',type=Path,help='Optional synthetic commands after core FLEURS streaming test');p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS);a=p.parse_args()
    if a.output.exists() or not 1<=a.threads<=8 or not 1024<=a.rss_limit_mib<=3500:raise ValueError('Require unused output and bounded thread/RSS settings')
    if a.worker:worker(a.model_dir,a.demo_dir,a.threads,not a.unpaced,a.output,a.commands_dir);return
    import psutil
    cap=a.rss_limit_mib*1024**2;peak=0;start=time.monotonic();cmd=[sys.executable,'-m','benchmarks.voice_gigaam_probe','--model-dir',str(a.model_dir.resolve()),'--demo-dir',str(a.demo_dir.resolve()),'--output',str(a.output.resolve()),'--threads',str(a.threads),'--rss-limit-mib',str(a.rss_limit_mib),'--worker']+(['--unpaced'] if a.unpaced else [])+(['--commands-dir',str(a.commands_dir.resolve())] if a.commands_dir else [])
    proc=subprocess.Popen(cmd)
    try:
        ps=psutil.Process(proc.pid)
        while proc.poll() is None:
            try:rss=ps.memory_info().rss+sum(c.memory_info().rss for c in ps.children(recursive=True))
            except psutil.NoSuchProcess:break
            peak=max(peak,rss)
            if rss>cap or time.monotonic()-start>900:
                proc.kill();proc.wait();raise RuntimeError('GigaAM probe exceeded monitored time/memory cap; any report is partial')
            time.sleep(.05)
        if proc.wait()!=0:raise RuntimeError('GigaAM worker failed; any report is partial')
    finally:
        if proc.poll() is None:proc.kill();proc.wait()
    report=json.loads(a.output.read_text());report['monitor']={'rss_cap_bytes':cap,'peak_sampled_process_tree_rss_bytes':peak,'poll_interval_ms':50,'wall_seconds':time.monotonic()-start}
    if report['worker_peak_rss_bytes']>cap:report['status']='over_memory_cap';a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');raise RuntimeError('GigaAM peak exceeded cap')
    a.output.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+'\n')

if __name__=='__main__':main()
