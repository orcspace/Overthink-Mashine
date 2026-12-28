"""CPU INT8 multilingual Whisper tiny component benchmark on public FLEURS clips.

No microphone, live streaming, user speech, or external inference. Local-only
pinned demo prepared by prepare_asr_demo.py. Process RSS monitored below 1GB.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time

from benchmarks.voice_latency import word_errors,percentile
from benchmarks.prepare_asr_demo import DATASET,DATASET_REV,MODEL,MODEL_REV,MODEL_FILES,WAV_CAP


def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while chunk:=f.read(1024**2):h.update(chunk)
    return h.hexdigest()


def verified_demo(root):
    root=root.resolve(strict=True);manifest_path=root/'manifest.json'
    if manifest_path.stat().st_size>1024**2:raise ValueError('Demo manifest exceeds cap')
    m=json.loads(manifest_path.read_text(encoding='utf-8'))
    if (m.get('dataset'),m.get('dataset_revision'),m.get('model'),m.get('model_revision'))!=(DATASET,DATASET_REV,MODEL,MODEL_REV):raise ValueError('Expected pinned public demo sources')
    if not 2<=len(m['samples'])<=10 or set(s['language'] for s in m['samples'])!={'en','ru'}:raise ValueError('Expected bounded bilingual demo')
    for name,size in MODEL_FILES.items():
        p=(root/'model'/name).resolve(strict=True);desc=m['model_files'][name]
        if p.parent!=root/'model' or p.stat().st_size!=size or sha256(p)!=desc['sha256']:raise ValueError('Model file mismatch')
    for row in m['samples']:
        path=(root/row['path']).resolve(strict=True)
        if path.parent!=root/'audio' or path.stat().st_size>WAV_CAP or sha256(path)!=row['audio_sha256']:raise ValueError('Audio file mismatch')
    return root,m


def worker(root,repeats,threads):
    import ctranslate2
    import faster_whisper
    import onnxruntime
    import av
    from faster_whisper import WhisperModel,decode_audio
    onnxruntime.disable_telemetry_events()
    root,m=verified_demo(root);start=time.perf_counter_ns()
    model=WhisperModel(str(root/'model'),device='cpu',compute_type='int8',cpu_threads=threads,num_workers=1,local_files_only=True)
    model_load_ms=(time.perf_counter_ns()-start)/1e6
    def run(row,auto=False):
        t=time.perf_counter_ns();wave=decode_audio(str(root/row['path']),sampling_rate=16000);decode_ms=(time.perf_counter_ns()-t)/1e6
        duration=len(wave)/16000
        if not 0<duration<=20:raise ValueError('Audio duration outside bounded demo')
        t=time.perf_counter_ns()
        segments,info=model.transcribe(wave,language=None if auto else row['language'],task='transcribe',
                    beam_size=1,best_of=1,temperature=0.0,condition_on_previous_text=False,vad_filter=False,word_timestamps=False)
        pieces=[];first=None
        for seg in segments:
            if first is None:first=(time.perf_counter_ns()-t)/1e6
            pieces.append(seg.text)
        asr_ms=(time.perf_counter_ns()-t)/1e6;hyp=' '.join(x.strip() for x in pieces).strip()
        err=word_errors(row['reference'],hyp)
        return {'language':row['language'],'id':row['id'],'source_filename':row['source_filename'],'reference':row['reference'],'hypothesis':hyp,
                'audio_seconds':duration,'audio_decode_ms':decode_ms,'first_segment_ms':first,'asr_complete_ms':asr_ms,'component_total_ms':decode_ms+asr_ms,
                'component_rtf':(decode_ms+asr_ms)/(duration*1000),'segment_count':len(pieces),'detected_or_forced_language':info.language,
                'language_probability':float(info.language_probability),**err}
    first=run(m['samples'][0]);known=[];auto_rows=[]
    for rep in range(repeats):
        for row in m['samples']:
            r=run(row);r['repeat']=rep;known.append(r);print('ASR known',r['language'],r['id'],round(r['asr_complete_ms'],1),r['word_errors'],flush=True)
    for row in m['samples']:
        r=run(row,True);auto_rows.append(r);print('ASR auto',r['language'],r['id'],r['detected_or_forced_language'],r['word_errors'],flush=True)
    def summarize(rows,quality):
        result={}
        for lang in ('en','ru'):
            rr=[r for r in rows if r['language']==lang];qq=[r for r in quality if r['language']==lang];g={}
            for key in ('audio_seconds','audio_decode_ms','first_segment_ms','asr_complete_ms','component_total_ms','component_rtf'):
                values=[r[key] for r in rr if r[key] is not None];g[key]={'n':len(values),'p50':percentile(values,.5),'p95':percentile(values,.95)}
            g['quality_unique_clips']=len(qq);g['word_errors']=sum(r['word_errors'] for r in qq);g['reference_words']=sum(r['reference_words'] for r in qq);g['micro_wer']=g['word_errors']/g['reference_words']
            g['language_matches']=sum(r['detected_or_forced_language']==lang for r in qq);result[lang]=g
        return result
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 # Linux KiB
    return {'source':{k:m[k] for k in ('dataset','dataset_revision','dataset_license','dataset_card','model','model_revision','model_license','model_card','sampling_rule','network_payload_read_by_language','model_files')},
            'sample_provenance':[{k:r[k] for k in ('language','dataset_config','split','id','source_filename','audio_sha256','audio_bytes')} for r in m['samples']],
            'device':'CPU cloud Linux','architecture':platform.machine(),'compute_type':'CTranslate2 int8','threads':threads,'model_parameters_approximate':39_000_000,
            'versions':{'faster_whisper':faster_whisper.__version__,'ctranslate2':ctranslate2.__version__,'av':av.__version__,'onnxruntime':onnxruntime.__version__},
            'settings':{'beam_size':1,'best_of':1,'temperature':0,'condition_on_previous_text':False,'vad_filter':False,'word_timestamps':False},
            'model_load_ms':model_load_ms,'first_call_after_model_load':first,'worker_peak_rss_bytes':peak,
            'known_language':{'note':'language forced from public dataset label, not language ID','rows':known,'summary':summarize(known,[r for r in known if r['repeat']==0])},
            'automatic_language':{'note':'language inferred once from complete utterance','rows':auto_rows,'summary':summarize(auto_rows,auto_rows)},
            'limitations':['Entire pre-recorded waveform available before decoding; first segment delivery is NOT live streaming or first spoken word latency.',
                           'Six FLEURS development read-speech clips, three per language, selected by archive order/duration rather than model output. Not representative WER or tool-command accuracy.',
                           'Word-error rate uses Unicode normalized casefold and punctuation-insensitive tokenization; no number normalization. WER may exceed 100%.',
                           'No microphone, endpointing, device playback, TTS, LLM or real speech interruption integration.',
                           'CPU cloud only, model load measured with file hashes read first (OS file cache not cold); p95 unstable with tiny samples.',
                           'Known-language repeated runs used for timing; WER only first warm run per unique clip. Auto mode independent measured once per clip.']}


def monitored(args):
    import psutil
    output=args.output.resolve();cmd=[sys.executable,'-m','benchmarks.voice_asr_probe','--demo-dir',str(args.demo_dir.resolve()),'--output',str(output),
                                    '--repeats',str(args.repeats),'--threads',str(args.threads),'--worker']
    cap=950*1024**2;peak=0;start=time.monotonic()
    proc=subprocess.Popen(cmd)
    try:
        ps=psutil.Process(proc.pid)
        while proc.poll() is None:
            try:rss=ps.memory_info().rss+sum(c.memory_info().rss for c in ps.children(recursive=True))
            except psutil.NoSuchProcess:break
            peak=max(peak,rss)
            if rss>cap or time.monotonic()-start>240:
                proc.kill();proc.wait();output.unlink(missing_ok=True);raise RuntimeError('ASR probe exceeded monitored 950 MiB RSS or 240 second time cap')
            time.sleep(.025)
        if proc.wait()!=0:raise RuntimeError('ASR benchmark worker failed')
    finally:
        if proc.poll() is None:proc.kill();proc.wait()
    result=json.loads(output.read_text())
    result['monitor']={'rss_cap_bytes':cap,'peak_sampled_process_tree_rss_bytes':peak,'poll_interval_ms':25,'wall_seconds':time.monotonic()-start}
    if result['worker_peak_rss_bytes']>cap:output.unlink(missing_ok=True);raise RuntimeError('Worker peak RSS exceeded cap')
    output.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--demo-dir',required=True,type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--repeats',type=int,default=2);p.add_argument('--threads',type=int,default=2);p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS);a=p.parse_args()
    if a.output.exists() or not 1<=a.repeats<=4 or not 1<=a.threads<=4:raise ValueError('Require new report, repeats 1–4 and threads 1–4')
    if a.worker:
        result=worker(a.demo_dir,a.repeats,a.threads);a.output.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    else:monitored(a)

if __name__=='__main__':main()
