"""Synthetic bilingual command ASR fixture: generate local Piper clips, evaluate lexical critical groups.

No user speech, no external action and no audio committed. Fixed authored text
and ordered critical alternatives frozen independently of model outputs. TTS
speech is not representative natural/noisy speech. Optional deterministic white
noise diagnostic is separate from clean samples.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import resource
import time
import wave
import numpy as np
from benchmarks.voice_latency import word_errors,words,percentile
from benchmarks.inspect_piper_voice_budget import VOICES,REV

FIXTURE=Path(__file__).resolve().parent/'voice_synthetic_commands.json'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        while chunk:=f.read(1024**2):h.update(chunk)
    return h.hexdigest()


def tokens(text):return [w.replace('ё','е') for w in words(text)]


def critical_retention(text,groups):
    t=tokens(text);previous=0;matched=[]
    # Ordered exact contiguous alternative phrases. Missing group does not
    # prevent checking subsequent groups, but any miss fails exact-all.
    for group in groups:
        best=None
        for phrase in group:
            p=tokens(phrase)
            for i in range(previous,len(t)-len(p)+1):
                if t[i:i+len(p)]==p:
                    candidate=(i+len(p),i)
                    if best is None or candidate<best:best=candidate
                    break
        matched.append(best is not None)
        if best is not None:previous=best[0]
    return {'critical_groups':len(groups),'critical_groups_correct':sum(matched),'critical_all_correct':all(matched),'critical_group_matches':matched}


def generate(voices,budget_report,out):
    import scipy.signal
    import onnxruntime as ort
    from piper_tts import PiperVoice
    from piper_tts.config import PiperConfig
    from piper_tts.voice import ESPEAK_DATA_DIR
    import gc
    ort.disable_telemetry_events();ort.set_seed(20261229)
    fixtures=json.loads(FIXTURE.read_text())['cases'];budget=json.loads(budget_report.read_text())
    if budget['revision']!=REV:raise ValueError('Require pinned licensed Piper report')
    out.mkdir(parents=False,exist_ok=False);rows=[]
    for lang,prefix,name,_,_ in VOICES:
        inventory=next(v for v in budget['voices'] if v['language']==lang);folder=voices/lang
        for f,meta in inventory['files'].items():
            if (folder/f).stat().st_size!=meta['bytes'] or sha(folder/f)!=meta['sha256']:raise ValueError('Pinned voice file mismatch')
        opts=ort.SessionOptions();opts.intra_op_num_threads=2;opts.inter_op_num_threads=1;opts.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
        session=ort.InferenceSession(str(folder/(name+'.onnx')),sess_options=opts,providers=['CPUExecutionProvider'])
        voice=PiperVoice(session=session,config=PiperConfig.from_dict(json.loads((folder/(name+'.onnx.json')).read_text())),espeak_data_dir=ESPEAK_DATA_DIR,download_dir=voices,use_tashkeel=False)
        for case in [r for r in fixtures if r['language']==lang]:
            chunks=list(voice.synthesize(case['reference']));sr=chunks[0].sample_rate
            audio=np.concatenate([c.audio_float_array for c in chunks]);g=math.gcd(sr,16000);audio=scipy.signal.resample_poly(audio,16000//g,sr//g).astype(np.float32)
            assert len(audio)<=16000*20 and np.isfinite(audio).all()
            variants=[('clean',audio)]
            # Predeclared diagnostic subset, no model-based selection. White
            # noise not real-world room/reverberation/overlapping speakers.
            if int(case['id'][-2:]) in (3,4,6,10):
                rng=np.random.default_rng(20261229+(100 if lang=='ru' else 0)+int(case['id'][-2:]))
                noise=rng.standard_normal(audio.shape).astype(np.float32)
                rms=float(np.sqrt(np.mean(audio**2)));noise*=rms/(10**(.5)*float(np.sqrt(np.mean(noise**2))))
                variants.append(('white_noise_10db',audio+noise))
            for variant,samples in variants:
                p=out/f'{case["id"]}-{variant}.wav';maxval=float(np.max(np.abs(samples)))
                if maxval>1:samples=samples/maxval
                pcm=np.rint(np.clip(samples,-1,1)*32767).astype('<i2')
                with wave.open(str(p),'wb') as w:w.setnchannels(1);w.setsampwidth(2);w.setframerate(16000);w.writeframes(pcm.tobytes())
                rows.append({**case,'variant':variant,'voice':name,'path':p.name,'audio_sha256':sha(p),'audio_seconds':len(pcm)/16000})
        del voice,session;gc.collect()
    manifest={'fixture_sha256':sha(FIXTURE),'fixture':FIXTURE.name,'voice_revision':REV,'source':'Synthetic benign TTS command audio; no user recordings or real effects',
              'noise':'Predeclared 8 clips at 10 dB white-noise SNR before joint anti-clipping scaling','cases':rows}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')


def load_cases(root):
    m=json.loads((root/'manifest.json').read_text());fixtures={r['id']:r for r in json.loads(FIXTURE.read_text())['cases']}
    if m['fixture_sha256']!=sha(FIXTURE) or m['voice_revision']!=REV:raise ValueError('Synthetic fixture mismatch')
    for row in m['cases']:
        if any(row[k]!=fixtures[row['id']][k] for k in ('language','reference','critical_groups')):raise ValueError('Synthetic reference changed')
        p=(root/row['path']).resolve(strict=True)
        if p.parent!=root.resolve() or sha(p)!=row['audio_sha256']:raise ValueError('Synthetic audio hash mismatch')
    return m


def score(row,text):
    return {**word_errors(row['reference'],text),**critical_retention(text,row['critical_groups']),'hypothesis':text}


def summary(rows,heads):
    report={}
    for variant in sorted({x['variant'] for x in rows}):
        report[variant]={}
        for lang in ('en','ru'):
            rr=[x for x in rows if x['variant']==variant and x['language']==lang];groups={}
            for head in heads:
                qq=[r['outputs'][head] for r in rr];err=sum(x['word_errors'] for x in qq);words_n=sum(x['reference_words'] for x in qq);correct=sum(x['critical_groups_correct'] for x in qq);total=sum(x['critical_groups'] for x in qq)
                groups[head]={'cases':len(qq),'word_errors':err,'reference_words':words_n,'micro_wer':err/words_n,'critical_groups_correct':correct,'critical_groups':total,'critical_group_accuracy':correct/total,'all_critical_cases_correct':sum(x['critical_all_correct'] for x in qq),'all_critical_case_accuracy':sum(x['critical_all_correct'] for x in qq)/len(qq)}
            groups['component_ms']={'p50':percentile([r['component_ms'] for r in rr],.5),'p95':percentile([r['component_ms'] for r in rr],.95)};report[variant][lang]=groups
    return report


def matched_noise_summary(rows,heads):
    ids={r['id'] for r in rows if r['variant']=='white_noise_10db'}
    return summary([r for r in rows if r['id'] in ids],heads)


def eval_gigaam(model,root):
    import soundfile as sf
    import torch
    m=load_cases(root);rows=[]
    with torch.inference_mode():
        for row in m['cases']:
            wavef,sr=sf.read(str(root/row['path']),dtype='float32');assert sr==16000 and wavef.ndim==1 and 0<len(wavef)<=320000
            waveform=torch.from_numpy(wavef);start=time.perf_counter_ns();encoded,lengths=model.model(waveform[None],torch.tensor([len(waveform)]),language=row['language']);outputs=model.model.decode(encoded,lengths);elapsed=(time.perf_counter_ns()-start)/1e6
            report={**{k:row[k] for k in ('id','language','reference','variant','audio_sha256')},'component_ms':elapsed,'outputs':{head:score(row,outputs[head][0]) for head in ('raw','e2e')}}
            rows.append(report);print('COMMAND GIGAAM',row['id'],row['variant'],round(elapsed,1),report['outputs']['raw']['critical_all_correct'],flush=True)
    return {'fixture_sha256':m['fixture_sha256'],'rows':rows,'summary':summary(rows,['raw','e2e']),'matched_clean_noise_summary':matched_noise_summary(rows,['raw','e2e']),'scope':'Offline pre-recorded synthetic TTS clips; ordered critical lexical checks, not actual intent/slot authorization.'}


def eval_whisper(model_dir,root):
    from faster_whisper import WhisperModel,decode_audio
    m=load_cases(root);model=WhisperModel(str(model_dir),device='cpu',compute_type='int8',cpu_threads=2,num_workers=1,local_files_only=True);rows=[]
    for row in m['cases']:
        wavef=decode_audio(str(root/row['path']),sampling_rate=16000);start=time.perf_counter_ns()
        seg,info=model.transcribe(wavef,language=row['language'],beam_size=1,best_of=1,temperature=0.,condition_on_previous_text=False,vad_filter=False,word_timestamps=False)
        text=' '.join(s.text.strip() for s in seg).strip();elapsed=(time.perf_counter_ns()-start)/1e6
        report={**{k:row[k] for k in ('id','language','reference','variant','audio_sha256')},'component_ms':elapsed,'outputs':{'text':score(row,text)}}
        rows.append(report);print('COMMAND WHISPER',row['id'],row['variant'],round(elapsed,1),report['outputs']['text']['critical_all_correct'],flush=True)
    return {'fixture_sha256':m['fixture_sha256'],'rows':rows,'summary':summary(rows,['text']),'matched_clean_noise_summary':matched_noise_summary(rows,['text']),'scope':'Offline forced-language synthetic TTS; ordered critical lexical checks, not actual intent/slot authorization.',
            'worker_peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024}


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    g=sub.add_parser('generate');g.add_argument('--voices',type=Path,required=True);g.add_argument('--budget-report',type=Path,required=True);g.add_argument('--output-dir',type=Path,required=True)
    w=sub.add_parser('whisper');w.add_argument('--model-dir',type=Path,required=True);w.add_argument('--commands-dir',type=Path,required=True);w.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.command=='generate':generate(a.voices,a.budget_report,a.output_dir)
    else:
        if a.output.exists():raise FileExistsError('Report exists')
        r=eval_whisper(a.model_dir,a.commands_dir);a.output.write_text(json.dumps(r,indent=2,ensure_ascii=False,allow_nan=False)+'\n')

if __name__=='__main__':main()
