"""Actual resident offline Piper RU/EN sentence synthesis; no audio retained.

Official piper-tts Python API yields one entire synthesized sentence per chunk.
This is NOT its optional libpiper split-decoder streaming path and not playback.
"""
from __future__ import annotations
import argparse
import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time
import numpy as np
from benchmarks.voice_latency import percentile
from benchmarks.inspect_piper_voice_budget import VOICES,MODEL_BYTES,REV,REPO

TEXTS={
 'en':['Your workspace is ready.','The report has been saved.','Please confirm the folder name.','I found three matching files.',
       'The current task has been paused.','I can help you review the settings.','Your notes are open in the editor.',
       'The previous action is still pending confirmation.','The test finished successfully and the results are ready to review.',
       'Please check the summary before we continue with the next task.'],
 'ru':['Рабочее пространство готово.','Отчёт сохранён.','Пожалуйста, подтвердите название папки.','Я нашёл три подходящих файла.',
       'Текущая задача приостановлена.','Я могу помочь проверить настройки.','Ваши заметки открыты в редакторе.',
       'Предыдущее действие ещё ожидает подтверждения.','Тест завершился успешно, и результаты готовы к проверке.',
       'Пожалуйста, проверьте краткое резюме перед следующей задачей.'],
}


def hash_file(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while chunk:=f.read(1024**2):h.update(chunk)
    return h.hexdigest()


def acoustic_onset(audio,rate):
    # Only waveform-domain energy, never audible playback or semantic quality.
    size=max(1,rate//100)
    for start in range(0,len(audio)-size+1,size):
        if float(np.sqrt(np.mean(audio[start:start+size].astype(np.float64)**2)))>=.01:return start/rate*1000
    return None


def worker(root,budget_report,repeats,threads):
    import onnxruntime as ort
    from piper_tts import PiperVoice
    from piper_tts.config import PiperConfig
    from piper_tts.voice import ESPEAK_DATA_DIR
    ort.disable_telemetry_events();root=root.resolve(strict=True)
    provenance=json.loads(budget_report.read_text());reports=[]
    if provenance.get('revision')!=REV:raise ValueError('Require pinned inventoried Piper voice report')
    for language,prefix,voice_name,cardbytes,configbytes in VOICES:
        info=next(v for v in provenance['voices'] if v['language']==language)
        folder=root/language;model=folder/(voice_name+'.onnx');config=folder/(voice_name+'.onnx.json')
        for filename,meta in info['files'].items():
            f=(folder/filename).resolve(strict=True)
            if f.parent!=folder or f.stat().st_size!=meta['bytes'] or hash_file(f)!=meta['sha256']:raise ValueError('Pinned asset mismatch')
        # Voice API uses ONNXRuntime CPU; explicitly constrain threads to avoid
        # default full-machine pool. Model file was hashed/read first (OS warm).
        opts=ort.SessionOptions();opts.intra_op_num_threads=threads;opts.inter_op_num_threads=1;opts.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
        start=time.perf_counter_ns();session=ort.InferenceSession(str(model),sess_options=opts,providers=['CPUExecutionProvider']);
        voice=PiperVoice(session=session,config=PiperConfig.from_dict(json.loads(config.read_text())),espeak_data_dir=ESPEAK_DATA_DIR,download_dir=root,use_tashkeel=False)
        load_ms=(time.perf_counter_ns()-start)/1e6
        def synth(text):
            t=time.perf_counter_ns();chunks=[];first=None;rate=None
            for chunk in voice.synthesize(text):
                # Generator yields a whole sentence. Conversion to PCM occurs now.
                pcm=chunk.audio_int16_bytes
                if first is None:first=(time.perf_counter_ns()-t)/1e6
                rate=chunk.sample_rate;chunks.append(np.frombuffer(pcm,dtype='<i2').copy())
            end=time.perf_counter_ns()
            if not chunks:raise RuntimeError('Empty Piper synthesis')
            pcm=np.concatenate(chunks);elapsed=(end-t)/1e6;duration=len(pcm)/rate*1000
            onset=acoustic_onset(pcm.astype(np.float32)/32768,rate)
            return {'whole_sentence_synthesis_ms':elapsed,'first_complete_sentence_pcm_ms':first,'audio_duration_ms':duration,
                    'rtf':elapsed/duration,'sentence_chunks':len(chunks),'sample_rate':rate,'waveform_energy_onset_ms':onset}
        cold=synth(TEXTS[language][0]);rows=[]
        for rep in range(repeats):
            for i,text in enumerate(TEXTS[language]):
                row={'utterance_id':i,'repeat':rep,**synth(text)};rows.append(row);print(language,i,round(row['whole_sentence_synthesis_ms'],1),flush=True)
        keys=('whole_sentence_synthesis_ms','first_complete_sentence_pcm_ms','audio_duration_ms','rtf','waveform_energy_onset_ms')
        summary={k:{'n':sum(r[k] is not None for r in rows),'p50':percentile([r[k] for r in rows if r[k] is not None],.5),'p95':percentile([r[k] for r in rows if r[k] is not None],.95)} for k in keys}
        reports.append({'language':language,'voice':voice_name,'load_ms':load_ms,'first_call_after_load':cold,'warm_samples':rows,'summary':summary,'utterances':TEXTS[language]})
        del voice,session;gc.collect()
    return {'source_repo':REPO,'revision':REV,'voices':reports,'device':'cloud Linux CPU','architecture':platform.machine(),'threads':threads,
            'piper_version':importlib.metadata.version('piper-tts'),'onnxruntime_version':ort.__version__,'worker_peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            'scope':'Actual Piper Python resident whole-sentence synthesis; no PCM written or played','limitations':['Python PiperVoice.synthesize yields one whole sentence at a time; no native streaming decoder benchmark or first meaningful audible playback timing.',
                  'Two language voices loaded sequentially, no simultaneous resident voice memory measurement. Model files hashed before load, OS cache not cold.',
                  '10 benign synthetic texts per language, repeated; stochastic voice length may vary, no naturalness/intelligibility/quality claim or target hardware guarantee.',
                  'Waveform energy onset is location inside generated waveform, not wall-clock first audible output. No ASR/LLM/endpoint/interrupt integration.']}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--voices',type=Path,required=True);p.add_argument('--budget-report',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--repeats',type=int,default=3);p.add_argument('--threads',type=int,default=2);p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS);a=p.parse_args()
    if a.output.exists() or not 1<=a.repeats<=4 or not 1<=a.threads<=4:raise ValueError('Require new report and bounded options')
    if a.worker:
        r=worker(a.voices,a.budget_report,a.repeats,a.threads);a.output.write_text(json.dumps(r,indent=2,ensure_ascii=False,allow_nan=False)+'\n');return
    import psutil
    cmd=[sys.executable,'-m','benchmarks.voice_piper_probe','--voices',str(a.voices.resolve()),'--budget-report',str(a.budget_report.resolve()),'--output',str(a.output.resolve()),'--repeats',str(a.repeats),'--threads',str(a.threads),'--worker']
    cap=950*1024**2;peak=0;start=time.monotonic();proc=subprocess.Popen(cmd)
    try:
        ps=psutil.Process(proc.pid)
        while proc.poll() is None:
            try:rss=ps.memory_info().rss+sum(c.memory_info().rss for c in ps.children(recursive=True))
            except psutil.NoSuchProcess:break
            peak=max(peak,rss)
            if rss>cap or time.monotonic()-start>240:
                proc.kill();proc.wait();a.output.unlink(missing_ok=True);raise RuntimeError('Piper probe exceeded monitored memory/time cap')
            time.sleep(.025)
        if proc.wait()!=0:raise RuntimeError('Piper worker failed')
    finally:
        if proc.poll() is None:proc.kill();proc.wait()
    report=json.loads(a.output.read_text());report['monitor']={'rss_cap_bytes':cap,'peak_sampled_process_tree_rss_bytes':peak,'wall_seconds':time.monotonic()-start,'poll_interval_ms':25}
    if report['worker_peak_rss_bytes']>cap:a.output.unlink(missing_ok=True);raise RuntimeError('Piper worker peak exceeded cap')
    a.output.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+'\n')

if __name__=='__main__':main()
