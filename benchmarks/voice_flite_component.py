"""Optional offline English Flite component benchmark; no downloads or audio retained.

System libflite and FFmpeg already installed. Whole-utterance synthesis, NOT
true token/audio streaming. Measures cold subprocess pipe and warm libflite API
separately. No target-hardware or RU voice quality claims.
"""
from __future__ import annotations
import argparse
import ctypes
import ctypes.util
import json
import os
from pathlib import Path
import platform
import shutil
import select
import subprocess
import tempfile
import time
import wave
import numpy as np
from benchmarks.voice_latency import percentile

TEXTS=[
 'Your workspace is ready.',
 'The report has been saved.',
 'Please confirm the folder name.',
 'I found three matching files.',
 'The current task has been paused.',
 'I can help you review the settings.',
 'Your notes are open in the editor.',
 'The previous action is still pending confirmation.',
 'The test finished successfully and the results are ready to review.',
 'Please check the summary before we continue with the next task.',
]


def significant_audio_offset(pcm,rate):
    """Acoustic energy proxy only: first 10ms window exceeding -40 dBFS RMS."""
    a=np.frombuffer(pcm,dtype='<i2').astype(np.float64)/32768
    window=max(1,rate//100)
    for start in range(0,len(a)-window+1,window):
        if float(np.sqrt(np.mean(a[start:start+window]**2)))>=.01:return 1000*start/rate
    return None


def summarize(rows,keys):
    return {k:{'n':sum(r.get(k) is not None for r in rows),'p50':percentile([r[k] for r in rows if r.get(k) is not None],.5),
               'p95':percentile([r[k] for r in rows if r.get(k) is not None],.95)} for k in keys}


def ffmpeg_once(text):
    if text not in TEXTS:raise ValueError('Only bundled harmless benchmark utterances')
    args=['ffmpeg','-nostdin','-v','error','-f','lavfi','-i',f'flite=text={text}:voice=slt',
          '-ac','1','-ar','16000','-f','s16le','pipe:1']
    start=time.perf_counter_ns()
    with subprocess.Popen(args,stdout=subprocess.PIPE,stderr=subprocess.PIPE) as p:
        try:
            if not select.select([p.stdout],[],[],20)[0]:raise TimeoutError("Flite first-PCM timeout")
            first=p.stdout.read(2); first_ready=time.perf_counter_ns()
            rest,err=p.communicate(timeout=20);end=time.perf_counter_ns()
        except (TimeoutError,subprocess.TimeoutExpired):
            p.kill();p.communicate();raise RuntimeError("Local Flite benchmark subprocess timed out")
        if p.returncode or len(first)!=2:raise RuntimeError('Local FFmpeg/Flite failed: '+err.decode(errors='replace')[:300])
    pcm=first+rest;rate=16000;duration=len(pcm)/2/rate*1000
    total=(end-start)/1e6
    return {'first_pcm_pipe_ms':(first_ready-start)/1e6,'whole_waveform_pipe_ms':total,'audio_duration_ms':duration,
            'waveform_rtf':total/duration,'acoustic_onset_in_waveform_ms':significant_audio_offset(pcm,rate)}


class ResidentFlite:
    def __init__(self):
        start=time.perf_counter_ns();f=ctypes.CDLL('libflite.so.1',mode=ctypes.RTLD_GLOBAL);v=ctypes.CDLL('libflite_cmu_us_slt.so.1')
        f.flite_init.argtypes=[];f.flite_init.restype=ctypes.c_int
        if f.flite_init()!=0:raise RuntimeError('Flite initialization failed')
        v.register_cmu_us_slt.argtypes=[ctypes.c_char_p];v.register_cmu_us_slt.restype=ctypes.c_void_p
        self.voice=v.register_cmu_us_slt(None)
        if not self.voice:raise RuntimeError('Flite voice registration failed')
        self.f=f;self.libvoice=v
        f.flite_text_to_wave.argtypes=[ctypes.c_char_p,ctypes.c_void_p];f.flite_text_to_wave.restype=ctypes.c_void_p
        f.cst_wave_save_riff.argtypes=[ctypes.c_void_p,ctypes.c_char_p];f.cst_wave_save_riff.restype=ctypes.c_int
        f.delete_wave.argtypes=[ctypes.c_void_p];f.delete_wave.restype=None
        self.init_ms=(time.perf_counter_ns()-start)/1e6
    def synthesize(self,text):
        if text not in TEXTS:raise ValueError('Only bundled harmless benchmark utterances')
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'wave.wav';start=time.perf_counter_ns();ptr=self.f.flite_text_to_wave(text.encode('ascii'),self.voice);ready=time.perf_counter_ns()
            if not ptr:raise RuntimeError('Flite synthesis failed')
            try:
                if self.f.cst_wave_save_riff(ptr,os.fsencode(path))!=0:raise RuntimeError('Flite waveform serialization failed')
                with wave.open(str(path),'rb') as w:
                    rate=w.getframerate();channels=w.getnchannels();sample_width=w.getsampwidth();pcm=w.readframes(w.getnframes())
                if channels!=1 or sample_width!=2:raise RuntimeError('Unexpected Flite PCM format')
                end=time.perf_counter_ns()
            finally:self.f.delete_wave(ptr)
        duration=len(pcm)/2/rate*1000;total=(end-start)/1e6
        return {'whole_waveform_ready_ms':(ready-start)/1e6,'whole_waveform_materialized_ms':total,
                'audio_duration_ms':duration,'waveform_rtf':total/duration,'acoustic_onset_in_waveform_ms':significant_audio_offset(pcm,rate)}
    def close(self):
        if self.voice:
            self.libvoice.unregister_cmu_us_slt.argtypes=[ctypes.c_void_p];self.libvoice.unregister_cmu_us_slt.restype=None
            self.libvoice.unregister_cmu_us_slt(self.voice);self.voice=None


def benchmark(repeats=3):
    if not 1<=repeats<=10:raise ValueError('Repeats must be 1–10')
    if not shutil.which('ffmpeg') or not ctypes.util.find_library('flite') or not ctypes.util.find_library('flite_cmu_us_slt'):
        raise RuntimeError('Optional local Flite/FFmpeg components unavailable')
    cold=[];warm=[]
    # A process is cold per invocation, but operating-system library caches may be warm.
    for rep in range(repeats):
        for i,t in enumerate(TEXTS):cold.append({'utterance_id':i,'repeat':rep,**ffmpeg_once(t)})
    resident=ResidentFlite()
    try:
        first=resident.synthesize(TEXTS[0])  # distinct first-call sample, excluded from warm distribution
        for rep in range(repeats):
            for i,t in enumerate(TEXTS):warm.append({'utterance_id':i,'repeat':rep,**resident.synthesize(t)})
        init=resident.init_ms
    finally:resident.close()
    return {'component':'Flite CMU US English SLT, offline whole-waveform synthesis','language':'en-US','pcm':'mono 16-bit PCM (16kHz on tested system)',
        'platform':platform.machine(),'python':platform.python_version(),'ffmpeg_version':subprocess.check_output(['ffmpeg','-version'],text=True).splitlines()[0],
        'repeats':repeats,'utterances':TEXTS,'cold_subprocess':{'definition':'Fresh FFmpeg process per utterance; OS page cache not flushed; first PCM byte pair over pipe is not audible device playback','samples':cold,
            'summary':summarize(cold,['first_pcm_pipe_ms','whole_waveform_pipe_ms','audio_duration_ms','waveform_rtf','acoustic_onset_in_waveform_ms'])},
        'resident':{'definition':'One initialized in-process voice, full waveform generated before readout; one first call excluded from warm samples','init_ms':init,'first_call':first,'warm_samples':warm,
            'summary':summarize(warm,['whole_waveform_ready_ms','whole_waveform_materialized_ms','audio_duration_ms','waveform_rtf','acoustic_onset_in_waveform_ms'])},
        'limits':['No live microphone, ASR, LLM, endpoint detection, device playback or cancellation measured.',
                  'Offline utterance generation and pipe chunks are not true streaming synthesis.',
                  'FFmpeg and direct library frontends produced different waveform lengths/onsets for the same texts; comparison is indicative, not strictly identical waveform work.',
                  'English only; installed local voice is not suitable for Russian evaluation.',
                  'Acoustic onset is waveform RMS threshold, not a semantic or audible latency measurement.',
                  'No ASR acoustic/language assets found under system /usr/share/pocketsphinx; WER not measured.',
                  'Local cloud CPU only; no claim about target hardware performance or naturalness.']}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--repeats',type=int,default=3);a=p.parse_args()
    r=benchmark(a.repeats);a.output.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n');print(json.dumps({k:r[k]['summary'] for k in ('cold_subprocess','resident')},indent=2))
