"""Monotonic voice pipeline event recorder and offline trace reducer.

No audio capture, service calls or simulated traces represented as measurements.
A real integration calls mark() at actual callback/device boundaries, with the
callback's generation epoch, and includes a separately aligned speech-end truth
for endpoint latency. Trace files contain timings/roles, not speech or transcripts.
"""
from __future__ import annotations
from dataclasses import dataclass,asdict
import argparse
import json
import math
from pathlib import Path
import threading
import time
import unicodedata
import re

EVENTS={'speech_start','speech_end_truth','asr_first_partial','endpoint_detected','asr_final','intent_committed',
        'lm_start','lm_first_token','lm_first_meaningful_text','tts_requested','tts_first_pcm','tts_pcm_chunk','playback_first_pcm','playback_pcm_chunk',
        'playback_end','interrupt_detected','cancel_dispatched','playback_stopped','turn_end'}
ROLES={'none','backchannel','answer','clarification','confirmation','tool_result'}
MEANINGFUL={'answer','clarification','confirmation','tool_result'}
PHASES={'cold','warm','unspecified'}
MODES={'observed_device','observed_component','simulated_replay'}
MAX_EVENTS=4096

@dataclass(frozen=True)
class Event:
    name:str
    ns:int
    epoch:int
    role:str='none'
    stale:bool=False

class Recorder:
    def __init__(self,turn_id:str,condition:str,phase:str,mode:str,clock=time.monotonic_ns):
        if (not isinstance(turn_id,str) or not turn_id or len(turn_id)>128 or not isinstance(condition,str) or not condition or len(condition)>128
                or phase not in PHASES or mode not in MODES):raise ValueError('Invalid trace labels')
        self.turn_id=turn_id;self.condition=condition;self.phase=phase;self.mode=mode
        self._clock=clock;self._epoch=0;self._events=[];self._lock=threading.RLock()
        self._origin=clock()
    @property
    def epoch(self):
        with self._lock:return self._epoch
    def mark(self,name,*,epoch=None,role='none',ns=None):
        """Record observed callback timestamp (same monotonic clock domain).

        Callbacks that carry an old generation are retained as stale; reducers
        exclude them from valid success metrics and flag stale audio delivery.
        The recorder does not stop playback itself.
        """
        with self._lock:
            if name not in EVENTS or role not in ROLES or len(self._events)>=MAX_EVENTS:raise ValueError('Invalid event or trace cap reached')
            if name=='interrupt_detected':raise ValueError('Call interrupt() to atomically advance generation')
            e=self._epoch if epoch is None else epoch
            t=(self._clock() if ns is None else ns)-self._origin
            if type(e) is not int or e<0 or e>self._epoch or type(t) is not int or t<0 or (self._events and t<self._events[-1].ns):raise ValueError('Invalid or nonmonotonic callback timestamp/epoch')
            self._events.append(Event(name,t,e,role,e!=self._epoch));return self._events[-1]
    def interrupt(self,ns=None):
        with self._lock:
            if len(self._events)>=MAX_EVENTS:raise ValueError('Trace cap reached')
            t=(self._clock() if ns is None else ns)-self._origin
            if type(t) is not int or t<0 or (self._events and t<self._events[-1].ns):raise ValueError('Nonmonotonic interrupt')
            self._epoch+=1;self._events.append(Event('interrupt_detected',t,self._epoch));return self._epoch
    def snapshot(self):
        with self._lock:return {'schema_version':1,'turn_id':self.turn_id,'condition':self.condition,'phase':self.phase,'mode':self.mode,'events':[asdict(e) for e in self._events]}


def validate_trace(trace):
    if not isinstance(trace,dict) or trace.get('schema_version')!=1 or not isinstance(trace.get('events'),list):raise ValueError('Invalid trace schema')
    for key in ('turn_id','condition'):
        x=trace.get(key)
        if not isinstance(x,str) or not x or len(x)>128:raise ValueError('Invalid trace labels')
    if trace.get('phase') not in PHASES or trace.get('mode') not in MODES or len(trace['events'])>MAX_EVENTS:raise ValueError('Invalid trace labels/cap')
    previous=-1;current=0;events=[]
    for raw in trace['events']:
        if not isinstance(raw,dict) or set(raw)!={'name','ns','epoch','role','stale'}:raise ValueError('Invalid trace event fields')
        e=Event(**raw)
        if (e.name not in EVENTS or e.role not in ROLES or type(e.ns) is not int or e.ns<0 or e.ns<previous
                or type(e.epoch) is not int or e.epoch<0 or type(e.stale) is not bool):raise ValueError('Invalid event time/type')
        if e.name=='interrupt_detected':
            if e.epoch!=current+1 or e.stale or e.role!='none':raise ValueError('Invalid interruption epoch')
            current=e.epoch
        elif e.epoch>current or e.stale!=(e.epoch!=current):raise ValueError('Invalid stale callback status')
        previous=e.ns;events.append(e)
    return events


def reduce_trace(trace):
    events=validate_trace(trace);primary=[e for e in events if e.epoch==0 and not e.stale]
    def get(names,roles=None,source=primary):
        return next((e.ns for e in source if e.name in names and (roles is None or e.role in roles)),None)
    def interval(start,end,*,allow_negative=False):
        if start is None or end is None:return None
        value=(end-start)/1e6
        return value if value>=0 or allow_negative else None
    t=lambda name:get({name})
    meaningful=lambda name:get({name},MEANINGFUL)
    backchannel=lambda name:get({name},{'backchannel'})
    truth=t('speech_end_truth'); endpoint=t('endpoint_detected')
    metrics={
        'speech_start_to_first_partial_ms':interval(t('speech_start'),t('asr_first_partial')),
        'endpoint_lag_ms':interval(truth,endpoint,allow_negative=True),
        'speech_end_to_asr_final_ms':interval(truth,t('asr_final'),allow_negative=True),
        'endpoint_to_asr_final_ms':interval(endpoint,t('asr_final'),allow_negative=True),
        'asr_final_to_commit_ms':interval(t('asr_final'),t('intent_committed')),
        'lm_start_to_first_token_ms':interval(t('lm_start'),t('lm_first_token')),
        'lm_start_to_meaningful_text_ms':interval(t('lm_start'),t('lm_first_meaningful_text')),
        'tts_request_to_first_meaningful_pcm_ms':interval(meaningful('tts_requested'),meaningful('tts_first_pcm')),
        'speech_end_to_first_meaningful_pcm_ready_ms':interval(truth,meaningful('tts_first_pcm')),
        'speech_end_to_first_meaningful_playback_ms':interval(truth,meaningful('playback_first_pcm')),
        'speech_end_to_backchannel_playback_ms':interval(truth,backchannel('playback_first_pcm'),allow_negative=True),
        'meaningful_pcm_ready_to_device_playback_ms':interval(meaningful('tts_first_pcm'),meaningful('playback_first_pcm')),
        'speech_end_to_turn_end_ms':interval(truth,t('turn_end')),
    }
    # Never conflate component callbacks or replayed events with actual device output.
    if trace['mode']=='observed_component':
        for k in ('speech_end_to_first_meaningful_playback_ms','speech_end_to_backchannel_playback_ms','meaningful_pcm_ready_to_device_playback_ms'):
            metrics[k]=None
    interruptions=[]
    for e in events:
        if e.name!='interrupt_detected':continue
        valid=[x for x in events if x.epoch==e.epoch and not x.stale and x.ns>=e.ns]
        stop=get({'playback_stopped'},source=valid);cancel=get({'cancel_dispatched'},source=valid)
        interruptions.append({'epoch':e.epoch,'detect_to_cancel_ms':interval(e.ns,cancel),
                              'detect_to_playback_stopped_ms':interval(e.ns,stop) if trace['mode']!='observed_component' else None})
    stale_pcm=sum(e.stale and e.name in ('tts_first_pcm','tts_pcm_chunk','playback_first_pcm','playback_pcm_chunk') for e in events)
    stale_playback=sum(e.stale and e.name in ('playback_first_pcm','playback_pcm_chunk') for e in events)
    return {**{k:trace[k] for k in ('turn_id','condition','phase','mode')},'metrics':metrics,
            'interruptions':interruptions,'stale_pcm_events':stale_pcm,'stale_playback_events':stale_playback,
            'interrupted':bool(interruptions),'completed':not interruptions and any(e.name=='turn_end' and not e.stale for e in primary),
            'terminated':any(e.name=='turn_end' and not e.stale for e in events)}


def percentile(values,p):
    if not values:return None
    x=sorted(values);pos=(len(x)-1)*p;lo=math.floor(pos);hi=math.ceil(pos)
    return x[lo]+(x[hi]-x[lo])*(pos-lo)


def aggregate(traces):
    """Condition, phase and provenance are mandatory grouping dimensions."""
    grouped={}
    for tr in traces:
        row=reduce_trace(tr);key=(row['condition'],row['phase'],row['mode']);grouped.setdefault(key,[]).append(row)
    reports=[]
    for (condition,phase,mode),rows in sorted(grouped.items()):
        metrics={}
        for key in rows[0]['metrics']:
            vals=[r['metrics'][key] for r in rows if r['metrics'][key] is not None]
            metrics[key]={'n':len(vals),'missing':len(rows)-len(vals),'p50_ms':percentile(vals,.5),'p95_ms':percentile(vals,.95)}
        ints=[i for r in rows for i in r['interruptions']]
        im={}
        for key in ('detect_to_cancel_ms','detect_to_playback_stopped_ms'):
            vals=[i[key] for i in ints if i[key] is not None];im[key]={'n':len(vals),'missing':len(ints)-len(vals),'p50_ms':percentile(vals,.5),'p95_ms':percentile(vals,.95)}
        reports.append({'condition':condition,'phase':phase,'mode':mode,'turn_count':len(rows),'completed':sum(r['completed'] for r in rows),
                        'interrupted':sum(r['interrupted'] for r in rows),'terminated':sum(r['terminated'] for r in rows),'stale_pcm_events':sum(r['stale_pcm_events'] for r in rows),
                        'stale_playback_events':sum(r['stale_playback_events'] for r in rows),'metrics':metrics,'interruptions':im})
    return {'groups':reports,'percentile_method':'linear interpolation, sample count shown; p95 unstable with few samples'}


def words(text):
    return re.findall(r'[^\W_]+',unicodedata.normalize('NFKC',text).casefold(),flags=re.UNICODE)


def word_errors(reference,hypothesis):
    """Unicode normalized, punctuation-insensitive WER; no language-specific digit expansion."""
    a=words(reference);b=words(hypothesis)
    if not a:raise ValueError('WER reference must contain at least one word')
    row=list(range(len(b)+1))
    for i,ref in enumerate(a,1):
        nxt=[i]
        for j,hyp in enumerate(b,1):nxt.append(min(nxt[-1]+1,row[j]+1,row[j-1]+(ref!=hyp)))
        row=nxt
    return {'word_errors':row[-1],'reference_words':len(a),'wer':row[-1]/len(a)}


def quality_report(cases):
    """Cases contain benign reference/hypothesis strings and canonical slot dicts.
    Reports micro WER and exact canonical slot accuracy, with extra/missing slots
    counted incorrect. Caller performs language-specific semantic normalization.
    """
    groups={}
    for c in cases:
        lang=c['language'];g=groups.setdefault(lang,{'word_errors':0,'reference_words':0,'correct_slots':0,'slots':0,'exact_slot_cases':0,'cases':0})
        w=word_errors(c['reference'],c['hypothesis']);r=c['reference_slots'];h=c['hypothesis_slots'];keys=set(r)|set(h)
        g['word_errors']+=w['word_errors'];g['reference_words']+=w['reference_words'];g['correct_slots']+=sum(k in r and k in h and r[k]==h[k] for k in keys);g['slots']+=len(keys);g['exact_slot_cases']+=r==h;g['cases']+=1
    for g in groups.values():
        g['wer']=g['word_errors']/g['reference_words'];g['slot_accuracy']=g['correct_slots']/g['slots'] if g['slots'] else None;g['exact_slot_case_accuracy']=g['exact_slot_cases']/g['cases']
    return groups


def read_jsonl(path):
    with Path(path).open('r',encoding='utf-8') as f:
        for line in f:
            if len(line)>2_000_000:raise ValueError('Trace line exceeds cap')
            if line.strip():yield json.loads(line)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('traces',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    report=aggregate(read_jsonl(a.traces));a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
