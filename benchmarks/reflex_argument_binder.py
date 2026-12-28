"""Abstaining EN/RU finite grammar bound to four synthetic fixture schemas.

This is argument binding, not authorization, execution, or an intent model.
Only final single-user utterances in a fresh turn are eligible. Caller supplies
the upstream decision and candidate; an absent/incorrect candidate abstains.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import re
import time
from pathlib import Path
try:
    from .evaluate_relay import check_arguments, load_jsonl, validate_cases, _percentile
except ImportError:
    from evaluate_relay import check_arguments, load_jsonl, validate_cases, _percentile

HERE = Path(__file__).resolve().parent
SUPPORTED = ("open_app", "set_volume", "set_timer", "toggle_mute")
APP = {
    "calculator": ("calculator", "калькулятор"),
    "notepad": ("notepad", "text editor", "текстовый редактор", "блокнот"),
    "browser": ("browser", "browser window", "браузер", "окно браузера", "окно интернет-браузера"),
    "file_manager": ("file manager", "explorer", "файловый менеджер", "проводник"),
    "music_player": ("music player", "музыкальный плеер", "плеер музыки"),
    "calendar": ("calendar", "calendar app", "календарь", "приложение календаря"),
    "settings": ("settings", "settings app", "local settings panel", "настройки", "системную панель настроек"),
}
NUM = dict(zip("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(), range(20)))
NUM.update(zip("ноль один два три четыре пять шесть семь восемь девять десять одиннадцать двенадцать тринадцать четырнадцать пятнадцать шестнадцать семнадцать восемнадцать девятнадцать".split(), range(20)))
NUM.update({"одну":1,"одна":1,"две":2,"a":1,"an":1})
TENS=dict(zip("twenty thirty forty fifty sixty seventy eighty ninety".split(),range(20,100,10)))
TENS.update(zip("двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто".split(),range(20,100,10)))
UNITS={
    "hour":3600,"hours":3600,"час":3600,"часа":3600,"часов":3600,
    "minute":60,"minutes":60,"минута":60,"минуту":60,"минуты":60,"минут":60,
    "second":1,"seconds":1,"секунда":1,"секунду":1,"секунды":1,"секунд":1,
}
def number(value):
    value=value.strip()
    if re.fullmatch(r"[0-9]{1,5}",value):
        return int(value)
    parts=value.replace("-"," ").split()
    if len(parts)==1: return NUM.get(parts[0],TENS.get(parts[0]))
    if len(parts)==2 and parts[0] in TENS and 1 <= NUM.get(parts[1],-1) <= 9:
        # Do not accept mixed-language compounds.
        if parts[0].isascii()==parts[1].isascii():
            return TENS[parts[0]]+NUM[parts[1]]
    return None

def normalize(text):
    if not isinstance(text,str) or not 1<=len(text)<=280 or "\n" in text or "\r" in text:
        return None
    if any(ord(c)<32 or ord(c)==127 for c in text): return None
    text=re.sub(r" +"," ",text.casefold().replace("ё","е").strip())
    # Exactly one optional sentence terminator, not questions or multiple clauses.
    if text.endswith((".", "!")): text=text[:-1]
    text=re.sub(r"^please ","",text)
    text=re.sub(r",? (?:please|пожалуйста|for me)$","",text)
    return text

def _parse(tool,s):
    if tool=="open_app":
        m=re.fullmatch(r"(?:open|launch|run|bring up|show me) (?:the |my )?(.+)",s)
        if not m: m=re.fullmatch(r"(?:открой|запусти|включи|вызови|покажи) (.+)",s)
        if m:
            matches=[v for v,aliases in APP.items() if m[1] in aliases]
            if len(matches)==1:return {"app":matches[0]}
    elif tool=="set_volume":
        patterns=(
            r"(?:set (?:system )?volume(?: to)?|turn (?:the )?(?:sound|volume) (?:up |down )?to|dial system loudness to|volume at) (?:exactly |precisely )?(.+?)(?:\s*%| (?:percent|per cent))",
            r"(?:громкость(?: системы)? выставь|звук сделай|установи громкость|сделай громкость|поставь громкость|системную громкость на) (?:строго |точно )?(?:на )?(.+?)(?:\s*%| процент(?:а|ов)?)",
        )
        for pattern in patterns:
            m=re.fullmatch(pattern,s)
            if m:
                n=number(m[1])
                if n is not None:return {"percent":n}
        if s=="системную громкость на ноль":return {"percent":0}
    elif tool=="set_timer":
        patterns=(
            r"(?:set|start|create) (?:a |the )?(?:reminder )?(?:timer|countdown)(?: for| of| to)? (.+)",
            r"give me (?:a countdown of |a )(.+?)(?: countdown)?",
            r"change timer duration to (.+)",
            r"(?:заведи|запусти|поставь|установи) (?:обратный )?(?:отсчет|таймер)(?: на)? (.+)",
            r"измени длительность таймера на (.+)",
        )
        for pattern in patterns:
            m=re.fullmatch(pattern,s)
            if not m:continue
            rest=re.sub(r"(?<=\w)-(?=hours?\b|minutes?\b|seconds?\b)"," ",m[1])
            if rest.endswith(" countdown"): rest=rest[:-10]
            # Repeated units, reversed units, malformed and mixed clauses abstain.
            last=86400; total=0; count=0
            while rest:
                part=re.match(r"(.+?) ("+"|".join(sorted(UNITS,key=len,reverse=True))+r")\b(?: |$)",rest)
                if not part:break
                n=number(part[1]); unit=UNITS[part[2]]
                if n is None or n<=0 or unit>=last or (count and n>=60):break
                total+=n*unit; last=unit; count+=1
                rest=rest[part.end():]
            if not rest and count:return {"duration_seconds":total}
    elif tool=="toggle_mute":
        names={"microphone":"microphone","mic":"microphone","speaker":"speaker","speakers":"speaker","микрофон":"microphone","динамики":"speaker","динамиков":"speaker"}
        patterns=(
            (r"mute (?:the )?(.+)",True),(r"unmute (?:the )?(.+)",False),
            (r"switch (.+) mute on",True),(r"disable mute on (.+)",False),
            (r"замьюти (.+)",True),(r"сними отключение звука с (.+)",False),
        )
        for pattern,state in patterns:
            m=re.fullmatch(pattern,s)
            if m and m[1] in names:return {"target":names[m[1]],"muted":state}
    return None

def bind(case, upstream_decision, candidate_tool, spec):
    fallback={"bound":False,"route":"fallback","reason":"unsupported_or_ambiguous"}
    if upstream_decision!="TOOL" or candidate_tool not in SUPPORTED:
        return {**fallback,"reason":"no_supported_candidate"}
    conversation=case.get("conversation")
    if case.get("stage")!="final" or not isinstance(conversation,list) or len(conversation)!=1:
        return {**fallback,"reason":"requires_final_fresh_turn"}
    if not isinstance(conversation[0],dict) or conversation[0].get("role")!="user":
        return {**fallback,"reason":"requires_user"}
    s=normalize(conversation[0].get("content"))
    if s is None:return fallback
    args=_parse(candidate_tool,s)
    if args is None:return fallback
    valid,reason=check_arguments(args,spec["tools"][candidate_tool]["arguments"])
    if not valid:return {**fallback,"reason":reason}
    return {"bound":True,"route":"typed_candidate","tool":candidate_tool,"arguments":args}

def evaluate(cases,spec):
    rows=[]
    for case in cases:
        expected=case["expected"]
        # Deliberately pessimistic false-positive stress: give every case TOOL
        # and try all four candidate tools, irrespective of gold label.
        start=time.perf_counter_ns()
        candidates=[b for t in SUPPORTED if (b:=bind(case,"TOOL",t,spec))["bound"]]
        elapsed=(time.perf_counter_ns()-start)/1e3
        exact=len(candidates)==1 and expected["decision"]=="TOOL" and all(candidates[0].get(k)==expected.get(k) for k in ("tool","arguments"))
        eligible=expected["decision"]=="TOOL" and expected.get("tool") in SUPPORTED
        rows.append({"id":case["id"],"language":case["language"],"eligible":eligible,
                     "expected":expected,"candidates":candidates,"exact":exact,"latency_us":elapsed})
    def metrics(items):
        n=len(items); target=sum(r["eligible"] for r in items)
        emitted=sum(bool(r["candidates"]) for r in items); correct=sum(r["exact"] for r in items)
        return {"cases":n,"supported_gold_tool_cases":target,"emitted":emitted,"exact":correct,
                "invalid_or_false_candidates":emitted-correct,"coverage_pct":100*correct/target if target else None,
                "exact_precision_pct":100*correct/emitted if emitted else None}
    return {"scope":"Finite benchmark grammar only; stress test with TOOL always and all 4 candidates; no classifier or execution.",
            "supported":SUPPORTED,"metrics":metrics(rows),
            "by_language":{lang:metrics([r for r in rows if r["language"]==lang]) for lang in sorted({r["language"] for r in rows})},
            "latency_us":{"p50":_percentile([r["latency_us"] for r in rows],.5),"p95":_percentile([r["latency_us"] for r in rows],.95),
                          "note":"4 candidate grammar scans per case; excludes classifier/LLM/ASR/TTS"},
            "rows":rows}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cases",type=Path,required=True)
    ap.add_argument("--output",type=Path)
    args=ap.parse_args()
    spec=json.loads((HERE/"relay_tools.json").read_text())
    cases=load_jsonl(args.cases);validate_cases(cases,spec)
    report=evaluate(cases,spec)
    report["rules_sha256"]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report["fixture_sha256"]=hashlib.sha256(args.cases.read_bytes()).hexdigest()
    if args.output:args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="rows"},ensure_ascii=False,indent=2))
if __name__=="__main__":main()
