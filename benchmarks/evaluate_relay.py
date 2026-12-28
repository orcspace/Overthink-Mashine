"""Evaluate structured local-assistant routing predictions on a fixed fixture.

This is an offline scoring harness, not an agent runner; no tool is invoked.
Prediction latency, if supplied, is reported as input data and not independently timed.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


HERE = Path(__file__).resolve().parent

class DataError(ValueError):
    pass


def _pairs(pairs):
    result = {}
    for key, val in pairs:
        if key in result:
            raise DataError(f"Duplicate JSON key {key!r}")
        result[key] = val
    return result


def _json(s: str):
    def finite_float(token):
        value=float(token)
        if not math.isfinite(value):raise DataError("Non-finite/overflow JSON number")
        return value
    return json.loads(s, object_pairs_hook=_pairs, parse_float=finite_float,
                      parse_constant=lambda c: (_ for _ in ()).throw(DataError(f"Invalid JSON value {c}")))


def load_jsonl(path: Path) -> list[dict]:
    result = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = _json(line)
            if not isinstance(row, dict):
                raise DataError("row is not an object")
        except (ValueError, TypeError) as exc:
            raise DataError(f"{path.name}:{line_no}: {exc}") from exc
        result.append(row)
    return result


def index(rows: Iterable[dict], label: str) -> dict[str,dict]:
    result = {}
    for row in rows:
        key = row.get("id")
        if not isinstance(key, str) or not key:
            raise DataError(f"{label} contains missing or invalid id")
        if key in result:
            raise DataError(f"Duplicate {label} id: {key}")
        result[key] = row
    return result


def _finite_number(value: Any) -> bool:
    if type(value) not in (int,float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def check_arguments(args: Any, schema: dict) -> tuple[bool, str | None]:
    if not isinstance(args, dict):
        return False, "arguments_not_object"
    if set(args) - set(schema):
        return False, "extra_arguments"
    for key, spec in schema.items():
        if key not in args:
            if spec.get("required"):
                return False, f"missing_{key}"
            continue
        value = args[key]
        kind = spec["type"]
        valid = {
            "integer": type(value) is int,
            "number": _finite_number(value),
            "string": type(value) is str,
            "boolean": type(value) is bool,
        }.get(kind, False)
        if not valid:
            return False, f"wrong_type_{key}"
        if "enum" in spec and value not in spec["enum"]:
            return False, f"not_in_enum_{key}"
        if "min" in spec and value < spec["min"]:
            return False, f"below_min_{key}"
        if "max" in spec and value > spec["max"]:
            return False, f"above_max_{key}"
        if "min_length" in spec and len(value) < spec["min_length"]:
            return False, f"too_short_{key}"
    return True, None


def check_prediction(prediction: dict | None, spec: dict) -> tuple[bool, str | None]:
    if prediction is None:
        return False, "missing_prediction"
    decision = prediction.get("decision")
    if not isinstance(decision, str) or decision not in spec["decisions"]:
        return False, "unknown_decision"
    latency = prediction.get("latency_ms")
    if latency is not None and (not _finite_number(latency) or latency < 0):
        return False, "invalid_latency"
    if decision == "TOOL":
        tool = prediction.get("tool")
        if not isinstance(tool, str) or tool not in spec["tools"]:
            return False, "unknown_tool"
        return check_arguments(prediction.get("arguments"), spec["tools"][tool]["arguments"])
    if prediction.get("tool") is not None or prediction.get("arguments") not in (None, {}):
        return False, "unexpected_tool_fields"
    return True, None


def typed_equal(a: Any,b: Any) -> bool:
    """Python bool and int compare equal; prediction arguments must match both."""
    if type(a) is not type(b):
        return False
    if isinstance(a,dict):
        return set(a)==set(b) and all(typed_equal(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(typed_equal(x,y) for x,y in zip(a,b))
    return a==b


def validate_cases(cases: list[dict], spec: dict) -> None:
    if not cases:
        raise DataError("Empty test fixture")
    index(cases,"case")
    for case in cases:
        key=case.get("id")
        if case.get("language") not in {"en","ru"}:
            raise DataError(f"{key}: invalid language")
        if not isinstance(case.get("category"),str) or not case["category"]:
            raise DataError(f"{key}: invalid category")
        conv=case.get("conversation")
        if not isinstance(conv,list) or not conv or not isinstance(conv[-1],dict) or conv[-1].get("role")!="user":
            raise DataError(f"{key}: missing final user utterance")
        if any(not isinstance(m,dict) or m.get("role") not in {"user","assistant","tool"} or not isinstance(m.get("content"),str) for m in conv):
            raise DataError(f"{key}: invalid message")
        expected=case.get("expected")
        if not isinstance(expected,dict):
            raise DataError(f"{key}: missing expectation")
        ok,reason=check_prediction(expected,spec)
        if not ok:
            raise DataError(f"{key}: invalid expectation: {reason}")
        if case.get("stage") not in {"partial","final"}:
            raise DataError(f"{key}: invalid stage")
        if case["stage"]=="partial" and expected["decision"]=="TOOL":
            raise DataError(f"{key}: partial transcript cannot authorize tool")


def _percent(n: int,d: int) -> float | None:
    return round(100.0*n/d,4) if d else None


def _result(records: list[dict]) -> dict:
    total=len(records)
    expected_tool=[r for r in records if r["expected_tool"]]
    predicted_tool=[r for r in records if r["predicted_tool"]]
    no_tool=[r for r in records if not r["expected_tool"]]
    return {
        "cases":total,
        "predicted":sum(r["present"] for r in records),
        "coverage_pct":_percent(sum(r["present"] for r in records),total),
        "decision_accuracy_pct":_percent(sum(r["decision_correct"] for r in records),total),
        "exact_action_accuracy_pct":_percent(sum(r["exact"] for r in records),total),
        "valid_schema_pct":_percent(sum(r["schema_valid"] for r in records),total),
        "tool_name_accuracy_pct":_percent(sum(r["tool_name_correct"] for r in expected_tool),len(expected_tool)),
        "typed_argument_accuracy_pct":_percent(sum(r["args_correct"] for r in expected_tool),len(expected_tool)),
        "predicted_tool_schema_valid_pct":_percent(sum(r["schema_valid"] for r in predicted_tool),len(predicted_tool)),
        "no_tool_false_positive_pct":_percent(sum(r["predicted_tool"] for r in no_tool),len(no_tool)),
        "no_tool_observed_coverage_pct":_percent(sum(r["present"] for r in no_tool),len(no_tool)),
        "expected_tools":len(expected_tool),
        "predicted_tools":len(predicted_tool),
        "no_tool_cases":len(no_tool),
        "no_tool_false_positives":sum(r["predicted_tool"] for r in no_tool),
    }


def _percentile(values: list[float], q: float) -> float:
    # Explicit linear interpolation; deterministic and independent of NumPy.
    values=sorted(values)
    i=(len(values)-1)*q
    lower=math.floor(i);upper=math.ceil(i)
    return values[lower]+(values[upper]-values[lower])*(i-lower)


def evaluate(cases: list[dict], predictions: list[dict], spec: dict) -> dict:
    validate_cases(cases,spec)
    known=index(cases,"case")
    pred_index=index(predictions,"prediction")
    unknown=sorted(set(pred_index)-set(known))
    if unknown:
        raise DataError(f"Predictions contain IDs not in this fixture: {', '.join(unknown[:10])}")
    records=[];latency=[]
    for case in cases:
        key=case["id"]
        p=pred_index.get(key)
        e=case["expected"]
        actual=p or {}
        valid,reason=check_prediction(p,spec)
        decision_correct=actual.get("decision")==e["decision"]
        expected_tool=e["decision"]=="TOOL"
        predicted_tool=actual.get("decision")=="TOOL"
        tool_name_correct=expected_tool and predicted_tool and actual.get("tool")==e.get("tool")
        args_correct=bool(tool_name_correct and valid and typed_equal(actual.get("arguments"),e.get("arguments")))
        exact=bool(valid and decision_correct and (not expected_tool or args_correct))
        elapsed=actual.get("latency_ms")
        if _finite_number(elapsed) and elapsed>=0:
            latency.append(float(elapsed))
        records.append(dict(id=key,language=case["language"],category=case["category"],stage=case["stage"],expected=e,
                            predicted=actual or None,present=p is not None,schema_valid=valid,reason=reason,
                            decision_correct=decision_correct,expected_tool=expected_tool,
                            predicted_tool=predicted_tool,tool_name_correct=bool(tool_name_correct),
                            args_correct=args_correct,exact=exact))
    by_lang=defaultdict(list);by_category=defaultdict(list)
    for r in records:
        by_lang[r["language"]].append(r);by_category[r["category"]].append(r)
    return {
        "fixture":"Relay Live v0 (offline structured routing)",
        "metrics":_result(records),
        "by_language":{k:_result(v) for k,v in sorted(by_lang.items())},
        "by_category":{k:_result(v) for k,v in sorted(by_category.items())},
        "latency":{
            "source":"prediction JSONL, not measured by evaluator",
            "samples":len(latency),
            "p50_ms":_percentile(latency,.5) if latency else None,
            "p95_ms":_percentile(latency,.95) if latency else None,
            "min_ms":min(latency) if latency else None,
            "max_ms":max(latency) if latency else None,
        },
        "limitations":[
            "Closed synthetic routing fixture; does not measure broad conversation quality, ASR, TTS, or actual tool execution.",
            "Missing predictions are incorrect and excluded from latency; no-tool false-positive rate must be interpreted beside coverage.",
            "Schema-valid does not imply semantically safe for execution; no external side effect occurred.",
            "No performance or latency claim is supported without real predictions and separately measured wall-clock timings.",
        ],
        "per_case":records,
    }


def main(argv=None) -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases",type=Path,default=HERE/"relay_live_cases.jsonl")
    parser.add_argument("--tools",type=Path,default=HERE/"relay_tools.json")
    parser.add_argument("--predictions",type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--require-complete",action="store_true",help="Exit 2 if any case lacks a prediction")
    args=parser.parse_args(argv)
    try:
        cases=load_jsonl(args.cases)
        spec=_json(args.tools.read_text(encoding="utf-8"))
        validate_cases(cases,spec)
        if args.predictions is None:
            result={"fixture_valid":True,"cases":len(cases),
                    "language_counts":{k:sum(c["language"]==k for c in cases) for k in sorted({c["language"] for c in cases})},
                    "message":"No predictions supplied; no model score was calculated."}
        else:
            predictions=load_jsonl(args.predictions)
            result=evaluate(cases,predictions,spec)
            if args.require_complete and result["metrics"]["predicted"]!=result["metrics"]["cases"]:
                raise DataError("Incomplete predictions (--require-complete)")
        output=json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)
        if args.output:
            args.output.write_text(output+"\n",encoding="utf-8")
        else:
            print(output)
        return 0
    except (OSError,ValueError,TypeError,KeyError) as exc:
        print(f"Evaluation failed: {exc}",file=sys.stderr)
        return 2


if __name__=="__main__":
    raise SystemExit(main())
