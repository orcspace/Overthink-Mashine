"""Combine exact serialized component counts into a conservative whole-stack ledger.

The compact width variant is explicitly hypothetical; this is not an assertion
that all components run together or a quality/latency/VRAM benchmark.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
from overthink import modelio


def ledger(text_full:int,text_compact:int,dedup:int,asr:int,vad:int,tts:int,head_reserve=2000000):
    components={"ASR_serialized_elements":asr,"VAD_serialized_elements":vad,"two_TTS_serialized_elements":tts,
                "extra_head_and_other_model_reserve":head_reserve}
    audio=asr+vad+tts
    variants={}
    for name,params,status in (("qwen35_full_text",text_full,"actual verified text-only export"),
        ("qwen35_C3072",text_compact,"hypothetical compact width; not quality validated"),
        ("qwen3_tied_dedup",dedup,"actual verified alias-only export; native quality separate")):
        total=params+audio
        variants[name]={"text_elements":params,"audio_elements":audio,"actual_or_hypothetical":status,
                        "total_before_reserve":total,"headroom_before_reserve":1000000000-total,
                        "total_with_reserve":total+head_reserve,"headroom_with_reserve":1000000000-total-head_reserve}
    return {"scope":"Conservative deployed serialized tensor element count (includes constants/buffers, not just trainable weights). Both TTS models counted even if one resident at a time; no vision/MTP. Reserve is engineering allowance, not actual trained count. No quality/latency/VRAM or end-to-end integration claim.",
            "components":components,"variants":variants}


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("gigaam_dir",type=Path);ap.add_argument("--output",type=Path)
    args=ap.parse_args()
    a,_=modelio._safetensors(args.gigaam_dir/"model.safetensors")
    v,_=modelio._safetensors(args.gigaam_dir/"vad.safetensors")
    manifest=json.loads((args.gigaam_dir/"asset_manifest.json").read_text())
    tts=json.loads(Path("benchmarks/reports/voice_piper_budget.json").read_text())
    text=json.loads(Path("experiments/text_only_export_report.json").read_text())
    dedup=json.loads(Path("experiments/qwen3_tied_alias_export_report.json").read_text())
    # Report names implement the pinned experimental protocol; reject mismatches.
    if manifest["revision"]!="9fe3ebf50c9e0cce5eed60d546938632238b6a96":
        raise ValueError("Unexpected ASR manifest revision")
    if (text["text_parameters"]!=752393024 or not text["all_kept_payloads_byte_exact"]
        or not text["source_unchanged"] or dedup["derivative_stored_elements"]!=596049920
        or not dedup["source_unchanged"] or not dedup["config_tie_word_embeddings"]):
        raise ValueError("Unexpected or unverified pinned text export")
    tts_total=sum(voice["inventory"]["all_serialized_tensor_elements"] for voice in tts["voices"])
    if tts_total!=tts["both_serialized_tensor_elements"]:
        raise ValueError("Piper inventory mismatch")
    r=ledger(text["text_parameters"],text["text_parameters"]-22*3*1024*(3584-3072),dedup["derivative_stored_elements"],
             sum(t["params"] for t in a),sum(t["params"] for t in v),tts_total)
    r["sources"]={"gigaam_revision":manifest["revision"],"gigaam_weight_sha256":manifest["files"]["model.safetensors"]["sha256"],
                  "vad_sha256":manifest["files"]["vad.safetensors"]["sha256"],"piper_revision":tts["revision"],
                  "qwen35_text_only":"experiments/text_only_export_report.json",
                  "qwen3_dedup":"experiments/qwen3_tied_alias_export_report.json"}
    output=json.dumps(r,indent=2)+"\n"
    if args.output:
        if args.output.exists():raise FileExistsError(args.output)
        args.output.write_text(output)
    print(output)
if __name__=="__main__":main()
