"""Compare local conditional/text-only tokenizers on fixed synthetic benchmarks."""
from __future__ import annotations
import argparse,json
from pathlib import Path

HERE=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",required=True);p.add_argument("--text-only",required=True);p.add_argument("--report",required=True,type=Path)
    a=p.parse_args()
    from transformers import AutoTokenizer
    src=AutoTokenizer.from_pretrained(a.source,local_files_only=True,trust_remote_code=False)
    dst=AutoTokenizer.from_pretrained(a.text_only,local_files_only=True,trust_remote_code=False)
    records=[]
    for name in ("relay_live_cases.jsonl","relay_independent_holdout_v2.jsonl"):
        rows=[json.loads(x) for x in (HERE/"benchmarks"/name).read_text().splitlines() if x.strip()]
        raw=template=0
        for row in rows:
            text=row["conversation"][-1]["content"]
            raw+=src(text,add_special_tokens=False).input_ids==dst(text,add_special_tokens=False).input_ids
            messages=[{"role":"user","content":text}]
            template+=src.apply_chat_template(messages,tokenize=True,add_generation_prompt=True)==dst.apply_chat_template(messages,tokenize=True,add_generation_prompt=True)
        records.append({"fixture":name,"cases":len(rows),"raw_id_matches":raw,"template_id_matches":template})
    report={"scope":"Supplemental exact tokenizer comparison, no model loaded; latest user utterance and single-user chat template prefix.",
            "source":"Pinned official conditional vs standalone text export","source_tokenizer_class":type(src).__name__,
            "text_tokenizer_class":type(dst).__name__,"fixtures":records,
            "limitations":["Across selected synthetic fixtures only, not arbitrary tokenizer compatibility. Standalone loader warning observed in actual run; no regex fix applied. Tokenizer sidecars byte-identical by export report."]}
    a.report.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(records),flush=True)
if __name__=="__main__":main()
