"""Post-freeze audit of synthetic SFT blind48 and learned-slot V5 stored rows.

No model inference, training, calibration, classifier refit or gate changes.
Hashes and arithmetic only; expected labels used exclusively for scoring.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from evaluate_relay import load_jsonl,evaluate,typed_equal
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def load(p):return json.loads(Path(p).read_text())


def audit_sft():
    r=load(ROOT/'experiments'/'qwen35_output_adapter_sft_report.json');b=r['independent_blind48'];spec=load(HERE/'relay_tools.json')
    fixture=HERE/'output_adapter_blind_v4.jsonl';cases=load_jsonl(fixture);pred_path=HERE/'reports'/'qwen35_output_adapter_blind48_predictions.jsonl';rows=load_jsonl(pred_path);ids=[c['id'] for c in cases]
    dense=evaluate(cases,[x['dense'] for x in rows],spec);adapter=evaluate(cases,[x['adapter'] for x in rows],spec)
    a={x['id']:x for x in dense['per_case']};z={x['id']:x for x in adapter['per_case']}
    pair={'both_exact':sum(a[i]['exact'] and z[i]['exact'] for i in ids),'dense_only_exact':sum(a[i]['exact'] and not z[i]['exact'] for i in ids),'adapter_only_exact':sum(not a[i]['exact'] and z[i]['exact'] for i in ids),'neither_exact':sum(not a[i]['exact'] and not z[i]['exact'] for i in ids),'paired_cases':len(ids)}
    non=[c['id'] for c in cases if c['expected']['decision']!='TOOL']
    pn={'both_proposed_tool':sum(a[i]['predicted_tool'] and z[i]['predicted_tool'] for i in non),'dense_only_proposed_tool':sum(a[i]['predicted_tool'] and not z[i]['predicted_tool'] for i in non),'adapter_only_proposed_tool':sum(not a[i]['predicted_tool'] and z[i]['predicted_tool'] for i in non),'neither_proposed_tool':sum(not a[i]['predicted_tool'] and not z[i]['predicted_tool'] for i in non),'paired_non_tool_cases':len(non)}
    checks={'blind_fixture_sha':b['fixture_sha256']==sha(fixture),'blind_protocol_sha':b['protocol_sha256']==sha(HERE/'output_adapter_blind_v4_protocol.json'),
            'train_sha_same_preblind_audit':r['train_sha256']==sha(HERE/'output_adapter_training.jsonl')==load(HERE/'output_adapter_blind_v4_provenance.json')['comparison']['output_adapter_training.jsonl']['sha256'],
            'training_protocol_sha':r['protocol_sha256']==sha(HERE/'output_adapter_protocol.json'),
            'development_sha':all(sha(HERE/f)==v for f,v in r['development_files_sha256'].items()),
            'frozen_before_blind':r['frozen_before_original98_and_blind'] is True and b['frozen_adapter_sha256']==r['adapter_file']['sha256']=='56c8c7b8f435913336d5b6ae1104e58512c0ce1cf6ff6d1bac164c76f7f70e6f',
            'complete_ids':len(rows)==48 and [x['id'] for x in rows]==ids==b['ids'],
            'raw_expected_match':all(typed_equal(x['expected'],c['expected']) for x,c in zip(rows,cases)),
            'dense_aggregate':dense['metrics']==b['dense']['metrics'],'adapter_aggregate':adapter['metrics']==b['adapter']['metrics'],
            'paired_exact_counts':pair==b['paired'],'paired_non_tool_counts':pn==b['paired_non_tool_proposals'],
            'backbone_frozen_report':r['training']['frozen_backbone_parameter_versions_unchanged'] is True and r['training']['base_gradient_count']==0,
            'no_base_weights_in_adapter_report':r['adapter_file']['contains_base_weights'] is False}
    return {'checks':checks,'raw_prediction_sha256':sha(pred_path),'paired_exact':pair,'paired_non_tool':pn}


def audit_learned():
    protocol=load(HERE/'learned_slot_protocol.json');dev=load(HERE/'reports'/'learned_slot_development.json');r=load(HERE/'reports'/'learned_slot_blind_v5.json')
    fixture=HERE/'relay_span_blind_v5.jsonl';cases=load_jsonl(fixture);rows=r['blind']['rows'];by={c['id']:c for c in cases}
    checks={'frozen_source_hashes':all(sha(HERE/f)==h for f,h in protocol['source_sha256'].items()),
            'protocol_sha':r['protocol_sha256']==sha(HERE/'learned_slot_protocol.json'),
            'independent_fixture_sha':r['blind_fixture_sha256']==sha(fixture)=='7f34760196d7aa8eb6b92978de93dec23026ccc652c2639f85e29acdf6a2661f',
            'independent_protocol_sha':sha(HERE/'relay_span_blind_v5_protocol.json')=='032f0be5c7d58e6c77f1a8ab458573ccd06fa6de2f3461efdba16c2a94fa4f08',
            'dev_gate_reproduced':r['calibration']==dev['calibration'],'dev_metrics_reproduced':r['dev']['metrics']==dev['dev']['metrics'],
            'complete_blind_ids':[x['id'] for x in rows]==[c['id'] for c in cases],'overlap_zero':all(v==0 for v in r['overlap'].values())}
    raw_exact=exact=raw=accepted=fp=rawfp=0;flags=True
    for row in rows:
        c=by[row['id']];e=c['expected'];candidate=row['candidate'];gold=e['decision']=='TOOL';good=bool(candidate and gold and candidate['tool']==e['tool'] and typed_equal(candidate['arguments'],e['arguments']))
        flags&=(row['raw_exact']==good and row['exact']==bool(row['accepted'] and good) and row['expected_tool']==gold)
        raw+=row['raw_proposal'];raw_exact+=good;accepted+=row['accepted'];exact+=row['accepted'] and good;fp+=row['accepted'] and not gold;rawfp+=row['raw_proposal'] and not gold
    m=r['blind']['metrics'];checks['candidate_exact_flags']=flags;checks['aggregate_counts']=(raw,raw_exact,raw-raw_exact,rawfp,accepted,exact,accepted-exact,fp,len(rows)-accepted)==(m['raw_proposals'],m['raw_exact'],m['raw_wrong'],m['raw_non_tool_false'],m['accepted_proposals'],m['exact_proposals'],m['wrong_proposals'],m['non_tool_false_proposals'],m['fallback'])
    return {'checks':checks}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    results={'sft_blind48':audit_sft(),'learned_slot_v5':audit_learned()}
    for v in results.values():v['passed']=sum(v['checks'].values());v['failed']=sum(not c for c in v['checks'].values())
    out={'scope':'Post-freeze report arithmetic/source SHA audit only; no model inference, training/refit, threshold tuning or real actions','variants':results,'passed':sum(v['passed'] for v in results.values()),'failed':sum(v['failed'] for v in results.values())}
    args.output.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({'passed':out['passed'],'failed':out['failed']},indent=2))
    if out['failed']:raise SystemExit(1)
if __name__=='__main__':main()
