"""Recompute existing report aggregates and verify local source hashes.

Audit only: no model loading, feature extraction, training, new blind scoring
or threshold changes. Existing per-case decisions/proposals are recomputed as
arithmetic/synthetic metrics, not re-inferred. Optional checkpoint SHA is
streamed without printing weight content or private paths.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from evaluate_relay import load_jsonl,evaluate
from reflex_calibration import summarize
from frozen_tool_head import evaluate as eval_tool
from expanded_frozen_reflex import select_training_variant
from policy_guard_diagnostic import summarize as guard_summary
from schema_gate_evaluate import metrics as gate_metrics

HERE=Path(__file__).resolve().parent; ROOT=HERE.parent


def load(p):return json.loads(p.read_text())

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        while chunk:=f.read(1024*1024):h.update(chunk)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,default=None)
    p.add_argument('--raw-full98',type=Path,default=None)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    checks=[]
    def check(name,condition):checks.append({'check':name,'passed':bool(condition)})
    rp=HERE/'reports'; spec=load(HERE/'relay_tools.json'); old=load_jsonl(HERE/'relay_live_cases.jsonl')
    dev=load_jsonl(HERE/'reflex_dev.jsonl'); new=load_jsonl(HERE/'relay_independent_holdout_v2.jsonl')
    first=load(rp/'frozen_qwen_reflex.json');joint=load(rp/'frozen_qwen_reflex_joint.json')
    for name,r in [('first',first),('joint',joint)]:
        check(name+' data SHA',r['source_sha256']=={'training':digest(HERE/'reflex_training.jsonl'),'dev':digest(HERE/'reflex_dev.jsonl'),'heldout':digest(HERE/'relay_live_cases.jsonl')})
        check(name+' pinned revision',r['revision']=='2fc06364715b967f1860aea9cf38778875588b17')
        check(name+' depth selected on dev',r['selected_depth_on_dev_only']==6)
        check(name+' checkpoint shard fingerprint recorded',any(v['sha256']=='04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696' for v in r['checkpoint_files'].values()))
        if args.checkpoint:
            check(name+' checkpoint files physically match',all((args.checkpoint/f).is_file() and digest(args.checkpoint/f)==x['sha256'] for f,x in r['checkpoint_files'].items()))
    check('joint repeat decision metrics match first for all 3 depths',all(first['heads'][d]['heldout']['metrics']==joint['heads'][d]['heldout']['metrics'] for d in ('6','12','24')))
    check('joint selected decision rows recompute',summarize(joint['selected_decision_rows'])==joint['heads']['6']['heldout'])
    t=joint['selected_tool_retrieval_head']; check('joint name/binder aggregate recompute',eval_tool(old,t['candidate_rows'],joint['selected_decision_rows'],t['threshold'],spec)==t['heldout'])
    check('joint binder SHA',joint['selected_joint_typed_binder']['binder_sha256']==digest(HERE/'reflex_argument_binder.py'))
    check('joint train label SHA',t['training_labels_sha256']==digest(HERE/'reflex_tool_training_labels.jsonl'))
    expanded=load(rp/'frozen_qwen_reflex_expanded.json')
    check('expanded protocol SHA',expanded['protocol_sha256']==digest(HERE/'reflex_expanded_protocol.json'))
    check('expanded addendum SHA',expanded['selection_addendum_sha256']==digest(HERE/'reflex_expanded_selection_addendum.json'))
    proto=expanded['protocol']
    paths={'small_training_sha256':'reflex_training.jsonl','expanded_training_sha256':'reflex_expanded_training.jsonl',
           'expanded_generator_sha256':'generate_reflex_expanded_training.py','dev_sha256':'reflex_dev.jsonl',
           'small_tool_labels_sha256':'reflex_tool_training_labels.jsonl','original_heldout_sha256':'relay_live_cases.jsonl',
           'independent_new_heldout_sha256':'relay_independent_holdout_v2.jsonl'}
    check('expanded all frozen dataset/generator SHA',all(proto[key]==digest(HERE/f) for key,f in paths.items()))
    check('expanded schema/binder SHA',expanded['schema_sha256']==digest(HERE/'relay_tools.json') and expanded['binder_sha256']==digest(HERE/'reflex_argument_binder.py'))
    check('expanded dev selected variant recompute',select_training_variant({k:v['dev'] for k,v in expanded['variants'].items()})==expanded['development_selected_variant'])
    check('expanded overlap all pairs zero',all(v==0 for v in expanded['overlap']['pairwise_normalized_exact_hash_overlap'].values()))
    for name,v in expanded['variants'].items():
        for split,cases in [('dev',dev),('original_holdout',old),('independent_holdout',new)]:
            report=v[split]
            check(name+' '+split+' decision aggregate',summarize(report['decision_rows'])==report['decision'])
            check(name+' '+split+' name/binder aggregate',eval_tool(cases,report['tool_candidate_rows'],report['decision_rows'],v['tool_name_calibration'],spec)==report['tool_retrieval_and_binder'])
    full=load(ROOT/'experiments'/'qwen35_full98_baseline_report.json')
    check('full98 fixture/schema SHA',full['metadata']['fixture_sha256']==digest(HERE/'relay_live_cases.jsonl') and full['metadata']['tool_spec_sha256']==digest(HERE/'relay_tools.json'))
    check('full98 raw predictions aggregate',evaluate(old,full['predictions'],spec)['metrics']==full['metrics'])
    guard=load(rp/'dense_full98_structural_guard.json')
    check('structural guards aggregate recompute',guard_summary(guard['rows'])==guard['metrics'])
    check('structural guards fixture/schema SHA',guard['source_sha256']['fixture']==digest(HERE/'relay_live_cases.jsonl') and guard['source_sha256']['schema']==digest(HERE/'relay_tools.json'))
    if args.raw_full98:check('structural guard raw prediction file SHA',guard['source_sha256']['predictions']==digest(args.raw_full98))
    blind=load(rp/'schema_gate_blind_v3.json');protocol=load(HERE/'schema_gate_protocol.json')
    check('schema gate blind protocol SHA',blind['protocol_sha256']==digest(HERE/'schema_gate_protocol.json'))
    check('schema gate frozen source SHA',all(digest(HERE/f)==value for f,value in protocol['source_sha256'].items()))
    check('schema gate blind fixture SHA',blind['fixture_sha256']==digest(HERE/'relay_binder_blind_v3.jsonl'))
    check('schema gate existing scored-row aggregate',gate_metrics(blind['rows'])==blind['metrics'])
    phase=load(ROOT/'experiments'/'qwen35_phaseweave_routing_report.json')
    check('matched variants source fixture/schema SHA',phase['fixture_sha256']==digest(HERE/'relay_live_cases.jsonl') and phase['tool_spec_sha256']==digest(HERE/'relay_tools.json'))
    check('matched variants 4 reports × same IDs',all({r['id'] for r in v['per_case']}==set(phase['case_ids']) for v in phase['variants'].values()))
    out={'scope':'Arithmetic/report provenance audit only; no model rerun or new holdout scoring; no safety/quality guarantee',
         'checks':checks,'passed':sum(x['passed'] for x in checks),'failed':sum(not x['passed'] for x in checks)}
    args.output.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({'passed':out['passed'],'failed':out['failed'],'failures':[x['check'] for x in checks if not x['passed']]},indent=2))
    if out['failed']:raise SystemExit(1)
if __name__=='__main__':main()
