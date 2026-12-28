"""Predeclared two-corpus frozen six-layer decision+tool-name comparison.

Read the frozen protocol JSON first, verify all dataset SHA-256 hashes, remove
exact cross-set overlap before fitting without inspecting/reporting text, fit
only each training corpus, calibrate only common dev, then score original and
independently authored heldout once. Native backbone stays frozen. No tool
execution, hidden-state persistence or fitted-head weight persistence.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
import time
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(HERE))
from evaluate_relay import load_jsonl,validate_cases
from reflex_benchmark import normalized,DECISIONS
from reflex_calibration import top_record,choose_tool_threshold,apply_policy,summarize,digest
from frozen_qwen_reflex import FrozenExtractor,head_fit,score,checkpoint_provenance
import frozen_tool_head as retrieval


def text_hash(text):return hashlib.sha256(normalized(text).encode('utf-8')).hexdigest()


def case_hash(c):return text_hash(c['conversation'][-1]['content'])


def validate_training(rows,spec,expanded=False):
    ids=set(); texts=set();names=set()
    for row in rows:
        if (not isinstance(row.get('id'),str) or not row['id'] or not isinstance(row.get('text'),str)
                or not normalized(row['text']) or row.get('language') not in {'en','ru'} or row.get('decision') not in DECISIONS):
            raise ValueError('Invalid training row')
        h=text_hash(row['text'])
        if row['id'] in ids or h in texts:raise ValueError('Duplicate training ID/text')
        ids.add(row['id']);texts.add(h)
        if expanded:
            if row.get('stage') not in {'partial','final'}:raise ValueError('Missing expanded stage')
            if row['decision']=='TOOL':
                if row.get('tool') not in spec['tools'] or row['stage']!='final':raise ValueError('Invalid training tool label')
                names.add(row['tool'])
            elif 'tool' in row:raise ValueError('Non-TOOL row carries tool label')
    if expanded and names!=set(spec['tools']):raise ValueError('Expanded labels must cover catalogue')


def decontaminate(small,expanded,dev,old,new):
    # Only exact normalized text hash comparisons, never inspect or surface
    # overlapping utterances. Separate train-vs-dev/test and inter-test counts.
    sh={text_hash(r['text']) for r in small};eh={text_hash(r['text']) for r in expanded}
    dh={case_hash(r) for r in dev};oh={case_hash(r) for r in old};nh={case_hash(r) for r in new}
    sets={'small':sh,'expanded':eh,'dev':dh,'original_holdout':oh,'independent_holdout':nh}
    keys=list(sets); overlaps={f'{a}__{b}':len(sets[a]&sets[b]) for i,a in enumerate(keys) for b in keys[i+1:]}
    holdouts=oh|nh
    clean_dev=[r for r in dev if case_hash(r) not in holdouts]
    clean_small=[r for r in small if text_hash(r['text']) not in dh|holdouts]
    clean_expanded=[r for r in expanded if text_hash(r['text']) not in sh|dh|holdouts]
    result={'pairwise_normalized_exact_hash_overlap':overlaps,
            'within_split_normalized_duplicate_counts':{'small':len(small)-len(sh),'expanded':len(expanded)-len(eh),'dev':len(dev)-len(dh),'original_holdout':len(old)-len(oh),'independent_holdout':len(new)-len(nh)},
            'removed_small':len(small)-len(clean_small),
            'removed_expanded':len(expanded)-len(clean_expanded),'removed_dev':len(dev)-len(clean_dev),
            'preserved_original_holdout':len(old),'preserved_independent_holdout':len(new)}
    return clean_small,clean_expanded,clean_dev,result


def capped_parity(extractor,texts,depth):
    paired,_=extractor.extract(texts,depth_limit=depth)
    singles=[];full=[]
    for text in texts:
        singles.append(extractor.extract([text],depth_limit=depth)[0][depth])
        full.append(extractor.extract([text])[0][depth])
    a=paired[depth];b=np.concatenate(singles);c=np.concatenate(full)
    def metrics(x,y):
        denom=np.maximum(np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1),1e-12)
        cosine=float(np.min(np.sum(x*y,axis=1)/denom))
        rel=float(np.linalg.norm(x-y)/max(np.linalg.norm(y),1e-12))
        return {'max_abs':float(np.max(np.abs(x-y))),'relative_l2':rel,'min_cosine':cosine,'passed':cosine>=.9999 and rel<=.001}
    return {'batched_vs_single_capped':metrics(a,b),'single_capped_vs_full_hook':metrics(b,c)}


def extract_capped(extractor,texts,depth,batch,label):
    begin=time.perf_counter();parts=[]
    for i in range(0,len(texts),batch):
        result,_=extractor.extract(texts[i:i+batch],depth_limit=depth);parts.append(result[depth])
        if i%(batch*8)==0:print(f'{label} {min(i+batch,len(texts))}/{len(texts)} capped features',flush=True)
    return np.concatenate(parts),1000*(time.perf_counter()-begin)


def fit_variant(train,feat,labels,dev,dev_feat):
    # Entire training and calibration finish before either heldout features.
    decision=head_fit(feat,[r['decision'] for r in train])
    dev_decisions=score(decision,dev_feat,dev);dt=choose_tool_threshold(dev_decisions)
    tool=retrieval.fit_head(feat,train,labels)
    dev_names=retrieval.candidates(tool,dev_feat,dev);tt=retrieval.choose_threshold(dev,dev_names)
    return {'decision':decision,'tool':tool,'decision_gate':dt,'tool_gate':tt}


def score_variant(fit,cases,features,spec):
    raw=score(fit['decision'],features,cases);dt=fit['decision_gate']
    decisions=[apply_policy(r,dt['tool_prob'],dt['tool_margin']) for r in raw]
    names=retrieval.candidates(fit['tool'],features,cases)
    tt=fit['tool_gate']
    tools=retrieval.evaluate(cases,names,decisions,tt,spec)
    groups={}
    for key in ('language','category'):
        group=defaultdict(list)
        for c,r,d in zip(cases,names,decisions):group[c[key]].append((c,r,d))
        groups['by_'+key]={name:retrieval.evaluate([x[0] for x in vals],[x[1] for x in vals],[x[2] for x in vals],tt,spec) for name,vals in sorted(group.items())}
    return {'decision':summarize(decisions),'tool_retrieval_and_binder':tools,**groups,
            'decision_rows':decisions,'tool_candidate_rows':names}


def select_training_variant(dev_reports):
    def rank(name):
        report=dev_reports[name];d=report['decision']['metrics'];t=report['tool_retrieval_and_binder']
        return (-d['non_tool_false_positives'],-t['typed_candidate_binder_wrong'],
                t['typed_candidate_binder_exact'],d['correct_tool_decisions'],
                d['decision_accuracy_pct'],name=='small_original_only')
    return max(dev_reports,key=rank)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True);p.add_argument('--independent-cases',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError('Refusing overwrite of one-shot report')
    protocol_path=HERE/'reflex_expanded_protocol.json'; protocol=json.loads(protocol_path.read_text())
    addendum_path=HERE/'reflex_expanded_selection_addendum.json'; addendum=json.loads(addendum_path.read_text())
    paths={
        'small_training_sha256':HERE/'reflex_training.jsonl','expanded_training_sha256':HERE/'reflex_expanded_training.jsonl',
        'expanded_generator_sha256':HERE/'generate_reflex_expanded_training.py','dev_sha256':HERE/'reflex_dev.jsonl',
        'small_tool_labels_sha256':HERE/'reflex_tool_training_labels.jsonl','original_heldout_sha256':HERE/'relay_live_cases.jsonl',
        'independent_new_heldout_sha256':args.independent_cases}
    if any(digest(path)!=protocol[key] for key,path in paths.items()):raise ValueError('Frozen dataset/generator hash mismatch')
    spec=json.loads((HERE/'relay_tools.json').read_text())
    small=load_jsonl(paths['small_training_sha256']);expanded=load_jsonl(paths['expanded_training_sha256'])
    dev=load_jsonl(paths['dev_sha256']);old=load_jsonl(paths['original_heldout_sha256']);new=load_jsonl(args.independent_cases)
    validate_training(small,spec);validate_training(expanded,spec,True)
    validate_cases(dev,spec)
    # Holdout rows are loaded only for exact text-hash overlap before fitting;
    # their expected labels are not examined until gates are frozen.
    old_labels=retrieval.load_tool_labels(small,spec)
    small,expanded,dev,overlap=decontaminate(small,expanded,dev,old,new)
    print('Exact normalized hash overlap audit',json.dumps(overlap),flush=True)
    small_labels={r['id']:old_labels[r['id']] for r in small if r['id'] in old_labels}
    expanded_labels={r['id']:r['tool'] for r in expanded if r['decision']=='TOOL'}
    for train,labels in ((small,small_labels),(expanded,expanded_labels)):
        if set(labels.values())!=set(spec['tools']) or set(r['decision'] for r in train)!=set(DECISIONS):
            raise ValueError('Overlap removal dropped a required class')
    provenance=checkpoint_provenance(args.model)
    if not any(x['sha256']==protocol['model_weight_sha256'] for x in provenance.values()):raise ValueError('Checkpoint hash mismatch before extraction')
    import torch,transformers
    from transformers import AutoTokenizer
    from overthink import runtime
    depth=int(protocol['depth']);batch=int(protocol['batch_size'])
    torch.manual_seed(protocol['seed']);torch.set_num_threads(protocol['threads'])
    t=time.perf_counter();model,_=runtime.load_runtime(args.model,device='cpu',dtype='float32')
    tokenizer=AutoTokenizer.from_pretrained(str(args.model),local_files_only=True,trust_remote_code=False)
    extractor=FrozenExtractor(model,tokenizer,[depth],'cpu')
    load_ms=1000*(time.perf_counter()-t)
    parity=capped_parity(extractor,[small[0]['text'],expanded[0]['text']],depth)
    if not parity['single_capped_vs_full_hook']['passed']:raise ValueError('Capped features diverged from full pass')
    if not parity['batched_vs_single_capped']['passed']:batch=1
    small_feat,sm_ms=extract_capped(extractor,[r['text'] for r in small],depth,batch,'small train')
    expanded_feat,ex_ms=extract_capped(extractor,[r['text'] for r in expanded],depth,batch,'expanded train')
    dev_feat,dev_ms=extract_capped(extractor,[r['conversation'][-1]['content'] for r in dev],depth,batch,'dev')
    fits={'small_original_only':fit_variant(small,small_feat,small_labels,dev,dev_feat),
          'expanded_new_only':fit_variant(expanded,expanded_feat,expanded_labels,dev,dev_feat)}
    dev_reports={name:score_variant(fit,dev,dev_feat,spec) for name,fit in fits.items()}
    recommended=select_training_variant(dev_reports)
    print(f'Both variants fitted/calibrated on development only; thresholds frozen; development selects {recommended}',flush=True)
    validate_cases(old,spec);validate_cases(new,spec)
    old_feat,old_ms=extract_capped(extractor,[r['conversation'][-1]['content'] for r in old],depth,batch,'original heldout')
    new_feat,new_ms=extract_capped(extractor,[r['conversation'][-1]['content'] for r in new],depth,batch,'independent heldout')
    reports={}
    for name,fit in fits.items():
        train=small if name=='small_original_only' else expanded
        labels=small_labels if name=='small_original_only' else expanded_labels
        reports[name]={'training_rows':len(train),'training_decisions':dict(Counter(r['decision'] for r in train)),
                       'training_tool_names':dict(Counter(labels.values())),
                       'decision_calibration':fit['decision_gate'],'tool_name_calibration':fit['tool_gate'],
                       'dev':dev_reports[name],
                       'original_holdout':score_variant(fit,old,old_feat,spec),
                       'independent_holdout':score_variant(fit,new,new_feat,spec)}
    result={'scope':'Predeclared frozen depth6 decision/name head comparison, inert grammar proposals; no actions, no test tuning',
            'protocol':protocol,'protocol_sha256':digest(protocol_path),'selection_addendum':addendum,
            'selection_addendum_sha256':digest(addendum_path),'development_selected_variant':recommended,
            'overlap':overlap,'checkpoint_files':provenance,
            'schema_sha256':digest(HERE/'relay_tools.json'),'binder_sha256':digest(HERE/'reflex_argument_binder.py'),
            'torch_version':torch.__version__,'transformers_version':transformers.__version__,
            'loaded_unique_parameters':runtime._parameter_count(model),'load_ms':load_ms,'batch_used':batch,'capped_feature_parity':parity,
            'feature_extraction_ms':{'small_train':sm_ms,'expanded_train':ex_ms,'dev':dev_ms,'original_holdout':old_ms,'independent_holdout':new_ms},
            'variants':reports,'limitations':protocol['limitations']}
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps({name:{split:{'decision':r[split]['decision']['metrics'],'tool':r[split]['tool_retrieval_and_binder']} for split in ('dev','original_holdout','independent_holdout')} for name,r in reports.items()},indent=2),flush=True)

if __name__=='__main__':main()
