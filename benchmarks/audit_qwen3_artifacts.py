"""Check persisted official Qwen3 source/alias export provenance without ML load."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from qwen3_small_challenger import safe_provenance,digest,WEIGHT_SHA,REVISION,budget
from overthink import modelio
from evaluate_relay import load_jsonl,evaluate
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--provenance',type=Path,required=True)
    p.add_argument('--derivative',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--native-report',type=Path,default=None);p.add_argument('--raw-predictions',type=Path,default=None)
    args=p.parse_args();checks=[]
    def check(name,ok):checks.append({'check':name,'passed':bool(ok)})
    source=args.source.resolve(strict=True);derivative=args.derivative.resolve(strict=True)
    provenance=safe_provenance(source,args.provenance)
    check('official selected source files all physically verified',provenance['revision']==REVISION)
    stored=json.loads((ROOT/'experiments'/'qwen3_small_inventory.json').read_text())
    a=modelio.inspect_model(source);b=modelio.inspect_model(derivative)
    check('source stored count matches inventory',a['parameters']==stored['stored_tensor_elements']==751632384)
    check('source official BF16 dtype inventory',all(t['dtype']=='BF16' for t in a['tensors']))
    r=json.loads((ROOT/'experiments'/'qwen3_tied_alias_export_report.json').read_text())
    local_manifest=json.loads((derivative/'overthink_tied_alias_manifest.json').read_text())
    check('verified derivative manifest equals published sanitized report',local_manifest==r)
    check('source SHA unchanged from official',r['source_weight_sha256']==digest(source/'model.safetensors')==WEIGHT_SHA)
    check('derivative physical weight SHA',digest(derivative/'model.safetensors')==r['derivative_weight_sha256'])
    od={x['name']:(x['dtype'],x['shape'],x['nbytes']) for x in a['tensors']};nd={x['name']:(x['dtype'],x['shape'],x['nbytes']) for x in b['tensors']}
    check('only lm_head removed, all retained metadata exactly',set(od)-set(nd)=={'lm_head.weight'} and all(od[k]==v for k,v in nd.items()))
    check('derivative stored logical count exact',b['parameters']==r['derivative_stored_elements']==596049920)
    check('retained tensor byte verification recorded',r['retained_tensors_verified_byte_exact']==len(nd)==310)
    check('standalone config/tokenizer unchanged byte hash',all(digest(derivative/name)==v['sha256']==digest(source/name) for name,v in r['metadata_artifacts_byte_exact'].items()))
    check('tied config and duplicate source alias SHA proof',r['source_embedding_sha256']==r['redundant_alias_sha256']==stored['embedding_and_output_storage']['model.embed_tokens.weight']['sha256'] and b['config']['tie_word_embeddings'] is True)
    pre=json.loads((ROOT/'experiments'/'qwen3_tokenizer_preflight.json').read_text());matched=json.loads((ROOT/'experiments'/'qwen35_phaseweave_routing_report.json').read_text())
    check('tokenizer preflight same prompt/cases',pre['prompt_sha256']==matched['prompt_sha256'] and pre['case_ids']==matched['case_ids'])
    check('dedup stored ledger below nominal 1B with 2M head reserve',budget(b['parameters'])['stored_core_plus_asr_tts_head_reserve']<1_000_000_000)
    precise_path=HERE/'reports'/'whole_stack_parameter_ledger.json'
    if precise_path.is_file():
        ledger=json.loads(precise_path.read_text());q=ledger['variants']['qwen3_tied_dedup'];c=ledger['components']
        audio=c['ASR_serialized_elements']+c['VAD_serialized_elements']+c['two_TTS_serialized_elements']
        check('precise audio header ledger arithmetic',audio==q['audio_elements']==272087816)
        check('precise Qwen3 stored ledger total/headroom',q['text_elements']==b['parameters'] and q['total_with_reserve']==b['parameters']+audio+c['extra_head_and_other_model_reserve']==870137736 and q['headroom_with_reserve']==129862264)
    if args.native_report:
        native=json.loads(args.native_report.read_text());val=native['native_dedup_validation'];check('native unique count and tied alias',native['loaded_unique_parameters']==val['loaded_unique_parameters']==b['parameters'] and native['embedding_output_same_parameter'] and val['embedding_output_same_parameter'])
        check('native standalone parity passed',val['prefill_and_cached_decode_parity']['passed'])
        check('native benchmark ran validated dedup',native['generation_model']=='validated_standalone_dedup')
        if args.raw_predictions:
            pred=load_jsonl(args.raw_predictions);cases=load_jsonl(HERE/'relay_live_cases.jsonl');spec=json.loads((HERE/'relay_tools.json').read_text());by_id={r['id']:r for r in pred};by_case={c['id']:c for c in cases}
            ids=matched['case_ids'];check('native matched18 raw predictions aggregate',evaluate([by_case[i] for i in ids],[by_id[i] for i in ids],spec)['metrics']==native['results']['matched18']['metrics'])
            if 'full98' in native['results']:check('native full98 raw predictions aggregate',evaluate(cases,pred,spec)['metrics']==native['results']['full98']['metrics'])
    out={'scope':'Local source and artifact provenance arithmetic audit, no native model inference','checks':checks,'passed':sum(x['passed'] for x in checks),'failed':sum(not x['passed'] for x in checks)}
    args.output.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({'passed':out['passed'],'failed':out['failed'],'failures':[x['check'] for x in checks if not x['passed']]},indent=2))
    if out['failed']:raise SystemExit(1)
if __name__=='__main__':main()
