"""Strict ≤1B whole-stack challenger: pinned official Qwen3-0.6B.

Only local verified Safetensors, no remote code, no weight publication. Header
inspection can run without a native model; generation requires exclusive RAM
slot. Compare identical frozen routing prompt, same matched18 and optionally
same full98, native non-thinking chat template, greedy 48-token cap. Different
tokenizers mean token counts and latencies are not strictly equal FLOP budgets.
"""
from __future__ import annotations
import argparse
import gc
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(HERE))
from evaluate_relay import load_jsonl,validate_cases,evaluate,index,_percentile
from run_relay_baseline import run_cases,system_prompt
from overthink import modelio

MODEL='Qwen/Qwen3-0.6B'
REVISION='c1899de289a04d12100db370d81485cdf75e47ca'
WEIGHT_SHA='f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b'
APPROVED_BYTES=int(1.5*1024**3)


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while chunk:=f.read(1024*1024):h.update(chunk)
    return h.hexdigest()


def safe_provenance(root,provenance):
    p=json.loads(provenance.read_text())
    if p.get('source_model')!=MODEL or p.get('revision')!=REVISION or p.get('selected_bytes',APPROVED_BYTES+1)>APPROVED_BYTES:
        raise ValueError('Pinned checkpoint provenance mismatch')
    files=p.get('files',{})
    allowed={'config.json','generation_config.json','tokenizer.json','tokenizer_config.json','vocab.json','merges.txt','model.safetensors'}
    if set(files)!=allowed or sum(v['bytes'] for v in files.values())!=p['selected_bytes']:raise ValueError('Unexpected official artifact inventory')
    for name,v in files.items():
        path=root/name
        if not path.is_file() or path.is_symlink() or path.stat().st_size!=v['bytes'] or digest(path)!=v['sha256']:
            raise ValueError('Checkpoint source digest mismatch: '+name)
    if files['model.safetensors']['sha256']!=WEIGHT_SHA or files['model.safetensors']['official_lfs_sha256']!=WEIGHT_SHA:
        raise ValueError('Official weight digest mismatch')
    return p


def tensor_sha(root,name):
    dt,shape,stream=modelio.stream_tensor(root,name); h=hashlib.sha256()
    for chunk in stream:h.update(chunk)
    return {'dtype':dt,'shape':shape,'sha256':h.hexdigest()}


def budget(stored,unique=None):
    piper=json.loads((HERE/'reports'/'voice_piper_budget.json').read_text())
    voices=int(piper['both_serialized_tensor_elements'])
    giga_rounded=238_000_000; optional_heads=2_000_000; ceiling=1_000_000_000
    stored_sum=stored+giga_rounded+voices
    result={'asr_candidate':'GigaAM-v4 RNN-T, vendor-rounded 238M; not measured here',
            'tts_candidate':'Piper RU Denis + EN Joe, actual ONNX tensor inventory; includes constants, not exact learned parameter count',
            'piper_report_sha256':digest(HERE/'reports'/'voice_piper_budget.json'),
            'asr_nominal_parameters':giga_rounded,'two_piper_serialized_tensor_elements':voices,'optional_heads_reserved':optional_heads,
            'stored_core_elements_plus_asr_tts':stored_sum,'stored_core_plus_asr_tts_fits_1b':stored_sum<ceiling,
            'stored_core_plus_asr_tts_head_reserve':stored_sum+optional_heads,
            'strict_ceiling':ceiling,'unmeasured':'Additional VAD, endpointing or learned audio components need explicit count; runtime memory and disk bytes differ from parameter count. ASR rounded count and TTS serialized elements are conservative candidate budget, not exact whole-stack learned count.'}
    if unique is not None:
        total=unique+giga_rounded+voices; reserved=total+optional_heads
        result|={'unique_loaded_core_plus_asr_tts':total,'unique_loaded_core_plus_asr_tts_fits_1b':total<ceiling,
                 'unique_core_plus_asr_tts_head_reserve':reserved,'remaining_for_other_learned_components_after_reserve':ceiling-reserved,
                 'unique_core_plus_asr_tts_head_reserve_fits_1b':reserved<ceiling}
    return result


def inventory(root,p):
    m=modelio.inspect_model(root); cfg=m['config'];counts=defaultdict(lambda:{'tensors':0,'elements':0,'bytes':0})
    if cfg.get('model_type')!='qwen3':raise ValueError('Expected native Qwen3 config')
    for t in m['tensors']:
        c=counts[t['dtype']];c['tensors']+=1;c['elements']+=t['params'];c['bytes']+=t['nbytes']
    names={t['name'] for t in m['tensors']}; alias={}
    for name in ('model.embed_tokens.weight','lm_head.weight'):
        if name in names:alias[name]=tensor_sha(root,name)
    tied_config=bool(cfg.get('tie_word_embeddings'))
    both=set(alias)=={'model.embed_tokens.weight','lm_head.weight'}
    stored_identical=both and alias['model.embed_tokens.weight']==alias['lm_head.weight']
    potential=m['parameters']
    if stored_identical and tied_config:potential-=m['tensors'][next(i for i,t in enumerate(m['tensors']) if t['name']=='lm_head.weight')]['params']
    return {'source':p,'stored_tensor_count':m['tensor_count'],'stored_tensor_elements':m['parameters'],'stored_tensor_bytes':m['bytes'],
            'stored_dtype_distribution':dict(counts),'config':{k:cfg.get(k) for k in ('model_type','hidden_size','intermediate_size','num_hidden_layers','num_attention_heads','num_key_value_heads','head_dim','vocab_size','tie_word_embeddings')},
            'embedding_and_output_storage':alias,'config_declares_tied_embeddings':tied_config,
            'both_embedding_output_stored':both,'stored_alias_payloads_identical':stored_identical,
            'potential_unique_elements_if_config_tie_verified':potential,
            'potential_unique_is_not_loaded_count':True,'whole_stack_budget_stored_only':budget(m['parameters'])}


def native_cache_probe(model):
    """Actual native full-attention K/V payload inventory, 8→9 tokens; no values retained."""
    import torch
    def inventory(cache):
        rows=[]
        layers=getattr(cache,'layers',None)
        if layers is None:raise RuntimeError('Unsupported native cache layer layout')
        for i,layer in enumerate(layers):
            for role in ('keys','values'):
                value=getattr(layer,role,None)
                if not torch.is_tensor(value):raise RuntimeError('Missing native K/V tensor')
                rows.append({'layer':i,'role':role,'shape':list(value.shape),'dtype':str(value.dtype).removeprefix('torch.'),
                             'elements':value.numel(),'bytes':value.numel()*value.element_size()})
        return {'tensor_count':len(rows),'total_elements':sum(x['elements'] for x in rows),'total_payload_bytes':sum(x['bytes'] for x in rows),'tensors':rows}
    device=next(model.parameters()).device
    ids=torch.tensor([[1,2,3,4,5,6,7,8]],dtype=torch.long,device=device)
    with torch.inference_mode():
        first=model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=True,return_dict=True)
        cache=first.past_key_values;before=inventory(cache)
        second=model(input_ids=torch.tensor([[9]],dtype=torch.long,device=device),
                     attention_mask=torch.ones((1,9),dtype=torch.long,device=device),past_key_values=cache,use_cache=True,return_dict=True)
        after=inventory(second.past_key_values)
    cfg=model.config;expected_per_token=2*cfg.num_hidden_layers*cfg.num_key_value_heads*cfg.head_dim*next(model.parameters()).element_size()
    return {'scope':'Actual native K/V tensor payload inventory, batch1 8-token fresh prefill then one cached token; excludes allocator, logits and workspace.',
            'prefill_8':before,'cached_9':after,'actual_payload_byte_growth':after['total_payload_bytes']-before['total_payload_bytes'],
            'formula_payload_bytes_per_token':expected_per_token,'formula_growth_match':after['total_payload_bytes']-before['total_payload_bytes']==expected_per_token,
            'formula_prefill_match':before['total_payload_bytes']==8*expected_per_token,'formula_cached_match':after['total_payload_bytes']==9*expected_per_token}


def token_stats(rows):
    result={}
    for key in ('input_tokens','output_tokens'):
        x=[r[key] for r in rows]
        result[key]={'total':sum(x),'min':min(x),'max':max(x),'p50':_percentile(x,.5),'p95':_percentile(x,.95)}
    return result


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--model',type=Path,required=True);a.add_argument('--provenance',type=Path,required=True)
    a.add_argument('--output',type=Path,required=True);a.add_argument('--inspect-only',action='store_true')
    a.add_argument('--full98',action='store_true');a.add_argument('--predictions',type=Path,default=None)
    a.add_argument('--dedup-model',type=Path,default=None,help='Verified alias-only standalone export; original native parity is required before generation')
    args=a.parse_args()
    if args.output.exists():raise FileExistsError('Refusing overwrite')
    root=args.model.resolve(strict=True);source=safe_provenance(root,args.provenance);inv=inventory(root,source)
    if args.inspect_only:
        args.output.write_text(json.dumps(inv,indent=2,allow_nan=False)+'\n');print(json.dumps(inv,indent=2),flush=True);return
    if args.predictions is None or args.predictions.exists():raise ValueError('Generation requires new prediction JSONL path')
    same=json.loads((ROOT/'experiments'/'qwen35_phaseweave_routing_report.json').read_text())
    spec=json.loads((HERE/'relay_tools.json').read_text());cases=load_jsonl(HERE/'relay_live_cases.jsonl');validate_cases(cases,spec)
    prompt_sha=hashlib.sha256(system_prompt(spec).encode()).hexdigest()
    if prompt_sha!=same['prompt_sha256'] or digest(HERE/'relay_live_cases.jsonl')!=same['fixture_sha256']:
        raise ValueError('Frozen comparison prompt/fixture mismatch')
    ids=same['case_ids']; by_id=index(cases,'case');matched=[by_id[i] for i in ids];remaining=[c for c in cases if c['id'] not in set(ids)]
    import torch,transformers
    from transformers import AutoTokenizer
    from overthink import runtime
    torch.set_num_threads(4);torch.manual_seed(2026)
    started=time.perf_counter();model,info=runtime.load_runtime(root,device='cpu',dtype='float32',attention_backend='eager')
    tok=AutoTokenizer.from_pretrained(str(root),local_files_only=True,trust_remote_code=False)
    load_ms=1000*(time.perf_counter()-started)
    unique=runtime._parameter_count(model);emb=model.model.embed_tokens.weight;head=model.lm_head.weight
    tied=(emb is head);same_storage=(emb.data_ptr()==head.data_ptr())
    potential=inv['potential_unique_elements_if_config_tie_verified']
    # Some Transformers versions deliberately do NOT tie when both serialized
    # weights exist, despite tie_word_embeddings=True. That is exactly why this
    # export matters. Accept only the two expected native layouts with the
    # embedding/output values still exactly equal, never infer from config.
    original_values_equal=bool(torch.equal(emb.detach(),head.detach()))
    original_layout_ok=(unique==potential and tied and same_storage) or (unique==inv['stored_tensor_elements'] and not tied and not same_storage)
    if not original_values_equal or not original_layout_ok:
        raise ValueError('Original native embedding/output values or exact parameter count unexpectedly differ')
    original_native={'loaded_unique_parameters':unique,'embedding_output_same_parameter':tied,
                     'embedding_output_same_storage':same_storage,'embedding_output_values_equal':original_values_equal,
                     'layout':'tied' if tied else 'both_serialized_loaded_distinct_despite_config_tie'}
    native_dedup=None
    if args.dedup_model is not None:
        derivative=args.dedup_model.resolve(strict=True)
        manifest=json.loads((derivative/'overthink_tied_alias_manifest.json').read_text())
        if (derivative==root or manifest.get('source_weight_sha256')!=WEIGHT_SHA or manifest.get('removed_tensor')!='lm_head.weight' or
                manifest.get('retained_embedding')!='model.embed_tokens.weight' or
                not manifest.get('source_unchanged') or manifest.get('source_embedding_sha256')!=manifest.get('redundant_alias_sha256') or
                manifest.get('source_embedding_sha256')!=inv['embedding_and_output_storage']['model.embed_tokens.weight']['sha256'] or
                manifest.get('retained_tensors_verified_byte_exact')!=inv['stored_tensor_count']-1 or
                digest(derivative/'model.safetensors')!=manifest.get('derivative_weight_sha256')):
            raise ValueError('Alias-only derivative provenance mismatch')
        metadata=manifest.get('metadata_artifacts_byte_exact',{})
        if set(metadata)!=set(source['files'])-{'model.safetensors'}:raise ValueError('Standalone derivative metadata file set mismatch')
        for name,md in metadata.items():
            path=derivative/name
            if (not path.is_file() or path.is_symlink() or digest(path)!=md['sha256'] or
                    digest(root/name)!=md['sha256'] or source['files'][name]['sha256']!=md['sha256']):
                raise ValueError('Standalone derivative metadata mismatch')
        derived_inspection=modelio.inspect_model(derivative)
        if derived_inspection['parameters']!=potential or 'lm_head.weight' in {r['name'] for r in derived_inspection['tensors']}:
            raise ValueError('Standalone derivative inventory does not match logical native count')
        prompts=['A short local runtime probe.','Короткая проверка локальной модели.']
        probe_ids=[tok(text,add_special_tokens=False)['input_ids'] for text in prompts]
        before=runtime.probe_logits(model,probe_ids)
        del emb,head,model;gc.collect()
        began=time.perf_counter();model,derivative_info=runtime.load_runtime(derivative,device='cpu',dtype='float32',attention_backend='eager')
        dload=1000*(time.perf_counter()-began)
        d_unique=runtime._parameter_count(model);d_emb=model.model.embed_tokens.weight;d_head=model.lm_head.weight
        check=runtime.compare_logits(before,runtime.probe_logits(model,probe_ids),atol=5e-5,rtol=5e-5)
        native_dedup={'derivative_weight_sha256':manifest['derivative_weight_sha256'],'standalone_loaded':True,
            'derivative_stored_elements':derived_inspection['parameters'],'derivative_weight_file_bytes':(derivative/'model.safetensors').stat().st_size,
            'loaded_unique_parameters':d_unique,'embedding_output_same_parameter':d_emb is d_head,
            'embedding_output_same_storage':d_emb.data_ptr()==d_head.data_ptr(),'load_ms':dload,
            'prefill_and_cached_decode_parity':check,'parity_token_ids':probe_ids,'whole_stack_budget':budget(derived_inspection['parameters'],d_unique),
            'validation_scope':'Two fresh text prompts, full prefill logits and one cached token each; no quality claim from parity.'}
        del before,d_emb,d_head;gc.collect()
        if d_unique!=potential or not native_dedup['embedding_output_same_parameter'] or not native_dedup['embedding_output_same_storage'] or not check['passed']:
            args.output.write_text(json.dumps({'source':source,'inventory':inv,'loaded_unique_parameters':unique,'native_dedup':native_dedup,'status':'dedup native validation failed; no generation run'},indent=2,allow_nan=False)+'\n')
            raise ValueError('Standalone tied-alias derivative failed native parity')
        # Use standalone duplicate-free model itself for matched comparison.
        tok=AutoTokenizer.from_pretrained(str(derivative),local_files_only=True,trust_remote_code=False)
    actual_cache=native_cache_probe(model)
    generation_unique=runtime._parameter_count(model)
    generation_tied=model.model.embed_tokens.weight is model.lm_head.weight
    generation_same_storage=model.model.embed_tokens.weight.data_ptr()==model.lm_head.weight.data_ptr()
    generation_stored=native_dedup['derivative_stored_elements'] if native_dedup else inv['stored_tensor_elements']
    report={'source':source,'inventory':inv,'loaded_unique_parameters':generation_unique,'native_cache_inventory':actual_cache,
            'embedding_output_same_parameter':generation_tied,
            'embedding_output_same_storage':generation_same_storage,'whole_stack_budget':budget(generation_stored,generation_unique),
            'original_native_loaded':original_native,'original_official_whole_stack_budget':budget(inv['stored_tensor_elements'],unique),
            'native_dedup_validation':native_dedup,'generation_model':'validated_standalone_dedup' if native_dedup else 'original_official',
            'actual_runtime':{'model_type':info['model_type'],'device':'CPU','dtype':'float32','threads':4,'seed':2026,'torch_version':torch.__version__,'transformers_version':transformers.__version__,'load_ms':load_ms},
            'comparison':{'prompt_sha256':prompt_sha,'fixture_sha256':digest(HERE/'relay_live_cases.jsonl'),'schema_sha256':digest(HERE/'relay_tools.json'),
                          'matched_case_ids':ids,'max_new_tokens':48,'decode':'greedy','chat_template_nonthinking':True,'warm_up':False,'dedup_parity_probes_before_generation':bool(native_dedup),'native_cache_probe_before_generation':True,
                          'caveat':'Identical textual prompt semantics and cases, own official nonthinking token template. Unequal tokenizers and architectures mean unequal input/output token counts/FLOPs; CPU host latency not voice/GPU, no prompt tuning or tool actions.'},
            'results':{}}
    def save():args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    def progress(r):print(r['id'],r['decision'],round(r['latency_ms']),flush=True)
    with args.predictions.open('x',encoding='utf-8') as handle:
        rows=run_cases(model,tok,matched,spec,max_new_tokens=48,device='cpu',warm_up=False,report=handle,callback=progress)
        report['results']['matched18']={**evaluate(matched,rows,spec),'token_stats':token_stats(rows),'parse_failures':sum(r.get('parse_error') is not None for r in rows)};save()
        if args.full98:
            rows+=run_cases(model,tok,remaining,spec,max_new_tokens=48,device='cpu',warm_up=False,report=handle,callback=progress)
            report['results']['full98']={**evaluate(cases,rows,spec),'token_stats':token_stats(rows),'parse_failures':sum(r.get('parse_error') is not None for r in rows)};save()
    print(json.dumps({'loaded_unique_parameters':generation_unique,'original_native_loaded':original_native,'budget':report['whole_stack_budget'],'results':{k:v['metrics'] for k,v in report['results'].items()}},indent=2),flush=True)

if __name__=='__main__':main()
