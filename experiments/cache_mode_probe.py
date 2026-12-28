"""Native tiny Qwen3.5 cache mode probe: never reuse Fast cache for Full execution.

Random initialized model, physical FFN prefix slice; fixed tokens, not quality test.
This is an executable proof of cache invalidation/replay, not a production controller.
"""
from __future__ import annotations
from dataclasses import dataclass
import argparse
import hashlib
import json
from pathlib import Path


def token_digest(tokens):
    # Fixed, canonical single-sequence token history format.
    if not isinstance(tokens,(list,tuple)) or any(type(t) is not int or not 0<=t<2**63 for t in tokens):
        raise ValueError('Expected a single committed token sequence')
    return hashlib.sha256(json.dumps(list(tokens),separators=(',',':')).encode()).hexdigest()

@dataclass(frozen=True)
class CacheStamp:
    model_revision:str   # exact weights/config/implementation fingerprint supplied by runtime
    mode:str             # full/fast
    mode_revision:str    # exact retained channels/down projection/routing state fingerprint
    context_digest:str   # canonical committed token history fingerprint
    token_count:int

    @classmethod
    def create(cls,model_revision,mode,mode_revision,tokens):
        if mode not in ('full','fast') or not model_revision or not mode_revision:
            raise ValueError('Cache stamp needs exact model/mode revision and valid mode')
        return cls(model_revision,mode,mode_revision,token_digest(tokens),len(tokens))

    def require(self,model_revision,mode,mode_revision,tokens):
        expected=self.create(model_revision,mode,mode_revision,tokens)
        if self!=expected:
            raise ValueError('Cache mode/version/context mismatch: discard and replay committed tokens')


def run_probe(seed=19):
    import torch
    from torch import nn
    from torch.nn import functional as F
    from transformers import Qwen3_5TextConfig,Qwen3_5ForCausalLM
    torch.manual_seed(seed); torch.set_num_threads(2)
    cfg=Qwen3_5TextConfig(vocab_size=128,hidden_size=32,intermediate_size=64,
        num_hidden_layers=4,num_attention_heads=4,num_key_value_heads=2, head_dim=16,
        initializer_range=.05,linear_num_key_heads=2,linear_num_value_heads=2,
        linear_key_head_dim=16,linear_value_head_dim=16,
        layer_types=['linear_attention','full_attention','linear_attention','full_attention'],
        max_position_embeddings=128,tie_word_embeddings=True,
        rope_parameters={'rope_type':'default','rope_theta':10000.,'partial_rotary_factor':.5,'mrope_section':[1,1,2]})
    cfg._attn_implementation='eager'
    model=Qwen3_5ForCausalLM(cfg).eval()
    class ModeMLP(nn.Module):
        def __init__(self,mlp):
            super().__init__(); self.mlp=mlp; self.mode='full'; self.width=32
        def forward(self,x):
            if self.mode=='full': return self.mlp(x)
            w=self.width; m=self.mlp
            # Physically narrower gate/up projections and matching down columns.
            return F.linear(F.silu(F.linear(x,m.gate_proj.weight[:w]))*F.linear(x,m.up_proj.weight[:w]),m.down_proj.weight[:,:w])
    for layer in model.model.layers: layer.mlp=ModeMLP(layer.mlp)
    def mode_set(mode):
        for layer in model.model.layers: layer.mlp.mode=mode
    def run(seq,mode,cache=None,full_len=None):
        mode_set(mode); ids=torch.tensor([seq],dtype=torch.long)
        return model(input_ids=ids,attention_mask=torch.ones((1,full_len or len(seq)),dtype=torch.long),
                     past_key_values=cache,use_cache=True,return_dict=True)
    def snapshot(cache):
        return {f'{kind}:{i}':t.detach().clone() for kind in ('key_cache','value_cache','conv_states','recurrent_states')
                for i,t in enumerate(getattr(cache,kind)) if t is not None and t.numel()}
    def deltas(a,b):
        if set(a)!=set(b): raise AssertionError('Cache state schema differs')
        return {k:float((a[k]-b[k]).abs().max()) for k in a}
    def diff(a,b):
        return float((a.float()-b.float()).abs().max())
    def last(out): return out.logits[:,-1:,:]
    prompt=[1,7,9,11,24,31]
    continuation=[45,12,5,71]
    reports=[]
    with torch.inference_mode():
        for previous,target in [('fast','full'),('full','fast')]:
            stale=run(prompt,previous); direct=run(prompt,target); replay=run(prompt,target)
            prefill_state=deltas(snapshot(stale.past_key_values),snapshot(direct.past_key_values))
            seq=prompt.copy(); checks=[]
            for tok in continuation:
                seq.append(tok)
                stale=run([tok],target,stale.past_key_values,len(seq))
                replay=run([tok],target,replay.past_key_values,len(seq))
                direct=run(seq,target)
                check={'token':tok,'context_length':len(seq),'stale_logits_max_abs':diff(last(stale),last(direct)),
                       'replay_logits_max_abs':diff(last(replay),last(direct)),
                       'stale_state_max_abs':deltas(snapshot(stale.past_key_values),snapshot(direct.past_key_values)),
                       'replayed_state_max_abs':deltas(snapshot(replay.past_key_values),snapshot(direct.past_key_values))}
                checks.append(check)
            reports.append({'from_mode':previous,'to_mode':target,'prefill_cache_max_abs':prefill_state,'checks':checks,
                            'stale_detected':all(c['stale_logits_max_abs']>1e-4 for c in checks),
                            'replay_restored':all(c['replay_logits_max_abs']<5e-5 for c in checks)})
    return {'seed':seed,'architecture':'Tiny randomly initialized native Qwen3.5 hybrid GDN/full attention',
            'layers':cfg.layer_types,'full_ffn_width':64,'fast_ffn_width':32,
            'prompt_token_ids':prompt,'continuation_token_ids':continuation,'torch_version':torch.__version__,
            'transitions':reports,'passed':all(r['stale_detected'] and r['replay_restored'] for r in reports),
            'limits':['Fixed arbitrary token IDs, not language-model quality or speech','Physical uncalibrated channel slice, not a trained Fast model','Eager CPU float32 test, not latency or deployment proof','Replay restores numerical consistency conditioned on the same committed tokens; it cannot undo Fast-generated committed text']}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    report=run_probe(); a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n'); print(json.dumps(report,indent=2));raise SystemExit(0 if report['passed'] else 1)
