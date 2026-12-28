import unittest
import numpy as np
from experiments import sensitivity_width_probe as sens
from experiments import compact_native_probe as compact
from experiments import sequential_switchback_probe as seq

class SensitivityPreflightTests(unittest.TestCase):
    def test_allocation_feature_splits_disjoint(self):
        texts=list(sens.ALLOCATION_DEV)+[x[0] for x in sens.GENERAL_HOLDOUT]
        previous=set(compact.TRAIN_PROMPTS+compact.DEV_PROMPTS+compact.FIXED_EVAL_PROMPTS)
        for examples in (seq.DISTILL_TRAIN,seq.DISTILL_DEV,seq.DISTILL_HELDOUT,seq.GENERAL_HELDOUT):
            previous.update(x[0] for x in examples)
        self.assertEqual(len(texts),len(set(texts)))
        self.assertFalse(previous.intersection(texts))
        self.assertTrue(all(w%256==0 for w in sens.WIDTHS))
        self.assertIn(3072,sens.WIDTHS)

    def test_exact_kl_identity_and_nonzero(self):
        try:import torch
        except ImportError:self.skipTest("optional torch")
        a=torch.tensor([[1.,2.,3.],[3.,2.,1.]])
        self.assertEqual(sens.distribution_kl(a,a)["mean_kl"],0.)
        b=torch.flip(a,[-1])
        self.assertGreater(sens.distribution_kl(a,b)["mean_kl"],0.)
        self.assertEqual(sens.distribution_kl(a,b)["top1_agreement"],0.)

class SensitivityNativeTests(unittest.TestCase):
    def test_tiny_native_one_layer_candidate_restore(self):
        try:import torch
        except ImportError:self.skipTest("optional torch")
        try:from transformers import Qwen3_5TextConfig,Qwen3_5ForCausalLM
        except ImportError:self.skipTest("optional native Qwen")
        from overthink import runtime
        torch.set_num_threads(1);torch.manual_seed(19)
        cfg=Qwen3_5TextConfig(vocab_size=128,hidden_size=32,intermediate_size=64,
            num_hidden_layers=4,num_attention_heads=4,num_key_value_heads=2,head_dim=16,
            linear_num_key_heads=2,linear_num_value_heads=2,linear_key_head_dim=16,linear_value_head_dim=16,
            layer_types=["linear_attention"]*3+["full_attention"],max_position_embeddings=512,tie_word_embeddings=True,
            rope_parameters={"rope_type":"default","rope_theta":10000.,"partial_rotary_factor":.5,"mrope_section":[1,1,2]})
        cfg._attn_implementation="eager"
        model=Qwen3_5ForCausalLM(cfg).eval()
        class Batch(dict):
            def to(self,device):return Batch({k:v.to(device) for k,v in self.items()})
        class Tok:
            padding_side="right"
            pad_token_id=0
            def apply_chat_template(self,messages,**kwargs):return messages[-1]["content"]
            def __call__(self,texts,**kwargs):
                encode=lambda text:[ord(c)%126+1 for c in text]
                if isinstance(texts,str):return {"input_ids":encode(texts)}
                rows=[encode(t) for t in texts];n=max(map(len,rows))
                pad=lambda r:([0]*(n-len(r))+r) if self.padding_side=="left" else (r+[0]*(n-len(r)))
                ids=torch.tensor([pad(r) for r in rows]);return Batch(input_ids=ids,attention_mask=ids.ne(0).long())
        tok=Tok()
        layer=runtime.text_layers(model)[1][1]
        train=compact.capture_teacher(model,tok,{1:layer},["abcde","just a test"])[1]
        dev=compact.capture_teacher(model,tok,{1:layer},["more observations","small model"])[1]
        allocation=["do some work","hello"]
        base=sens.last_token_logits(model,tok,allocation)
        digest=sens.mlp_digest(layer.mlp)
        idx,_=sens.build_candidate(layer,train,dev,48)
        altered=sens.last_token_logits(model,tok,allocation)
        self.assertGreater(sens.distribution_kl(base,altered)["mean_kl"],0.)
        sens.restore_candidate(layer,idx,digest)
        restored=sens.last_token_logits(model,tok,allocation)
        torch.testing.assert_close(base,restored,rtol=0,atol=0)
        self.assertEqual(tok.padding_side,"right")

if __name__=="__main__":unittest.main()
