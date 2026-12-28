import unittest
import numpy as np
from experiments import sequential_switchback_probe as seq
from experiments import compact_native_probe as compact
from overthink import runtime

class SequentialMathTests(unittest.TestCase):
    def test_student_refit_targets_current_residual(self):
        rng=np.random.default_rng(12)
        a=rng.normal(size=(80,8)).astype(np.float32)
        residual=rng.normal(size=(80,4)).astype(np.float32)
        w=rng.normal(size=(4,8)).astype(np.float32)
        y=residual+a@w.T
        data={"features":a,"residual":residual,"output":residual}
        tr={k:v[:56] for k,v in data.items()};dev={k:v[56:] for k,v in data.items()}
        result,report=seq.student_refit(y[:56],y[56:],tr,dev,np.zeros_like(w))
        self.assertLess(np.linalg.norm(dev["residual"]+dev["features"]@result.T-y[56:]),np.linalg.norm(y[56:]-dev["residual"])*.25)
        self.assertIsNotNone(report["choice"])
    def test_distill_prompts_disjoint(self):
        all_texts=[x[0] for examples in (seq.DISTILL_TRAIN,seq.DISTILL_DEV,seq.DISTILL_HELDOUT,seq.GENERAL_HELDOUT) for x in examples]
        self.assertEqual(len(all_texts),len(set(all_texts)))
        self.assertFalse(set(all_texts)&set(compact.FIXED_EVAL_PROMPTS+compact.TRAIN_PROMPTS+compact.DEV_PROMPTS))

class SequentialNativeTests(unittest.TestCase):
    def setup_native(self):
        try:import torch
        except ImportError:self.skipTest("optional torch")
        try:from transformers import Qwen3_5TextConfig,Qwen3_5ForCausalLM
        except ImportError:self.skipTest("optional Qwen3.5")
        torch.manual_seed(12);torch.set_num_threads(1)
        cfg=Qwen3_5TextConfig(vocab_size=128,hidden_size=32,intermediate_size=64,
            num_hidden_layers=4,num_attention_heads=4,num_key_value_heads=2,head_dim=16,
            linear_num_key_heads=2,linear_num_value_heads=2,linear_key_head_dim=16,linear_value_head_dim=16,
            layer_types=["linear_attention"]*3+["full_attention"],max_position_embeddings=512,tie_word_embeddings=True,
            rope_parameters={"rope_type":"default","rope_theta":10000.,"partial_rotary_factor":.5,"mrope_section":[1,1,2]})
        cfg._attn_implementation="eager"
        model=Qwen3_5ForCausalLM(cfg).eval()
        layers={1:runtime.text_layers(model)[1][1]}
        class Encoded(dict):
            def to(self,device):return Encoded({key:v.to(device) for key,v in self.items()})
        class Tokenizer:
            pad_token_id=0
            def apply_chat_template(self,messages,**kwargs):return messages[-1]["content"]
            def __call__(self,texts,padding=False,return_tensors=None,**kwargs):
                encode=lambda text:[ord(ch)%126+1 for ch in text]
                if isinstance(texts,str):return {"input_ids":encode(texts)}
                rows=[encode(t) for t in texts];n=max(map(len,rows))
                ids=torch.tensor([r+[0]*(n-len(r)) for r in rows])
                return Encoded(input_ids=ids,attention_mask=ids.ne(0).long())
        return torch,model,layers,Tokenizer()

    def test_actual_qwen_hooks_and_distillation_gradient(self):
        torch,model,layers,tok=self.setup_native()
        teacher=seq.capture_hidden_teacher(model,tok,layers,["abcde","two"])
        self.assertEqual(teacher[1].shape,(8,32))
        layer=layers[1]
        idx=np.arange(48)
        down=layer.mlp.down_proj.weight.detach().numpy()[:,idx]
        layer.mlp=compact.make_native_switchback(layer.mlp,idx,down)
        original=runtime.probe_logits(model,[[1,2,5]])
        frozen=seq.frozen_parameter_digest(model)
        seq.mode_all(layers,"fast")
        cur=seq.capture_student_layer(model,tok,layer,["abcde","two"])
        self.assertEqual(cur["features"].shape,(8,48))
        np.testing.assert_allclose(cur["output"],cur["residual"]+cur["features"]@down.T,atol=1e-6)
        result=seq.distill_fast(model,tok,layers,1,topk=8,lr=.001)
        self.assertEqual(result["trainable_parameters"],48*32)
        self.assertTrue(np.isfinite(result["step_trace"][0]["loss"]))
        seq.mode_all(layers,"full")
        self.assertTrue(runtime.compare_logits(original,runtime.probe_logits(model,[[1,2,5]]))["passed"])
        self.assertEqual(frozen,seq.frozen_parameter_digest(model))

if __name__=="__main__":unittest.main()
