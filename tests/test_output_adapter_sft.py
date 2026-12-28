"""Small actual-native tests for frozen output-adapter training, no downloads."""
import json
from pathlib import Path
import unittest
import tempfile
from unittest.mock import patch
from collections import Counter
from overthink import runtime
from experiments import output_adapter_sft as sft

ROOT=Path(__file__).resolve().parents[1]


class DatasetTest(unittest.TestCase):
    def test_new_training_is_balanced_and_schema_valid(self):
        from benchmarks.generate_output_adapter_training import generated
        rows=generated()
        spec=json.loads((ROOT/"benchmarks"/"relay_tools.json").read_text())
        sft.validate_cases(rows,spec)
        self.assertEqual(len(rows),116)
        self.assertEqual(Counter(r["language"] for r in rows),{"en":58,"ru":58})
        self.assertEqual(sum(r["expected"]["decision"]=="TOOL" for r in rows),60)
        self.assertEqual(rows,sft.load_jsonl(ROOT/"benchmarks"/"output_adapter_training.jsonl"))
        dev=sft.choose_dev(sft.load_jsonl(ROOT/"benchmarks"/"schema_gate_dev.jsonl"),
                           sft.load_jsonl(ROOT/"benchmarks"/"reflex_dev.jsonl"))
        sft.check_disjoint(rows,dev)
        sft.check_disjoint(rows,sft.load_jsonl(ROOT/"benchmarks"/"relay_live_cases.jsonl"))
        self.assertTrue(any(r["expected"]["decision"]=="STOP" for r in dev))
        first=sft.stratified_limit(sft.load_jsonl(ROOT/"benchmarks"/"relay_live_cases.jsonl"),18,prefer_second=True)
        self.assertEqual(len(first),18)
        self.assertTrue(all(r["id"].endswith("-02") for r in first))

    def test_teacher_token_alignment_and_eos(self):
        class FakeTokenizer:
            eos_token_id=9
            def apply_chat_template(self,*args,**kwargs):return "PROMPT"
            def __call__(self,text,**kwargs):
                return {"input_ids":[1,2,3] if text=="PROMPT" else [4,5]}
        row={"id":"t","language":"en","category":"talk","stage":"final",
             "conversation":[{"role":"user","content":"Hi"}],"expected":{"decision":"TALK"}}
        spec=json.loads((ROOT/"benchmarks"/"relay_tools.json").read_text())
        self.assertEqual(sft.build_teacher_examples([row],FakeTokenizer(),spec),[([1,2,3],[4,5,9])])
        with self.assertRaises(ValueError):
            sft.check_disjoint([row],[row])


@unittest.skipUnless(runtime.available_capabilities()["runtime_available"],"Optional native ML deps unavailable")
class TinyTrainingTest(unittest.TestCase):
    def setUp(self):
        import torch
        torch.set_num_threads(2);torch.manual_seed(5)
        self.torch=torch
        from transformers import Qwen3_5TextConfig,Qwen3_5ForCausalLM
        cfg=Qwen3_5TextConfig(vocab_size=128,hidden_size=32,intermediate_size=64,
           num_hidden_layers=4,num_attention_heads=4,num_key_value_heads=2,
           head_dim=16,linear_num_key_heads=2,linear_num_value_heads=2,
           linear_key_head_dim=16,linear_value_head_dim=16,
           layer_types=["linear_attention"]*3+["full_attention"],
           max_position_embeddings=512,tie_word_embeddings=True,
           rope_parameters={"rope_type":"default","rope_theta":10000.,
                            "partial_rotary_factor":.5,"mrope_section":[1,1,2]})
        cfg._attn_implementation="eager"
        self.model=Qwen3_5ForCausalLM(cfg).eval()

    def test_teacher_hidden_matches_positions_and_frozen_training(self):
        t=self.torch;m=self.model
        examples=[([1,2,3],[4,5,6]),([7,8],[9,10])]
        h,y,ranges=sft.collect_hidden(m,examples,pad_id=0,batch_size=2)
        self.assertEqual(h.shape,(5,32))
        self.assertEqual(y.tolist(),[4,5,6,9,10])
        self.assertEqual(ranges,[(0,3),(3,5)])
        self.assertFalse(t.is_inference(h))
        with t.inference_mode():
            ids=t.tensor([[1,2,3,4,5,6]])
            hidden=m.model(input_ids=ids,attention_mask=t.ones_like(ids),use_cache=False,return_dict=True).last_hidden_state
            t.testing.assert_close(h[:3],hidden[0,2:5],atol=2e-6,rtol=2e-6)
        base={k:p.detach().clone() for k,p in m.named_parameters()}
        dev=sft.collect_hidden(m,[([11,12],[13,14])],pad_id=0,batch_size=1)
        adapter=sft.make_output_adapter(32,8)
        before=runtime.probe_logits(m,[[2,5,8]])
        result=sft.train_select(m,adapter,(h,y,ranges),dev,steps=4,batch_tokens=4,
                                checkpoints=(2,4),gates=(.5,1.))
        self.assertEqual(result["candidate_trainable_parameters"],512)
        self.assertTrue(result["frozen_backbone_parameter_versions_unchanged"])
        self.assertEqual(result["base_gradient_count"],0)
        self.assertEqual(len(result["dev_candidates"]),5)
        self.assertTrue(all(t.equal(p,base[k]) for k,p in m.named_parameters()))
        with sft.output_adapter_hook(m,adapter,0):
            after=runtime.probe_logits(m,[[2,5,8]])
        self.assertTrue(runtime.compare_logits(before,after,atol=0,rtol=0)["passed"])

    def test_conditional_teacher_batched_padding_and_rope_restore(self):
        from transformers import Qwen3_5Config,Qwen3_5ForConditionalGeneration
        t=self.torch
        cfg=Qwen3_5Config(text_config=self.model.config.to_dict(),vision_config={
            "depth":1,"hidden_size":32,"intermediate_size":64,"num_heads":4,
            "out_hidden_size":32,"patch_size":4,"temporal_patch_size":2,
            "spatial_merge_size":2,"num_position_embeddings":16},
            image_token_id=124,video_token_id=125,vision_start_token_id=126,vision_end_token_id=127,
            tie_word_embeddings=True)
        cfg._attn_implementation="eager"
        model=Qwen3_5ForConditionalGeneration(cfg).eval()
        examples=[([1,2,3],[4,5,6]),([7,8],[9,10])]
        baseline=sft.collect_hidden(model,examples,pad_id=0,batch_size=1)
        with t.inference_mode():
            ids=t.tensor([[1,5,8,4]])
            model.generate(input_ids=ids,attention_mask=t.ones_like(ids),
                           max_new_tokens=1,do_sample=False,pad_token_id=0,eos_token_id=127)
        saved=model.model.rope_deltas
        self.assertIsNotNone(saved)
        batched=sft.collect_hidden(model,examples,pad_id=0,batch_size=2)
        self.assertIs(model.model.rope_deltas,saved)
        t.testing.assert_close(baseline[0],batched[0],atol=5e-6,rtol=5e-6)
        self.assertEqual(baseline[1].tolist(),batched[1].tolist())

    def test_private_teacher_fixture_and_deadline_preserve_verified_candidate(self):
        from safetensors.torch import load_file
        t=self.torch;m=self.model
        train=sft.collect_hidden(m,[([1,2],[3,4]),([5,6],[7,8])],0,batch_size=2)
        dev=sft.collect_hidden(m,[([9,10],[11,12])],0)
        with tempfile.TemporaryDirectory() as name:
            dst=Path(name)/"teacher.safetensors"
            info=sft.save_teacher_fixture(train,dst)
            self.assertFalse(info["contains_base_weights"])
            restored=load_file(str(dst))
            t.testing.assert_close(restored["features"],train[0],rtol=0,atol=0)
            self.assertTrue(t.equal(restored["target_ids"],train[1]))
        adapter=sft.make_output_adapter(32,8)
        calls=0
        def deadline(_):
            nonlocal calls
            calls+=1
            if calls>=3:raise sft.DeadlineReached("test cutoff")
        with patch.object(sft,"check_deadline",side_effect=deadline):
            result=sft.train_select(m,adapter,train,dev,steps=4,batch_tokens=4,
                                    checkpoints=(2,4),gates=(.5,1.))
        self.assertTrue(result["deadline_interrupted"])
        self.assertFalse(result["training_completed"])
        self.assertEqual(result["steps_completed"],1)
        self.assertEqual(result["chosen"]["gate"],0)
        self.assertTrue(t.equal(adapter.down.weight,t.zeros_like(adapter.down.weight)))

    def test_hook_gate_zero_and_cleanup(self):
        t=self.torch;m=self.model
        adapter=sft.make_output_adapter(32,8)
        with t.no_grad():
            adapter.down.weight.normal_(0,.05)
        baseline=runtime.probe_logits(m,[[2,4,7]])
        head=m.get_output_embeddings()
        with sft.output_adapter_hook(m,adapter,0):
            self.assertEqual(len(head._forward_pre_hooks),0)
            after=runtime.probe_logits(m,[[2,4,7]])
        self.assertTrue(runtime.compare_logits(baseline,after,atol=0,rtol=0)["passed"])
        with self.assertRaisesRegex(RuntimeError,"intentional"):
            with sft.output_adapter_hook(m,adapter,.5):
                self.assertEqual(len(head._forward_pre_hooks),1)
                altered=runtime.probe_logits(m,[[2,4,7]])
                self.assertGreater(runtime.compare_logits(baseline,altered)["max_abs"],0)
                raise RuntimeError("intentional")
        self.assertEqual(len(head._forward_pre_hooks),0)
        restored=runtime.probe_logits(m,[[2,4,7]])
        self.assertTrue(runtime.compare_logits(baseline,restored,atol=0,rtol=0)["passed"])


if __name__=="__main__":unittest.main(verbosity=2)
