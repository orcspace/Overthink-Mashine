"""Native activation inspection: bounds, actual forward hooks, transient ablation."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from overthink import activations,runtime


class InputLimitsTest(unittest.TestCase):
    def test_reject_unsafe_module_path_before_load(self):
        for name in ("model.layers.0.__dict__", "model.layers.-1.mlp",
                     "model.layers.0.mlp*", "eval()", "model.layers.0.register_forward_hook"):
            with self.assertRaisesRegex(ValueError,"exact supported"):
                activations.inspect_activations("not-a-model",[name],[2])
    def test_bounded_inputs_before_load(self):
        modules=["model.layers.0.mlp"]
        for bad in ([],[True],[-1],list(range(65))):
            with self.assertRaises(ValueError):
                activations.inspect_activations("not-a-model",modules,bad)
        with self.assertRaises(ValueError):
            activations.inspect_activations("not-a-model",modules,[2],max_samples=1025)
        for bad in ([modules[0]]*2,[f"model.layers.{i}.mlp" for i in range(5)]):
            with self.assertRaises(ValueError):
                activations.inspect_activations("not-a-model",bad,[2])
        with self.assertRaises(ValueError):
            activations.inspect_activations("not-a-model",modules,[2],source_revision="main")
    def test_vocab_projection_rejected_before_forward(self):
        class Dummy:
            class config:
                model_type="llama"
                vocab_size=10**7
            def forward(self,input_ids):raise AssertionError("forward should not run")
        with self.assertRaisesRegex(runtime.RuntimeUnavailable,"vocabulary"):
            activations._forward_logit_options(Dummy(),4)
        Dummy.config.vocab_size=524288
        with self.assertRaisesRegex(runtime.RuntimeUnavailable,"projection"):
            activations._forward_logit_options(Dummy(),64)

    def test_bounded_ablation_before_load(self):
        for ablation in (
            {"module":"model.layers.0.mlp","channels":[0,0]},
            {"module":"model.layers.0.mlp","channels":list(range(33))},
            {"module":"lm_head","channels":[0]},
            {"module":"model.layers.0.linear_attn.conv1d","channels":[1]},
        ):
            with self.assertRaises(ValueError):
                activations.inspect_activations("not-a-model",[ablation["module"]],[2],ablation=ablation)


@unittest.skipUnless(runtime.available_capabilities()["runtime_available"],
                     "Optional native model dependencies not installed")
class NativeActivationTest(unittest.TestCase):
    def setUp(self):
        import torch
        torch.set_num_threads(2)
        torch.manual_seed(2026)
        self.torch=torch

    def qwen(self):
        try:
            from transformers import Qwen3_5TextConfig,Qwen3_5ForCausalLM
        except ImportError as exc:
            self.skipTest(str(exc))
        cfg=Qwen3_5TextConfig(vocab_size=128,hidden_size=32,intermediate_size=64,
            num_hidden_layers=4,num_attention_heads=4,num_key_value_heads=2,
            head_dim=16,linear_num_key_heads=2,linear_num_value_heads=2,
            linear_key_head_dim=16,linear_value_head_dim=16,
            layer_types=["linear_attention"]*3+["full_attention"],
            max_position_embeddings=512,tie_word_embeddings=True,
            rope_parameters={"rope_type":"default","rope_theta":10000.,
                             "partial_rotary_factor":.5,"mrope_section":[1,1,2]})
        cfg._attn_implementation="eager"
        return Qwen3_5ForCausalLM(cfg).eval()

    def llama(self):
        from transformers import LlamaConfig,LlamaForCausalLM
        cfg=LlamaConfig(vocab_size=128,hidden_size=32,intermediate_size=64,
                        num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,
                        max_position_embeddings=128,tie_word_embeddings=True)
        cfg._attn_implementation="eager"
        return LlamaForCausalLM(cfg).eval()

    def test_real_qwen_hook_shapes_samples_and_ablation_no_mutation(self):
        t=self.torch
        model=self.qwen()
        modules=["model.layers.3.mlp","model.layers.3.mlp.gate_proj",
                 "model.layers.3.self_attn","model.layers.0.linear_attn"]
        weights={name:p.detach().clone() for name,p in model.named_parameters()}
        report=activations.probe_model_activations(model,modules,[2,4,7],max_samples=64,
                            ablation={"module":modules[0],"channels":[0,3]})
        self.assertEqual(report["token_count"],3)
        self.assertEqual([o["module"] for o in report["activations"]],modules)
        self.assertEqual(report["activations"][0]["shape"],[1,3,32])
        self.assertEqual(report["activations"][1]["shape"],[1,3,64])
        for o in report["activations"]:
            self.assertTrue(o["executed"])
            self.assertEqual(o["scope"],"sampled")
            self.assertEqual(o["sample_count"],64)
            self.assertEqual(o["finite_count"],64)
            self.assertEqual(o["nonfinite_count"],0)
            self.assertGreater(o["rms"],0)
            self.assertEqual(o["sample_indices"][0],0)
            self.assertEqual(o["sample_indices"][-1],o["total_elements"]-1)
        effect=report["ablation"]
        self.assertEqual(effect["channels"],[0,3])
        self.assertFalse(effect["weights_modified"])
        self.assertEqual(effect["logit_difference"]["logit_elements"],128)
        self.assertGreater(effect["logit_difference"]["max_abs"],0)
        self.assertEqual(effect["logit_difference"]["baseline_nonfinite"],0)
        for name,param in model.named_parameters():
            self.assertTrue(t.equal(param,weights[name]))
        self.assertTrue(all(not model.get_submodule(name)._forward_hooks for name in modules))
        # Restore equality of unmodified forward after transient hook removal.
        base=runtime.probe_logits(model,[[2,4,7]])
        again=runtime.probe_logits(model,[[2,4,7]])
        self.assertTrue(runtime.compare_logits(base,again,atol=0,rtol=0)["passed"])

    def test_conditional_generation_state_isolated_for_ablation(self):
        from transformers import Qwen3_5Config,Qwen3_5ForConditionalGeneration
        t=self.torch
        cfg=Qwen3_5Config(text_config=self.qwen().config.to_dict(),vision_config={
            "depth":1,"hidden_size":32,"intermediate_size":64,"num_heads":4,
            "out_hidden_size":32,"patch_size":4,"temporal_patch_size":2,
            "spatial_merge_size":2,"num_position_embeddings":16},
            image_token_id=124,video_token_id=125,vision_start_token_id=126,vision_end_token_id=127,
            tie_word_embeddings=True)
        cfg._attn_implementation="eager"
        model=Qwen3_5ForConditionalGeneration(cfg).eval()
        modules=["model.language_model.layers.3.mlp"]
        kwargs={"max_samples":32,"ablation":{"module":modules[0],"channels":[0,1]}}
        before=activations.probe_model_activations(model,modules,[2,4,7],**kwargs)
        with t.inference_mode():
            inputs=t.tensor([[1,2,3,4,5]])
            model.generate(input_ids=inputs,attention_mask=t.ones_like(inputs),
                           max_new_tokens=1,do_sample=False,pad_token_id=0,eos_token_id=127)
        saved=model.model.rope_deltas
        self.assertIsNotNone(saved)
        after=activations.probe_model_activations(model,modules,[2,4,7],**kwargs)
        self.assertIs(model.model.rope_deltas,saved)
        self.assertEqual(before["activations"][0]["sample_values"],after["activations"][0]["sample_values"])
        self.assertEqual(before["ablation"]["logit_difference"],after["ablation"]["logit_difference"])

    def test_noncontiguous_full_and_sample_statistics(self):
        t=self.torch
        raw=t.tensor([[1.,2.,float("nan")],[3.,float("inf"),4.]]).T
        self.assertFalse(raw.is_contiguous())
        report=activations._tensor_sample(raw,6,"tensor")
        self.assertEqual(report["sample_values"],[1.,3.,2.,None,None,4.])
        self.assertEqual(report["scope"],"full")
        self.assertEqual(report["nonfinite_count"],2)
        self.assertEqual(report["nan_count"],1)
        self.assertEqual(report["inf_count"],1)
        self.assertAlmostEqual(report["l2_norm"],30**.5)
        sample=activations._tensor_sample(raw,2,"tensor")
        self.assertEqual(sample["scope"],"sampled")
        self.assertEqual(sample["sample_values"],[1.,4.])
        self.assertEqual(sample["nonfinite_count"],0) # cannot infer full count

    def test_hooks_removed_when_forward_or_ablation_fails(self):
        model=self.qwen()
        names=["model.layers.0.mlp","model.layers.3.mlp"]
        with patch.object(model,"forward",side_effect=RuntimeError("forward failed")):
            with self.assertRaisesRegex(RuntimeError,"forward failed"):
                activations.probe_model_activations(model,names,[2])
        self.assertTrue(all(not model.get_submodule(n)._forward_hooks for n in names))
        # Error after first baseline forward also removes all temporary hooks.
        with self.assertRaisesRegex(ValueError,"outside observed"):
            activations.probe_model_activations(model,names,[2],
                    ablation={"module":names[0],"channels":[99]})
        self.assertTrue(all(not model.get_submodule(n)._forward_hooks for n in names))
        original=activations._run_forward
        attempts=0
        def fail_second(*args,**kwargs):
            nonlocal attempts
            attempts+=1
            if attempts==2:
                raise RuntimeError("ablation forward failed")
            return original(*args,**kwargs)
        with patch.object(activations,"_run_forward",side_effect=fail_second):
            with self.assertRaisesRegex(RuntimeError,"ablation forward failed"):
                activations.probe_model_activations(model,names,[2],
                    ablation={"module":names[0],"channels":[0]})
        self.assertTrue(all(not model.get_submodule(n)._forward_hooks for n in names))

    def test_native_lm_head_last_token_projection(self):
        model=self.llama()
        report=activations.probe_model_activations(model,["lm_head"],[2,4,7],max_samples=16)
        self.assertEqual(report["forward_logits_scope"],"last-token projection")
        self.assertEqual(report["activations"][0]["shape"],[1,1,128])
        self.assertEqual(report["activations"][0]["sample_count"],16)

    def test_exact_catalog_and_input_range(self):
        model=self.llama()
        with self.assertRaisesRegex(ValueError,"not present"):
            activations.probe_model_activations(model,["model.layers.99.mlp"],[2])
        with self.assertRaisesRegex(ValueError,"outside model vocabulary"):
            activations.probe_model_activations(model,["model.layers.0.mlp"],[128])
        model.train()
        with self.assertRaisesRegex(ValueError,"evaluation mode"):
            activations.probe_model_activations(model,["model.layers.0.mlp"],[2])
        self.assertTrue(model.training)

    def test_local_llama_catalog_and_cli_ablation(self):
        from overthink.cli import main
        model=self.llama()
        with tempfile.TemporaryDirectory() as name:
            path=Path(name)/"model"
            model.save_pretrained(path,safe_serialization=True)
            catalog=activations.list_activation_modules(path,source_revision="a"*40)
            self.assertEqual(catalog["model_type"],"llama")
            self.assertIn("model.layers.0.mlp",catalog["modules"])
            self.assertEqual(catalog["source_revision"],"a"*40)
            self.assertNotIn("__dict__",catalog["modules"])
            out=io.StringIO()
            with contextlib.redirect_stdout(out):
                code=main(["activations",str(path),"--module","model.layers.0.mlp",
                    "--token-ids","[2,4]","--max-samples","128",
                    "--ablate-module","model.layers.0.mlp","--ablate-channels","[1]"])
            self.assertEqual(code,0)
            report=json.loads(out.getvalue())
            self.assertEqual(report["activations"][0]["scope"],"full")
            self.assertEqual(report["activations"][0]["sample_count"],64)
            self.assertGreater(report["ablation"]["logit_difference"]["max_abs"],0)
            self.assertFalse(report["remote_code"])

    def test_grouped_derivative_actual_expert_hook_and_uncalled_branch(self):
        from overthink.surgery import apply_operations
        model=self.qwen()
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            base=root/"base"; model.save_pretrained(base,safe_serialization=True)
            derivative=root/"candidate.safetensors"
            apply_operations(base,[{"op":"grouped_moe","prefix":"model.language_model.layers.3.mlp",
                "groups":4,"copies":2}],derivative)
            mods=["model.layers.3.mlp.experts.0.0","model.layers.3.mlp.experts.0.1"]
            report=activations.inspect_activations(derivative,mods,[2,4,7],base_model_dir=base,
                                                    max_samples=32)
            self.assertEqual(report["derivative_kind"],"grouped_moe")
            self.assertTrue(report["candidate_sha256"])
            self.assertTrue(report["activations"][0]["executed"])
            self.assertFalse(report["activations"][1]["executed"])
            self.assertEqual(report["activations"][1]["calls"],0)


if __name__=="__main__":
    unittest.main(verbosity=2)
