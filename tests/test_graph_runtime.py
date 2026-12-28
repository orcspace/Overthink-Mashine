"""Tiny native graph materialization tests. Never downloads models."""
import json
from pathlib import Path
import tempfile
import unittest

from overthink import graph_runtime,runtime,surgery,modelio


class GraphPolicyTest(unittest.TestCase):
    def test_capability_scope(self):
        caps=graph_runtime.available_graph_capabilities()
        self.assertIn("llama",caps["supported_model_types"])
        self.assertIn("compact_ffn",caps["operations"])
        self.assertNotIn("grouped_moe",caps["operations"])


@unittest.skipUnless(runtime.available_capabilities()["runtime_available"],"Optional native ML dependencies not installed")
class NativeGraphTest(unittest.TestCase):
    def setUp(self):
        import torch
        torch.manual_seed(13)
        torch.set_num_threads(2)
        self.torch=torch
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def qwen(self):
        try:
            from transformers import Qwen3_5TextConfig,Qwen3_5ForCausalLM
        except (ImportError,AttributeError) as e:
            self.skipTest(f"Native Qwen unavailable: {e}")
        cfg=Qwen3_5TextConfig(vocab_size=128,hidden_size=32,intermediate_size=64,
            num_hidden_layers=4,num_attention_heads=4,num_key_value_heads=2,
            head_dim=16,linear_num_key_heads=2,linear_num_value_heads=2,
            linear_key_head_dim=16,linear_value_head_dim=16,
            layer_types=["linear_attention","linear_attention","linear_attention","full_attention"],
            max_position_embeddings=512,tie_word_embeddings=True,
            rope_parameters={"rope_type":"default","rope_theta":10000.,
                             "partial_rotary_factor":.5,"mrope_section":[1,1,2]})
        cfg._attn_implementation="eager"
        return Qwen3_5ForCausalLM(cfg).eval()

    def llama(self):
        from transformers import LlamaConfig,LlamaForCausalLM
        cfg=LlamaConfig(vocab_size=128,hidden_size=32,intermediate_size=64,num_hidden_layers=3,
                        num_attention_heads=4,num_key_value_heads=2,
                        max_position_embeddings=512,tie_word_embeddings=True)
        cfg._attn_implementation="eager"
        return LlamaForCausalLM(cfg).eval()

    def base(self,model):
        base=self.root/"base"
        model.save_pretrained(base,safe_serialization=True)
        names=[t["name"] for t in modelio.inspect_model(base)["tensors"]]
        name=next(n for n in names if n.endswith(".layers.0.mlp.gate_proj.weight"))
        return base,name.split(".0.mlp.gate_proj.weight")[0]

    def test_native_qwen_layer_drop_clone_swap_compact_and_cache(self):
        original=self.qwen()
        base,prefix=self.base(original)
        original_config=(base/"config.json").read_bytes()
        c=self.root/"qwen.safetensors"
        ops=[
            {"op":"layer_swap","prefix":prefix,"a":0,"b":3},
            {"op":"layer_drop","prefix":prefix,"index":2},
            {"op":"compact_ffn","prefix":prefix+".1.mlp","width":40},
            {"op":"layer_clone","prefix":prefix,"index":1,"insert_at":3},
        ]
        surgery.apply_operations(base,ops,c)
        model,info=graph_runtime.load_graph_runtime(c,base)
        self.assertEqual(info["layer_count"],4)
        self.assertEqual(info["layer_types"],["full_attention","linear_attention","linear_attention","linear_attention"])
        self.assertEqual(info["layer_intermediate_sizes"],{"0":64,"1":40,"2":64,"3":40})
        self.assertEqual(model.model.layers[1].mlp.gate_proj.weight.shape,(40,32))
        self.assertEqual(model.model.layers[3].mlp.down_proj.weight.shape,(32,40))
        self.assertTrue(model.lm_head.weight is model.model.embed_tokens.weight)
        self.assertEqual((base/"config.json").read_bytes(),original_config)
        probe=graph_runtime._cache_probe(model,[[1,5,9,13]],steps=3)
        self.assertTrue(probe["passed"],probe)
        old=runtime.probe_logits(original,[[1,5,9,13]])
        new=runtime.probe_logits(model,[[1,5,9,13]])
        self.assertFalse(runtime.compare_logits(old,new)["passed"]) # non-preserving graph expected
        self.assertEqual(probe["check_count"],4)

    def test_native_llama_layer_reorder_drop_compact_and_cache(self):
        original=self.llama()
        base,prefix=self.base(original)
        c=self.root/"llama.safetensors"
        surgery.apply_operations(base,[
            {"op":"layer_reorder","prefix":prefix,"order":[2,0,1]},
            {"op":"layer_drop","prefix":prefix,"index":1},
            {"op":"compact_ffn","prefix":prefix+".0.mlp","indices":list(range(32,64))},
        ],c)
        report=graph_runtime.validate_graph_execution(c,base,[[1,4,5,6]],steps=3)
        self.assertTrue(report["passed"],report)
        self.assertEqual(report["layer_count"],2)
        self.assertEqual(report["layer_intermediate_sizes"],{"0":32,"1":64})
        self.assertEqual(report["check_count"],4)
        self.assertEqual(report["runtime_validation"],"cache_consistency_passed")
        self.assertEqual(report["parity_with_original"],"not_expected_for_structural_edits")

    def test_native_qwen_full_text_only_probe_and_vision_unchanged(self):
        from transformers import Qwen3_5Config,Qwen3_5ForConditionalGeneration
        text=self.qwen().config.to_dict()
        config=Qwen3_5Config(text_config=text,vision_config={"depth":1,"hidden_size":32,
            "intermediate_size":64,"num_heads":4,"out_hidden_size":32,
            "patch_size":4,"temporal_patch_size":2,"spatial_merge_size":2,"num_position_embeddings":16},
            image_token_id=124,video_token_id=125,vision_start_token_id=126,vision_end_token_id=127,
            tie_word_embeddings=True)
        config._attn_implementation="eager"
        model=Qwen3_5ForConditionalGeneration(config).eval()
        base,prefix=self.base(model)
        candidate=self.root/"full.safetensors"
        surgery.apply_operations(base,[
            {"op":"layer_drop","prefix":prefix,"index":1},
            {"op":"compact_ffn","prefix":prefix+".0.mlp","width":32}],candidate)
        graph,info=graph_runtime.load_graph_runtime(candidate,base)
        self.assertEqual(info["layer_count"],3)
        self.assertEqual(info["layer_intermediate_sizes"]["0"],32)
        vision_before={k:v for k,v in model.state_dict().items() if "visual." in k}
        vision_after={k:v for k,v in graph.state_dict().items() if "visual." in k}
        self.assertTrue(vision_before)
        self.assertEqual(set(vision_before),set(vision_after))
        self.assertTrue(all(self.torch.equal(v,vision_after[k]) for k,v in vision_before.items()))
        result=graph_runtime._cache_probe(graph,[[1,8,11]],steps=2)
        self.assertTrue(result["passed"],result)

    def test_native_bfloat_source_requested_float32_actual_dtype(self):
        from transformers import Qwen3_5Config,Qwen3_5ForConditionalGeneration
        text=self.qwen().config.to_dict()
        text["dtype"]="bfloat16"
        config=Qwen3_5Config(text_config=text,vision_config={"depth":1,"hidden_size":32,
            "intermediate_size":64,"num_heads":4,"out_hidden_size":32,
            "patch_size":4,"temporal_patch_size":2,"spatial_merge_size":2,"num_position_embeddings":16,
            "dtype":"bfloat16"},
            image_token_id=124,video_token_id=125,vision_start_token_id=126,vision_end_token_id=127,
            tie_word_embeddings=True,dtype="bfloat16")
        config._attn_implementation="eager"
        model=Qwen3_5ForConditionalGeneration(config).eval().to(self.torch.bfloat16)
        base,prefix=self.base(model)
        candidate=self.root/"bf16-source.safetensors"
        surgery.apply_operations(base,[{"op":"layer_drop","prefix":prefix,"index":1}],candidate)
        graph,info=graph_runtime.load_graph_runtime(candidate,base,dtype="float32")
        self.assertEqual(info["actual_floating_parameter_dtypes"],["float32"])
        self.assertTrue(all(p.dtype==self.torch.float32 for p in graph.parameters() if p.is_floating_point()))
        result=graph_runtime._cache_probe(graph,[[1,8,11],[2,4,7,9]],steps=3)
        self.assertTrue(result["passed"],result)

    def test_native_qwen2_and_qwen3_graph(self):
        import transformers as tf
        for kind in ("Qwen2","Qwen3"):
            with self.subTest(kind=kind):
                cfg_cls=getattr(tf,kind+"Config",None)
                cls=getattr(tf,kind+"ForCausalLM",None)
                if not cfg_cls or not cls:
                    continue
                cfg=cfg_cls(vocab_size=128,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
                            num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=512,
                            tie_word_embeddings=True)
                cfg._attn_implementation="eager"
                model=cls(cfg).eval()
                base=self.root/kind
                model.save_pretrained(base,safe_serialization=True)
                c=self.root/(kind+".safetensors")
                surgery.apply_operations(base,[
                    {"op":"layer_swap","prefix":"model.layers","a":0,"b":1},
                    {"op":"compact_ffn","prefix":"model.layers.0.mlp","width":32}],c)
                result=graph_runtime.validate_graph_execution(c,base,[[2,4,8]],steps=2)
                self.assertTrue(result["passed"],result)
                self.assertEqual(result["layer_intermediate_sizes"],{"0":32,"1":64})

    def test_tampered_graph_manifest_rejected(self):
        base,prefix=self.base(self.llama())
        c=self.root/"bad.safetensors"
        r=surgery.apply_operations(base,[{"op":"layer_drop","prefix":prefix,"index":1}],c)
        m=Path(r["manifest_path"])
        manifest=json.loads(m.read_text())
        manifest["graph_edits"][0]["final_count"]=100
        m.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError,"graph_edits"):
            graph_runtime.inspect_graph_runtime(c,base)

    def test_mixed_moe_rejected(self):
        base,prefix=self.base(self.qwen())
        c=self.root/"mix.safetensors"
        surgery.apply_operations(base,[
            {"op":"layer_drop","prefix":prefix,"index":0},
            {"op":"grouped_moe","prefix":prefix+".0.mlp","groups":4,"copies":2}],c)
        with self.assertRaisesRegex(runtime.RuntimeUnavailable,"mixed"):
            graph_runtime.inspect_graph_runtime(c,base)


if __name__=="__main__":
    unittest.main()
