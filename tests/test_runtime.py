"""Tests for optional runtime and HF import. No tests download weights."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from overthink import runtime


class DownloadPolicyTest(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)
        self.cached=self.root/"cache"
        self.cached.mkdir()
        (self.cached/"config.json").write_text('{"model_type":"qwen3_5_text"}')
        (self.cached/"model.safetensors").write_bytes(b"fake")
        (self.cached/"model.bin").write_bytes(b"unsafe")
        (self.cached/"custom.py").write_text("raise Exception('must not execute')")
        self.sha="a"*40

    def tearDown(self):
        self.temp.cleanup()

    def test_requires_full_revision_and_safe_repo(self):
        for repo,revision in [("repo","a"*40),("../repo","a"*40),
                              ("Qwen/model","main"),("Qwen/model","a"*7)]:
            with self.assertRaises(ValueError):
                runtime.download_hf(repo,revision,self.root/"model")
        self.assertFalse((self.root/"model").exists())

    def test_local_only_import_filters_files_and_preserves_cache(self):
        seen={}
        def snapshot_download(**kwargs):
            seen.update(kwargs)
            return self.cached
        fake=SimpleNamespace(snapshot_download=snapshot_download)
        with patch.object(runtime,"_require",return_value=fake):
            result=runtime.download_hf("Qwen/model",self.sha,self.root/"import")
        self.assertTrue(seen["local_files_only"])
        self.assertFalse(seen["token"])
        self.assertEqual(seen["revision"],self.sha)
        self.assertEqual(set(result["files"]),{"config.json","model.safetensors"})
        self.assertTrue((self.cached/"model.bin").exists())
        self.assertEqual(result["model_type"],"qwen3_5_text")
        with self.assertRaises(FileExistsError):
            runtime.download_hf("Qwen/model",self.sha,self.root/"import")

    def test_online_head_size_guard_before_download(self):
        repo=SimpleNamespace(sha=self.sha,siblings=[
            SimpleNamespace(rfilename="config.json",size=30),
            SimpleNamespace(rfilename="model.safetensors",size=1000)])
        fake=SimpleNamespace(HfApi=lambda:SimpleNamespace(model_info=lambda *a,**k:repo),
                             hf_hub_download=lambda **kwargs:self.fail("download after size refusal"))
        with patch.object(runtime,"_require",return_value=fake):
            with self.assertRaisesRegex(ValueError,"exceeds"):
                runtime.download_hf("Qwen/model",self.sha,self.root/"import",False,50)
        self.assertFalse((self.root/"import").exists())

    def test_online_filters_unapproved_files_and_verifies_pin(self):
        approved=["config.json","model.safetensors"]
        files=[SimpleNamespace(rfilename=n,size=(self.cached/n).stat().st_size)
               for n in approved+["custom.py","model.bin"]]
        repo=SimpleNamespace(sha=self.sha,siblings=files)
        calls=[]
        def download(**kw):
            calls.append(kw)
            return str(self.cached/kw["filename"])
        fake=SimpleNamespace(HfApi=lambda:SimpleNamespace(model_info=lambda *a,**k:repo),
                             hf_hub_download=download)
        with patch.object(runtime,"_require",return_value=fake):
            result=runtime.download_hf("Qwen/model",self.sha,self.root/"import",False)
            self.assertEqual(set(result["files"]),set(approved))
            self.assertTrue(all(c["revision"]==self.sha and c["token"] is False
                                and c["local_files_only"] is False for c in calls))
            repo.sha="b"*40
            with self.assertRaisesRegex(ValueError,"does not match"):
                runtime.download_hf("Qwen/model",self.sha,self.root/"other",False)

    def test_checkpoint_rejects_unsafe_index(self):
        (self.cached/"model.safetensors.index.json").write_text(
          '{"weight_map":{"x":"../unsafe.bin"}}')
        with self.assertRaisesRegex(ValueError,"unsafe"):
            runtime._checkpoint_info(self.cached)

    def test_strict_bounded_json_and_index_values(self):
        config=self.cached/"config.json"
        for bad in ('{"model_type":"qwen2","model_type":"qwen3_5"}',
                    '{"model_type":"qwen2","bad":NaN}','{"model_type":"qwen2","bad":1e999}'):
            config.write_text(bad)
            with self.assertRaises(ValueError):
                runtime._checkpoint_info(self.cached)
        config.write_text('{"model_type":"qwen3_5_text"}')
        (self.cached/"model.safetensors.index.json").write_text('{"weight_map":{"x":[]}}')
        with self.assertRaisesRegex(ValueError,"filenames"):
            runtime._checkpoint_info(self.cached)
        with self.assertRaisesRegex(ValueError,"oversized|Oversized"):
            runtime._safe_json(config,max_bytes=5)

    def test_reject_adapter_config_indirection(self):
        (self.cached/"adapter_config.json").write_text('{"base_model_name_or_path":"other/model"}')
        with self.assertRaisesRegex(ValueError,"Adapter configs"):
            runtime._checkpoint_info(self.cached)

    def test_runtime_capabilities_do_not_eagerly_load_models(self):
        caps=runtime.available_capabilities()
        self.assertTrue(caps["local_only_default"])
        self.assertFalse(caps["remote_code"])
        self.assertFalse(caps["pickle"])


@unittest.skipUnless(runtime.available_capabilities()["runtime_available"],
                     "Optional torch/transformers/safetensors not installed")
class NativeRuntimeTest(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch=torch
        torch.manual_seed(41)
        torch.set_num_threads(2)

    def tiny_model(self):
        try:
            from transformers import Qwen3_5TextConfig,Qwen3_5ForCausalLM
        except (ImportError,AttributeError) as exc:
            self.skipTest(f"Native Qwen3.5 classes unavailable: {exc}")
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

    def test_fresh_text_probe_after_conditional_generation(self):
        from transformers import Qwen3_5Config,Qwen3_5ForConditionalGeneration
        torch=self.torch
        text=self.tiny_model().config.to_dict()
        cfg=Qwen3_5Config(text_config=text,vision_config={"depth":1,"hidden_size":32,
            "intermediate_size":64,"num_heads":4,"out_hidden_size":32,
            "patch_size":4,"temporal_patch_size":2,"spatial_merge_size":2,"num_position_embeddings":16},
            image_token_id=124,video_token_id=125,vision_start_token_id=126,vision_end_token_id=127,
            tie_word_embeddings=True)
        cfg._attn_implementation="eager"
        model=Qwen3_5ForConditionalGeneration(cfg).eval()
        ids=[[1,2,5,7],[3,4,6]]
        before=runtime.probe_logits(model,ids)
        with torch.inference_mode():
            inputs=torch.tensor([[1,2,3,4,5]])
            model.generate(input_ids=inputs,attention_mask=torch.ones_like(inputs),
                max_new_tokens=1,do_sample=False,pad_token_id=0,eos_token_id=127)
        self.assertIsNotNone(model.model.rope_deltas)
        saved=model.model.rope_deltas
        after=runtime.probe_logits(model,ids)
        self.assertIs(model.model.rope_deltas,saved)
        self.assertTrue(runtime.compare_logits(before,after)["passed"])

    def test_model_probe_and_eight_group_conversion(self):
        model=self.tiny_model()
        before=runtime.probe_logits(model)
        count=runtime._parameter_count(model)
        names=runtime.convert_runtime_model(model,[3],groups=8,copies=2)
        self.assertEqual(names,["model.layers.3.mlp"])
        # 3 * H * I extra clone weights, 16 * H router, 1 scalar loop
        self.assertEqual(runtime._parameter_count(model)-count,3*32*64+16*32+1)
        report=runtime.compare_logits(before,runtime.probe_logits(model))
        self.assertTrue(report["passed"],report)
        self.assertEqual(report["check_count"],4)
        module=model.get_submodule(names[0])
        # At initial all-zero route scores, only first groups survive; this
        # is deliberately NOT a function-preserving edit.
        module.active_groups=4
        altered=runtime.probe_logits(model)
        changed=runtime.compare_logits(before,altered,atol=1e-8,rtol=1e-8)
        self.assertFalse(changed["passed"])

    def test_surgery_export_manifest_load_and_real_cached_decode(self):
        from overthink.surgery import apply_operations
        model=self.tiny_model()
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            base=root/"base"
            model.save_pretrained(base,safe_serialization=True)
            candidate=root/"derived.safetensors"
            result=apply_operations(base,[{"op":"grouped_moe","prefix":"model.language_model.layers.3.mlp",
                         "groups":8,"copies":2}],candidate)
            self.assertTrue(candidate.is_file())
            self.assertFalse(result["runtime_compatible"]) # standard loader cannot infer graph
            introspection=runtime.inspect_runtime(base)
            self.assertTrue(introspection["loaded"])
            report=runtime.validate_runtime(base,candidate,base_model_dir=base)
            self.assertTrue(report["passed"],report)
            self.assertEqual(report["check_count"],4)
            self.assertEqual(report["added_parameters"],3*32*64+16*32+1)
            self.assertEqual(runtime.inspect_runtime(candidate,base_model_dir=base)["grouped_moe"],True)

            # Same-sized weights but divergent native config cannot masquerade
            # as the source checkpoint on which the derivative was based.
            wrong=root/"wrong-config"
            shutil.copytree(base,wrong)
            config_file=wrong/"config.json"
            cfg=json.loads(config_file.read_text())
            cfg["rms_norm_eps"]=0.0001
            config_file.write_text(json.dumps(cfg))
            with self.assertRaisesRegex(ValueError,"config fingerprint"):
                runtime.inspect_runtime(candidate,base_model_dir=wrong)
            # Same filename/size but different bytes are also rejected.
            weight=next(wrong.glob("*.safetensors"))
            with weight.open("r+b") as raw:
                raw.seek(-1,2); value=raw.read(1); raw.seek(-1,2); raw.write(bytes([value[0]^1]))
            with self.assertRaisesRegex(ValueError,"Source fingerprint"):
                runtime.inspect_runtime(candidate,base_model_dir=wrong)

            # Tampered manifest is rejected before model instantiation.
            sidecar=Path(str(candidate)+".manifest.json")
            d=json.loads(sidecar.read_text())
            d["output_sha256"]="0"*64
            sidecar.write_text(json.dumps(d))
            with self.assertRaisesRegex(ValueError,"SHA-256"):
                runtime.inspect_runtime(candidate,base_model_dir=base)


    def test_value_edit_candidate_numerically_detected(self):
        from overthink.surgery import apply_operations
        model=self.tiny_model()
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            base=root/"base"
            model.save_pretrained(base,safe_serialization=True)
            candidate=root/"value-edit.safetensors"
            # A shape-preserving edit is a loadable graph but need not retain
            # the dense function. Compare actual logits rather than metadata.
            apply_operations(base,[{"op":"scale","tensor":
                "model.language_model.layers.3.mlp.down_proj.weight","factor":0.0}],candidate)
            report=runtime.validate_runtime(base,candidate,base_model_dir=base,
                                           atol=1e-8,rtol=1e-8)
            self.assertFalse(report["passed"])
            self.assertEqual(report["added_parameters"],0)
            cast=root/"cast.safetensors"
            apply_operations(base,[{"op":"cast_dtype","tensor":
                "model.language_model.layers.3.mlp.down_proj.weight","dtype":"BF16"}],cast)
            cast_report=runtime.validate_runtime(base,cast,base_model_dir=base)
            self.assertEqual(cast_report["check_count"],4)
            self.assertEqual(cast_report["added_parameters"],0)


    def test_backend_guard_and_sdpa_native(self):
        model=self.tiny_model()
        with tempfile.TemporaryDirectory() as name:
            base=Path(name)/"base"
            model.save_pretrained(base,safe_serialization=True)
            with self.assertRaisesRegex(runtime.RuntimeUnavailable,"CUDA"):
                runtime.inspect_runtime(base,attention_backend="flash_attention_2")
            loaded,info=runtime.load_runtime(base,attention_backend="sdpa")
            self.assertEqual(info["attention_backend"],"sdpa")
            result=runtime.probe_logits(loaded)
            self.assertEqual(len(result),2)


if __name__=="__main__":
    unittest.main(verbosity=2)
