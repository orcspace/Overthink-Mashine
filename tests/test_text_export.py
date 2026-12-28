import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from overthink import modelio,runtime
from overthink.text_export import export


class TextExportTests(unittest.TestCase):
    def fixture(self,root):
        src=root/"source";src.mkdir()
        cfg={"model_type":"qwen3_5","text_config":{"model_type":"qwen3_5_text","tie_word_embeddings":True,
             "num_hidden_layers":1,"hidden_size":4,"vocab_size":8,"intermediate_size":8,"mtp_num_hidden_layers":1}}
        (src/"config.json").write_text(json.dumps(cfg))
        (src/"tokenizer_config.json").write_text('{}')
        items=[]
        for name,shape in [
            ("model.language_model.embed_tokens.weight",[8,4]),
            ("model.language_model.norm.weight",[4]),
            ("model.language_model.layers.0.mlp.gate_proj.weight",[8,4]),
            ("model.language_model.layers.0.mlp.up_proj.weight",[8,4]),
            ("model.language_model.layers.0.mlp.down_proj.weight",[4,8]),
            ("model.visual.patch_embed.weight",[3,4]),("mtp.fc.weight",[4,4])]:
            a=np.arange(np.prod(shape),dtype='<f4').reshape(shape)
            items.append((name,"F32",shape,a.tobytes()))
        modelio.write_safetensors(src/"model.safetensors",items)
        return src

    def test_exact_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);src=self.fixture(root);out=root/"text"
            r=export(src,out,revision="a"*40)
            self.assertTrue(r["all_kept_payloads_byte_exact"])
            self.assertEqual(r["verified_payloads"],5)
            self.assertEqual(r["text_parameters"],8*4+4+3*8*4)
            self.assertEqual(r["removed_parameters"],3*4+4*4)
            self.assertEqual(modelio.raw_tensor(out,"model.embed_tokens.weight")[2],
                             modelio.raw_tensor(src,"model.language_model.embed_tokens.weight")[2])
            cfg=json.loads((out/"config.json").read_text())
            self.assertEqual(cfg["model_type"],"qwen3_5_text")
            self.assertEqual(cfg["mtp_num_hidden_layers"],0)
            self.assertTrue((out/"tokenizer_config.json").is_file())
            with self.assertRaises(FileExistsError): export(src,out)
            with self.assertRaises(FileExistsError): export(src,src/"inner")
            self.assertTrue((src/"model.safetensors").is_file())

    def test_unknown_family_rejected_without_destination(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);src=self.fixture(root);out=root/"text"
            (src/"model.safetensors").unlink()
            modelio.write_safetensors(src/"model.safetensors",[("custom.weight","F32",[1],b'\0'*4)])
            with self.assertRaises(ValueError):export(src,out)
            self.assertFalse(out.exists())


@unittest.skipUnless(runtime.available_capabilities()["runtime_available"],"optional native runtime")
class NativeTextExportTest(unittest.TestCase):
    def test_real_tiny_conditional_and_text_only_parity(self):
        import torch
        from transformers import Qwen3_5Config,Qwen3_5TextConfig,Qwen3_5ForConditionalGeneration
        torch.manual_seed(2026);torch.set_num_threads(2)
        cfg=Qwen3_5TextConfig(vocab_size=128,hidden_size=32,intermediate_size=64,
            num_hidden_layers=4,num_attention_heads=4,num_key_value_heads=2,
            head_dim=16,linear_num_key_heads=2,linear_num_value_heads=2,
            linear_key_head_dim=16,linear_value_head_dim=16,
            layer_types=["linear_attention"]*3+["full_attention"],
            max_position_embeddings=512,tie_word_embeddings=True,
            rope_parameters={"rope_type":"default","rope_theta":10000.,
                             "partial_rotary_factor":.5,"mrope_section":[1,1,2]})
        full_cfg=Qwen3_5Config(text_config=cfg.to_dict(),vision_config={
            "depth":1,"hidden_size":32,"intermediate_size":64,"num_heads":4,
            "out_hidden_size":32,"patch_size":4,"temporal_patch_size":2,
            "spatial_merge_size":2,"num_position_embeddings":16},
            image_token_id=124,video_token_id=125,vision_start_token_id=126,vision_end_token_id=127,
            tie_word_embeddings=True)
        full_cfg._attn_implementation="eager"
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);src=root/"source";out=root/"text"
            full=Qwen3_5ForConditionalGeneration(full_cfg).eval()
            full.save_pretrained(src,safe_serialization=True)
            before=runtime.probe_logits(full,[[2,4,7],[3,5]])
            r=export(src,out)
            self.assertTrue(r["all_kept_payloads_byte_exact"])
            model,info=runtime._load_dense(out,"cpu","float32","eager")
            self.assertEqual(info["model_type"],"qwen3_5_text")
            self.assertEqual(sum(p.numel() for p in model.parameters()),r["text_parameters"])
            after=runtime.probe_logits(model,[[2,4,7],[3,5]])
            checked=runtime.compare_logits(before,after,atol=1e-5,rtol=1e-5)
            self.assertTrue(checked["passed"],checked)

if __name__=="__main__":unittest.main()
