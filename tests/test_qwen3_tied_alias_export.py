"""Tied-alias export exact bytes/no-overwrite tests without native ML load."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'experiments'))
from qwen3_tied_alias_export import export_tied_alias,sha_file,EMBED,ALIAS,WEIGHTS,MANIFEST
from overthink import modelio,runtime

class TiedAliasExportTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
    def fixture(self,*,match=True,tied=True):
        src=self.root/'source';src.mkdir();shape=[5,3];raw=np.arange(15,dtype='<u2').tobytes();other=np.arange(3,dtype='<f4').tobytes()
        b=raw if match else raw[:-2]+b'\xff\xff'
        modelio.write_safetensors(src/WEIGHTS,[(EMBED,'BF16',shape,raw),(ALIAS,'BF16',shape,b),('model.norm.weight','F32',[3],other)],metadata={'format':'pt'})
        (src/'config.json').write_text(json.dumps({'model_type':'qwen3','tie_word_embeddings':tied,'vocab_size':5,'hidden_size':3}))
        (src/'tokenizer_config.json').write_text('{"fixture":true}')
        return src,raw,other
    def test_alias_only_export_matches_every_retained_byte(self):
        source,raw,other=self.fixture();before=sha_file(source/WEIGHTS);dest=self.root/'derivative'
        report=export_tied_alias(source,dest,before)
        self.assertEqual(report['removed_tensor'],ALIAS);self.assertEqual(report['removed_elements'],15)
        self.assertEqual(report['retained_tensors_verified_byte_exact'],2)
        self.assertEqual(modelio.raw_tensor(dest,EMBED)[2],raw);self.assertEqual(modelio.raw_tensor(dest,'model.norm.weight')[2],other)
        self.assertEqual({t['name'] for t in modelio.inspect_model(dest)['tensors']},{EMBED,'model.norm.weight'})
        self.assertEqual(sha_file(source/WEIGHTS),before)
        self.assertEqual((dest/'config.json').read_bytes(),(source/'config.json').read_bytes())
        self.assertEqual((dest/'tokenizer_config.json').read_bytes(),(source/'tokenizer_config.json').read_bytes())
        self.assertEqual(json.loads((dest/MANIFEST).read_text()),report)
        self.assertEqual(report['derivative_weight_sha256'],sha_file(dest/WEIGHTS));self.assertTrue(report['source_unchanged'])
        with self.assertRaises(ValueError):export_tied_alias(source,dest,before)
        with self.assertRaises(ValueError):export_tied_alias(source,source/'nested',before)
        self.assertEqual(sha_file(dest/WEIGHTS),report['derivative_weight_sha256'])
    def test_unequal_payload_fails_closed(self):
        source,_,_=self.fixture(match=False);dest=self.root/'derivative';before=sha_file(source/WEIGHTS)
        with self.assertRaisesRegex(ValueError,'payload SHA differs'):export_tied_alias(source,dest)
        self.assertFalse(dest.exists());self.assertEqual(sha_file(source/WEIGHTS),before)
    def test_config_requires_explicit_tie(self):
        source,_,_=self.fixture(tied=False);dest=self.root/'derivative'
        with self.assertRaisesRegex(ValueError,'explicitly declare tied'):export_tied_alias(source,dest)
        self.assertFalse(dest.exists())
    def test_wrong_pin_refused(self):
        source,_,_=self.fixture();dest=self.root/'derivative'
        with self.assertRaisesRegex(ValueError,'Pinned source SHA mismatch'):export_tied_alias(source,dest,'0'*64)
        self.assertFalse(dest.exists())


@unittest.skipUnless(runtime.available_capabilities()['runtime_available'],'Optional native runtime')
class NativeTinyTiedAliasTest(unittest.TestCase):
    def test_standalone_native_loader_ties_missing_serialized_alias(self):
        import torch
        from transformers import Qwen3Config,Qwen3ForCausalLM
        from safetensors.torch import save_file
        torch.manual_seed(31);torch.set_num_threads(2)
        cfg=Qwen3Config(vocab_size=64,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
                       num_attention_heads=4,num_key_value_heads=2,head_dim=8,tie_word_embeddings=True,
                       max_position_embeddings=128)
        cfg._attn_implementation='eager';original=Qwen3ForCausalLM(cfg).eval()
        self.assertIs(original.model.embed_tokens.weight,original.lm_head.weight)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);src=root/'source';src.mkdir();dst=root/'dedup'
            cfg.save_pretrained(src)
            # Deliberately serialize both identical tied tensors as independent
            # storage to reproduce official duplicate-alias checkpoint layout.
            save_file({k:v.detach().cpu().clone().contiguous() for k,v in original.state_dict().items()},str(src/WEIGHTS))
            report=export_tied_alias(src,dst)
            self.assertEqual(report['removed_elements'],64*32)
            native,_=runtime.load_runtime(dst,device='cpu',dtype='float32')
            self.assertIs(native.model.embed_tokens.weight,native.lm_head.weight)
            self.assertEqual(runtime._parameter_count(native),runtime._parameter_count(original))
            before=runtime.probe_logits(original,[[1,2,3],[4,5]])
            after=runtime.probe_logits(native,[[1,2,3],[4,5]])
            self.assertTrue(runtime.compare_logits(before,after,atol=1e-6,rtol=1e-6)['passed'])

if __name__=='__main__':unittest.main()
