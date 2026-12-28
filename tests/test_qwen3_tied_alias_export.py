"""Tied-alias export exact bytes/no-overwrite tests without native ML load."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'experiments'))
from qwen3_tied_alias_export import export_tied_alias,sha_file,EMBED,ALIAS,WEIGHTS,MANIFEST
from overthink import modelio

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

if __name__=='__main__':unittest.main()
