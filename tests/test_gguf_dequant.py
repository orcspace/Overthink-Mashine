import json, struct, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from overthink import modelio, surgery


def write_gguf(path,shape,kind,payload):
    name=b'weight';header=b'GGUF'+struct.pack('<IQQ',3,1,0)
    header+=struct.pack('<Q',len(name))+name+struct.pack('<I',len(shape))
    header+=b''.join(struct.pack('<Q',d) for d in reversed(shape))+struct.pack('<IQ',kind,0)
    header+=bytes((-len(header))%32);Path(path).write_bytes(header+payload)
    return len(header)


def fp16(value):return struct.pack('<e',value)

class QuantizedGGUFTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.p=Path(self.tmp.name)/'weights.gguf'
    def test_q4_0_nibbles_negative_scale_and_cross_row(self):
        packed=bytes(j|((15-j)<<4) for j in range(16))
        payload=fp16(.5)+packed+fp16(-2.)+packed
        start=write_gguf(self.p,[2,32],2,payload)
        codes=np.r_[np.arange(16),np.arange(15,-1,-1)]-8
        expected=np.r_[.5*codes,-2*codes]
        info=modelio.inspect_model(self.p);t=info['tensors'][0]
        self.assertFalse(info['editable']);self.assertTrue(info['quantized']);self.assertTrue(t['quantized']);self.assertTrue(t['readable']);self.assertTrue(t['approximate']);self.assertTrue(t['exact_bytes']);self.assertEqual(t['nbytes'],36)
        v=modelio.tensor_view(self.p,'weight',0,64);np.testing.assert_array_equal(v['values'],expected);self.assertTrue(v['approximate']);self.assertEqual(v['value_dtype'],'F32');self.assertEqual(v['blocks_read'],2)
        with patch.object(modelio,'_read_exact',wraps=modelio._read_exact) as read:
            v=modelio.tensor_view(self.p,'weight',33,1);np.testing.assert_array_equal(v['values'],expected[33:34]);self.assertEqual(v['compressed_bytes_read'],18);read.assert_called_once();self.assertEqual(read.call_args.args[1:],(start+18,18))
        with patch.object(modelio,'_read_exact',wraps=modelio._read_exact) as read:
            v=modelio.tensor_view(self.p,'weight',30,5);np.testing.assert_array_equal(v['values'],expected[30:35]);self.assertEqual(v['compressed_bytes_read'],36);read.assert_called_once();self.assertEqual(read.call_args.args[1:],(start,36))
        with patch.object(modelio,'_read_exact',side_effect=AssertionError('zero sample must not read')):
            v=modelio.tensor_view(self.p,'weight',64,1);self.assertEqual(v['count'],0);self.assertEqual(v['blocks_read'],0)
        with self.assertRaises(ValueError): modelio.read_tensor(self.p,'weight')
        with self.assertRaises(ValueError): modelio.raw_tensor(self.p,'weight')
        with self.assertRaises(ValueError): surgery.dry_run(self.p,[{'op':'zero','tensor':'weight'}])
    def test_q4_1_scale_and_minimum(self):
        packed=bytes((15-j)|(j<<4) for j in range(16));write_gguf(self.p,[32],3,fp16(.25)+fp16(-1.5)+packed)
        expected=.25*np.r_[np.arange(15,-1,-1),np.arange(16)]-1.5
        np.testing.assert_array_equal(modelio.tensor_view(self.p,'weight',0,32)['values'],expected)
        self.assertEqual(modelio.tensor_view(self.p,'weight',15,3)['compressed_bytes_read'],20)
    def test_q8_0_signed_scale(self):
        values=np.array([-128,-127,-1,0,1,127]+list(range(-13,13)),dtype=np.int8)
        self.assertEqual(len(values),32);write_gguf(self.p,[32],8,fp16(-.5)+values.tobytes())
        v=modelio.tensor_view(self.p,'weight',0,32);np.testing.assert_array_equal(v['values'],values.astype(np.float32)*-.5);self.assertEqual(v['compressed_bytes_read'],34)
    def test_bad_alignment_truncation_unsupported(self):
        write_gguf(self.p,[2,16],2,bytes(18))
        with self.assertRaisesRegex(ValueError,'aligned quantization block'):modelio.inspect_model(self.p)
        write_gguf(self.p,[32],8,bytes(33))
        with self.assertRaisesRegex(ValueError,'overlaps or is truncated'):modelio.inspect_model(self.p)
        for kind,nbytes in [(12,144),(16,64)]:
            write_gguf(self.p,[256],kind,bytes(nbytes));t=modelio.inspect_model(self.p)['tensors'][0]
            self.assertTrue(t['quantized']);self.assertFalse(t['readable']);self.assertEqual(t['numeric_view'],'metadata_only')
            with self.assertRaises(ValueError):modelio.tensor_view(self.p,'weight')
    def test_nonfinite_quantized_scale_is_json_safe(self):
        write_gguf(self.p,[32],2,fp16(float('nan'))+bytes(16));v=modelio.tensor_view(self.p,'weight')
        self.assertEqual(v['stats']['nan_count'],32);self.assertEqual(v['stats']['finite_count'],0);self.assertEqual(v['values'],[None]*32);json.dumps(v,allow_nan=False)

    def test_compare_same_quantization_approximate(self):
        other=self.p.with_name('other.gguf')
        write_gguf(self.p,[32],8,fp16(.5)+bytes([4])*32)
        write_gguf(other,[32],8,fp16(.25)+bytes([4])*32)
        report=surgery.compare_models(self.p,other)
        self.assertTrue(report['numeric'][0]['approximate']);self.assertEqual(report['numeric'][0]['max_abs'],1.)
        self.assertEqual(report['changed'],['weight']);self.assertTrue(any('approximate decoded' in w for w in report['warnings']))

    def test_maximum_unaligned_sample_read_bound(self):
        block=fp16(1.)+bytes([1])*32
        write_gguf(self.p,[2,16416],8,block*1026)
        with patch.object(modelio,'_read_exact',wraps=modelio._read_exact) as read:
            v=modelio.tensor_view(self.p,'weight',31,modelio.MAX_VIEW)
            self.assertEqual(v['count'],16384);self.assertEqual(v['blocks_read'],513);self.assertEqual(v['compressed_bytes_read'],17442)
            self.assertEqual(read.call_args.args[2],17442);self.assertEqual(len(v['values']),16384)
        with self.assertRaises(ValueError):modelio.tensor_view(self.p,'weight',0,modelio.MAX_VIEW+1)
