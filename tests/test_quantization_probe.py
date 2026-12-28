import unittest
import numpy as np
from experiments.quantization_probe import quantize,dequantize,probe

class QuantizationTests(unittest.TestCase):
    def test_signed_nibble_order(self):
        a=np.array([[-7,-1,0,7,1]],dtype=np.float32)
        q=quantize(a,4,4)
        # First low nibble stores q=-7 => 1, high stores q=-1 => 7.
        self.assertEqual(int(q.payload[0,0,0]),0x71)
        self.assertEqual(int(q.payload[0,0,1]),0xF8)
        self.assertEqual(q.payload.nbytes,4)
        self.assertEqual(q.scales.nbytes,8)
        self.assertEqual(q.nbytes,12)
        np.testing.assert_array_equal(dequantize(q),a)
    def test_zero_and_row_int8(self):
        a=np.array([[-127,0,127],[0,0,0],[.25,-.5,1]],dtype=np.float32)
        q=quantize(a,8)
        self.assertEqual(q.payload.nbytes,9)
        self.assertEqual(q.scales.nbytes,12)
        np.testing.assert_array_equal(dequantize(q)[:2],a[:2])
        self.assertLessEqual(np.max(np.abs(dequantize(q)[2]-a[2])),.5/127+1e-6)
        self.assertTrue(np.all(np.isfinite(q.scales)))
    def test_group_padding_and_error_bound(self):
        a=np.random.default_rng(5).normal(size=(3,65)).astype(np.float32)
        q=quantize(a,4,32)
        self.assertEqual(q.payload.shape,(3,3,16))
        self.assertEqual(q.nbytes,3*3*(16+4))
        decoded=dequantize(q)
        self.assertEqual(decoded.shape,a.shape)
        expected_error=np.repeat(q.scales,32,axis=1)[:,:65]/2+1e-6
        self.assertTrue(np.all(np.abs(decoded-a)<=expected_error))
    def test_reject_invalid(self):
        for a,bits,g in ((np.array([[np.nan]]),4,32),(np.ones((2,2)),3,None),
                         (np.ones((2,2)),4,3),(np.ones((2,2)),8,32),(np.ones(2),8,None)):
            with self.assertRaises(ValueError):quantize(a,bits,g)
    def test_probe_bf16_and_compaction(self):
        rng=np.random.default_rng(1)
        def bf16(shape):
            a=rng.normal(size=shape).astype(np.float32)
            a.view(np.uint32)[:]&=np.uint32(0xffff0000)
            return a
        x=bf16((16,8)); g=bf16((32,8));u=bf16((32,8));d=bf16((8,32))
        report=probe(x,g,u,d,np.arange(12),np.arange(12,16))
        self.assertEqual(report["compact_width"],24)
        self.assertTrue(all(report["bf16_exact"].values()))
        self.assertEqual(len(report["variants"]),8)
        full=report["variants"][0]
        self.assertEqual(full["vs_full_bf16_reference"]["mean"],0)
        self.assertEqual(full["representation_bytes"],32*8*3*2)
        self.assertEqual(report["variants"][4]["representation_bytes"],24*8*3*2)
        with self.assertRaises(ValueError):probe(x,g+np.float32(.000001),u,d,np.arange(12),np.arange(12,16))

if __name__=="__main__":unittest.main()
