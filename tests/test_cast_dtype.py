import tempfile, unittest
from pathlib import Path
import numpy as np
from overthink import modelio,surgery

class CastDtypeTest(unittest.TestCase):
    def test_precision_and_source(self):
        with tempfile.TemporaryDirectory() as d:
            source=Path(d)/'base.safetensors'; out=Path(d)/'cast.safetensors'; back=Path(d)/'back.safetensors'
            a=np.array([1,1.001,-2.015,0.00001],dtype=np.float32)
            modelio.write_safetensors(source,[('a','F32',[4],a.tobytes()),('unchanged','I64',[1],np.array([9007199254740993],dtype='<i8').tobytes())]); original=source.read_bytes()
            ops=[{'op':'cast_dtype','tensor':'a','dtype':'BF16'}]
            plan=surgery.dry_run(source,ops); self.assertEqual(plan['byte_delta'],-8); self.assertEqual(plan['parameter_delta'],0); self.assertTrue(plan['precision_changed']); self.assertFalse(plan['runtime_compatible'])
            surgery.apply_operations(source,ops,out); self.assertEqual(original,source.read_bytes()); self.assertEqual(modelio.raw_tensor(source,'unchanged'),modelio.raw_tensor(out,'unchanged'))
            self.assertEqual(modelio.raw_tensor(out,'a')[0],'BF16'); np.testing.assert_allclose(modelio.read_tensor(out,'a'),a,rtol=.004)
            surgery.apply_operations(out,[{'op':'cast_dtype','tensor':'a','dtype':'F16'},{'op':'cast_dtype','tensor':'a','dtype':'F32'}],back)
            self.assertEqual(modelio.raw_tensor(back,'a')[0],'F32'); np.testing.assert_allclose(modelio.read_tensor(back,'a'),a,rtol=.005)
    def test_overflow_nonfinite_and_unsupported(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'source.safetensors'; out=Path(d)/'bad.safetensors'
            modelio.write_safetensors(p,[('a','F32',[1],np.array([1e10],dtype='<f4').tobytes()),('b','F32',[1],np.array([np.nan],dtype='<f4').tobytes()),('c','I32',[1],np.array([1],dtype='<i4').tobytes())]); original=p.read_bytes()
            for name in ('a','b'):
                with self.assertRaises(ValueError): surgery.apply_operations(p,[{'op':'cast_dtype','tensor':name,'dtype':'F16'}],out)
                self.assertFalse(out.exists()); self.assertEqual(original,p.read_bytes())
            with self.assertRaises(ValueError): surgery.dry_run(p,[{'op':'cast_dtype','tensor':'c','dtype':'F16'}])
