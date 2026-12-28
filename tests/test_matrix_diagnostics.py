import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from fastapi.testclient import TestClient
from overthink import modelio,diagnostics
from overthink.api import create_app

class MatrixDiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
    def write(self,a,dtype):
        p=self.root/"matrix.safetensors"
        modelio.write_safetensors(p,[("weight",dtype,list(a.shape),a.tobytes())])
        return p
    def test_exact_small_and_endpoint(self):
        p=self.write(np.array([[3.,0.],[0.,4.]],dtype="<f4"),"F32")
        with TestClient(create_app(self.root/"registry"),base_url="http://localhost") as client:
            r=client.post("/api/models/import",json={"path":str(p)})
            mid=r.json()["id"]
            route=f"/api/models/{mid}/tensor/diagnostics"
            r=client.get(route,params={"name":"weight"})
            self.assertEqual(r.status_code,200,r.text)
            self.assertEqual(client.get(route,params={"name":"weight","max_rows":65}).status_code,422)
            x=r.json();self.assertEqual(x["scope"],"full")
            self.assertEqual(x["row_indices"],[0,1]);self.assertEqual(x["col_indices"],[0,1])
            self.assertEqual(x["sampled_shape"],[2,2]);self.assertEqual(x["bytes_read"],16)
            np.testing.assert_allclose(x["row_rms"],[3/np.sqrt(2),4/np.sqrt(2)])
            np.testing.assert_allclose(x["col_rms"],x["row_rms"])
            np.testing.assert_allclose(x["singular_values"],[4,3])
            self.assertAlmostEqual(x["sparsity"],.5)
            self.assertGreater(x["effective_rank"],1.9)
    def test_bounded_grid(self):
        a=np.arange(257*513,dtype="<f4").reshape(257,513)
        p=self.write(a,"F32")
        with patch.object(modelio,"read_tensor",side_effect=AssertionError("full matrix read forbidden")):
            x=diagnostics.matrix_diagnostics(p,"weight",64,32)
        self.assertEqual(x["sampled_shape"],[64,32]);self.assertEqual(x["sample_count"],2048)
        self.assertEqual(x["bytes_read"],2048*4)
        self.assertEqual(x["row_indices"][::63],[0,256]);self.assertEqual(x["col_indices"][::31],[0,512])
        sampled=a[np.ix_(x["row_indices"],x["col_indices"])].astype(np.float64)
        np.testing.assert_allclose(x["row_rms"],np.sqrt(np.mean(sampled**2,axis=1)))
        np.testing.assert_allclose(x["col_rms"],np.sqrt(np.mean(sampled**2,axis=0)))
        self.assertEqual(x["scope"],"bounded_subsample")
        self.assertLess(x["bytes_read"],a.nbytes)
    def test_nonfinite_and_zero(self):
        p=self.write(np.array([[np.nan,np.inf],[0.,2.]],dtype="<f4"),"F32")
        x=diagnostics.matrix_diagnostics(p,"weight")
        self.assertEqual(x["nonfinite_count"],2);self.assertEqual(x["finite_count"],2)
        self.assertIsNone(x["row_rms"][0]);self.assertIsNone(x["singular_values"])
        self.assertIsNone(x["effective_rank"]);self.assertEqual(x["sparsity"],.25)
        json.dumps(x,allow_nan=False)
        p.unlink();p=self.write(np.zeros((2,2),dtype="<f4"),"F32")
        x=diagnostics.matrix_diagnostics(p,"weight")
        self.assertEqual(x["effective_rank"],0);self.assertEqual(x["singular_values"],[0,0])
    def test_reject_rank_and_exact_64bit(self):
        p=self.write(np.array([[2**64-1]],dtype="<u8"),"U64")
        with self.assertRaisesRegex(ValueError,"unsupported"):diagnostics.matrix_diagnostics(p,"weight")
        p.unlink();p=self.write(np.zeros((4,),dtype="<f4"),"F32")
        with self.assertRaisesRegex(ValueError,"rank-2"):diagnostics.matrix_diagnostics(p,"weight")
        with self.assertRaises(ValueError):diagnostics.matrix_diagnostics(p,"weight",100,10)
    def test_approximate_gguf_selected_blocks(self):
        name=b"weight";header=b"GGUF"+struct.pack("<IQQ",3,1,0)
        header+=struct.pack("<Q",len(name))+name+struct.pack("<IQQIQ",2,64,2,8,0)
        header+=bytes((-len(header))%32)
        block=struct.pack("<e",.5)+bytes([2])*32
        p=self.root/"matrix.gguf";p.write_bytes(header+block*4)
        x=diagnostics.matrix_diagnostics(p,"weight",2,2)
        self.assertTrue(x["approximate"]);self.assertEqual(x["block_count"] if "block_count" in x else x["blocks_read"],4)
        self.assertEqual(x["sample_count"],4);self.assertEqual(x["bytes_read"],136)
        np.testing.assert_allclose(x["row_rms"],[1,1])
        np.testing.assert_allclose(x["singular_values"],[2,0],atol=1e-12)

if __name__=="__main__":unittest.main()
