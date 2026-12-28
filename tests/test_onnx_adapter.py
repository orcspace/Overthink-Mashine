import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from overthink import modelio, surgery
try:
    import onnx
    from onnx import helper, numpy_helper, TensorProto
except ImportError:
    onnx = None

@unittest.skipUnless(onnx is not None, 'optional ONNX dependency')
class TestOnnx(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/'model.onnx'
    def fixture(self,external=False):
        x=helper.make_tensor_value_info('x',TensorProto.FLOAT,[1,2]); y=helper.make_tensor_value_info('y',TensorProto.FLOAT,[1,2]);
        w=numpy_helper.from_array(np.array([[1,2],[3,4]],np.float32),'w')
        if external:
            w.ClearField('raw_data'); w.data_location=TensorProto.EXTERNAL
            for key,value in [('location','../../nonexistent-secrets.bin'),('length','16')]:
                p=w.external_data.add();p.key=key;p.value=value
        b=helper.make_tensor('b',TensorProto.FLOAT,[2],[1.,-2.])
        z=helper.make_tensor('huge',TensorProto.INT64,[1],[9007199254740993])
        graph=helper.make_graph([helper.make_node('MatMul',['x','w'],['z']),helper.make_node('Add',['z','b'],['y'])], 'test', [x],[y],[w,b,z])
        self.path.write_bytes(helper.make_model(graph).SerializeToString())
    def test_graph_and_values(self):
        self.fixture(); m=modelio.inspect_model(self.path)
        self.assertEqual(m['format'],'onnx'); self.assertFalse(m['editable']); self.assertTrue(m['architecture']['serialized_graph'])
        self.assertEqual(m['architecture']['operator_count'],2); self.assertEqual(len(m['architecture']['edges']),5)
        self.assertIn({'source':'node:0','target':'node:1','kind':'serialized_value_flow','value':'z','input_index':0},m['architecture']['edges'])
        self.assertEqual(modelio.tensor_view(self.path,'w',1,2)['values'],[2.,3.]); self.assertEqual(modelio.tensor_view(self.path,'b')['values'],[1.,-2.]);
        self.assertEqual(modelio.tensor_view(self.path,'huge')['exact_values'],['9007199254740993'])
        np.testing.assert_array_equal(modelio.read_tensor(self.path,'w'),[[1,2],[3,4]])
        with self.assertRaises(ValueError): surgery.dry_run(self.path,[{'op':'zero','tensor':'w'}])
        with self.assertRaises(ValueError): modelio.raw_tensor(self.path,'w')
        self.assertEqual(modelio.inspect_model(self.path.parent)['format'],'onnx')
    def test_external_unread(self):
        self.fixture(True)
        with patch('onnx.external_data_helper.load_external_data_for_model',side_effect=AssertionError('external read')):
            m=modelio.inspect_model(self.path)
            t=next(x for x in m['tensors'] if x['name']=='w')
            self.assertTrue(t['external']); self.assertFalse(t['readable']); self.assertFalse(t['exact_bytes']); self.assertEqual(t['nbytes'],16)
            with self.assertRaises(ValueError): modelio.tensor_view(self.path,'w')
    def test_caps_and_malformed(self):
        self.fixture()
        with patch('overthink.onnx_adapter.MAX_ONNX_BYTES',4):
            with self.assertRaisesRegex(ValueError,'cap'): modelio.inspect_model(self.path)
        self.path.write_bytes(b'bad')
        with self.assertRaises(ValueError): modelio.inspect_model(self.path)
