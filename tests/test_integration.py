"""Independent integration and adversarial tests for actual checkpoint bytes.

Fixtures are encoded manually, independent from the workbench writer.
"""
from __future__ import annotations

import hashlib
import json
import struct
import tempfile
import threading
import time
import zipfile
import io
from unittest.mock import patch
import unittest
from pathlib import Path

import numpy as np


# Safetensors format: LE u64 header bytes followed by padded JSON and raw data.
def fixture(path: Path, entries: list[tuple[str, str, tuple[int, ...], bytes]], meta=None) -> Path:
    header = {}
    blobs = []
    offset = 0
    for name, dtype, shape, raw in entries:
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)
    if meta is not None:
        header["__metadata__"] = meta
    encode = json.dumps(header, separators=(",", ":")).encode("utf-8")
    encode += b" " * ((-len(encode)) % 8)
    path.write_bytes(struct.pack("<Q", len(encode)) + encode + b"".join(blobs))
    return path


def read_spec(path: Path):
    data = path.read_bytes()
    n = struct.unpack("<Q", data[:8])[0]
    h = json.loads(data[8:8+n])
    return {name: (item["dtype"], item["shape"], data[8+n+item["data_offsets"][0]:8+n+item["data_offsets"][1]])
            for name, item in h.items() if name != "__metadata__"}


def digest(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def malformed(path: Path, h: bytes, payload=b""):
    path.write_bytes(struct.pack("<Q", len(h)) + h + payload)
    return path


class ModelIOIntegration(unittest.TestCase):
    def setUp(self):
        from overthink import modelio
        self.io = modelio
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.f32 = np.array([[0, -1, 2], [3, -4, 5]], dtype='<f4')
        self.i64 = np.array([2**53+1, -2**53-3], dtype='<i8')
        self.bf16 = np.array([0x3f80, 0xc020, 0x7f80, 0x7fc1, 0x8000], dtype='<u2')
        self.raw = [('model.layers.0.weight','F32',self.f32.shape,self.f32.tobytes()),
                    ('counter','I64',self.i64.shape,self.i64.tobytes()),
                    ('bf16','BF16',self.bf16.shape,self.bf16.tobytes())]
        self.path = fixture(self.base/'weights.safetensors', self.raw, {'source':'independent-test'})

    def test_metadata_and_exact_bytes(self):
        model = self.io.inspect_model(self.path)
        by_name = {t['name']: t for t in model['tensors']}
        self.assertEqual(set(by_name), {t[0] for t in self.raw})
        self.assertEqual(model['parameters'], 13)
        self.assertEqual(model['bytes'], sum(len(t[-1]) for t in self.raw))
        for name, dtype, shape, data in self.raw:
            self.assertEqual(by_name[name]['dtype'],dtype)
            self.assertEqual(list(by_name[name]['shape']),list(shape))
            self.assertEqual(by_name[name]['nbytes'],len(data))
            decoded_dtype, decoded_shape, decoded_raw = self.io.raw_tensor(self.path,name)
            self.assertEqual(decoded_dtype,dtype)
            self.assertEqual(list(decoded_shape),list(shape))
            self.assertEqual(decoded_raw,data)
        np.testing.assert_array_equal(self.io.read_tensor(self.path,self.raw[0][0]),self.f32)
        np.testing.assert_array_equal(self.io.read_tensor(self.path,'counter'),self.i64)
        exact=self.io.tensor_view(self.path,'counter',0,2).get('exact_values')
        self.assertEqual(exact,[str(int(n)) for n in self.i64])
        bf = self.io.read_tensor(self.path,'bf16')
        self.assertEqual(bf[0],1.0)
        self.assertEqual(bf[1],-2.5)
        self.assertTrue(np.isinf(bf[2]))
        self.assertTrue(np.isnan(bf[3]))
        self.assertTrue(np.signbit(bf[4]))

    def test_bounded_sample_offset_and_histogram(self):
        sample = self.io.tensor_view(self.path,self.raw[0][0], offset=2, limit=3)
        self.assertEqual(sample['offset'],2)
        np.testing.assert_array_equal(sample['values'],[2,3,-4])
        self.assertIn('stats', sample)
        self.assertIn('histogram', sample)
        self.assertEqual(sum(sample['histogram']['counts']),3)
        self.assertIn('heatmap', sample)

    def test_malformed_files_fail_closed(self):
        cases = {
            'short-header': (b'{"x":', b''),
            'negative-dimension': (b'{"x":{"dtype":"I8","shape":[-1],"data_offsets":[0,1]}}', b'x'),
            'range-outside-file': (b'{"x":{"dtype":"I8","shape":[4],"data_offsets":[0,4]}}', b'ab'),
            'size-shape-mismatch': (b'{"x":{"dtype":"F32","shape":[3],"data_offsets":[0,4]}}', b'0000'),
            'overlap': (b'{"x":{"dtype":"I8","shape":[2],"data_offsets":[0,2]},"y":{"dtype":"I8","shape":[2],"data_offsets":[1,3]}}',b'abc'),
            'duplicate-tensor-key': (b'{"x":{"dtype":"I8","shape":[1],"data_offsets":[0,1]},"x":{"dtype":"I8","shape":[1],"data_offsets":[1,2]}}', b'ab'),
            'noninteger-dimension': (b'{"x":{"dtype":"I8","shape":[1.1],"data_offsets":[0,1]}}', b'a'),
            'bool-offset': (b'{"x":{"dtype":"I8","shape":[1],"data_offsets":[false,true]}}', b'a'),
        }
        for label, (header, payload) in cases.items():
            with self.subTest(case=label):
                path = malformed(self.base/(label+'.safetensors'), header,payload)
                with self.assertRaises((ValueError,OSError,OverflowError)):
                    self.io.inspect_model(path)

    def test_hostile_index_does_not_escape_model_root(self):
        model_dir=self.base/'hf'; model_dir.mkdir()
        fixture(self.base/'other.safetensors',[('x','I8',(1,),b'x')])
        (model_dir/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{'x':'../other.safetensors'}}))
        with self.assertRaises((ValueError,OSError)):
            self.io.inspect_model(model_dir)

    def test_sharded_metadata_config_and_samples(self):
        model_dir=self.base/'hf'; model_dir.mkdir()
        one,two=self.raw[:2]
        fixture(model_dir/'model-00001-of-00002.safetensors',[one])
        fixture(model_dir/'model-00002-of-00002.safetensors',[two])
        (model_dir/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{
            one[0]:'model-00001-of-00002.safetensors',two[0]:'model-00002-of-00002.safetensors'}}))
        (model_dir/'config.json').write_text(json.dumps({'model_type':'qwen3_5','text_config':{'hidden_size':8,'num_hidden_layers':1}}))
        state=self.io.inspect_model(model_dir)
        self.assertEqual(state['parameters'],8)
        self.assertEqual(state['architecture']['family'],'qwen3_5')
        self.assertEqual(state['architecture']['hidden_size'],8)
        np.testing.assert_array_equal(self.io.read_tensor(model_dir,one[0]),self.f32)
        np.testing.assert_array_equal(self.io.read_tensor(model_dir,two[0]),self.i64)

    def test_gguf_unquantized_tensor_sample_and_quantized_read_only(self):
        # Manually encode GGUF v3 header with a config key and two aligned tensors.
        def string(s):
            b=s.encode('utf-8');return struct.pack('<Q',len(b))+b
        def descriptor(name, dims, ggtype, offset):
            return string(name)+struct.pack('<I',len(dims))+b''.join(struct.pack('<Q',d) for d in dims)+struct.pack('<IQ',ggtype,offset)
        meta=string('general.architecture')+struct.pack('<I',8)+string('fixture')
        h=b'GGUF'+struct.pack('<IQQ',3,2,1)+meta+descriptor('blk.0.weight',[3,2],0,0)+descriptor('quant',[32],2,32)
        h+=b' ' *((-len(h))%32)
        raw=np.arange(6,dtype='<f4').tobytes()
        path=self.base/'mixed.gguf'
        path.write_bytes(h+raw+b'\x00'*((32-len(raw)))+bytes(18))
        model=self.io.inspect_model(path)
        self.assertEqual(model['format'],'gguf')
        self.assertFalse(model['editable'])
        self.assertEqual(model['parameters'],38)
        self.assertEqual(model['bytes'],42)
        np.testing.assert_array_equal(self.io.read_tensor(path,'blk.0.weight'),np.arange(6).reshape(2,3))
        with self.assertRaises(ValueError): self.io.read_tensor(path,'quant')
        path.write_bytes(path.read_bytes()[:-2])
        with self.assertRaises(ValueError): self.io.inspect_model(path)

    def test_gguf_overlong_descriptor_rejected(self):
        # Claim a 5000-byte tensor name exceeding identifier cap.
        name=b'x'*5000
        p=self.base/'long-name.gguf'
        p.write_bytes(b'GGUF'+struct.pack('<IQQ',3,1,0)+struct.pack('<Q',len(name))+name+struct.pack('<I',1)+struct.pack('<Q',1)+struct.pack('<IQ',0,0)+b'\x00'*64)
        with self.assertRaises(ValueError): self.io.inspect_model(p)

    def test_official_safetensors_library_interoperability(self):
        try:
            from safetensors.numpy import save_file,load_file
        except ImportError:
            self.skipTest("Optional official safetensors package unavailable")
        path=self.base/'official.safetensors'
        save_file({'f32':self.f32,'int64':self.i64},str(path))
        info=self.io.inspect_model(path)
        self.assertEqual(info["parameters"],8)
        np.testing.assert_array_equal(self.io.read_tensor(path,'f32'),self.f32)
        np.testing.assert_array_equal(self.io.read_tensor(path,'int64'),self.i64)
        output=self.base/'workbench-export.safetensors'
        self.io.write_safetensors(output,[(name,*self.io.raw_tensor(path,name)) for name in ('f32','int64')])
        decoded=load_file(str(output))
        np.testing.assert_array_equal(decoded['f32'],self.f32)
        np.testing.assert_array_equal(decoded['int64'],self.i64)

    def test_writer_never_overwrites(self):
        original_hash=digest(self.path)
        with self.assertRaises((ValueError,OSError)):
            self.io.write_safetensors(self.path, self.raw)
        self.assertEqual(digest(self.path),original_hash)
        new=self.base/'copy.safetensors'
        self.io.write_safetensors(new,self.raw)
        self.assertEqual(read_spec(new),read_spec(self.path))


class SurgeryIntegration(unittest.TestCase):
    def setUp(self):
        from overthink import surgery
        self.surgery=surgery
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.base=Path(self.tmp.name)
        self.x=np.array([[-1.,2.,-3.,4.],[0.,1.,0.,-1.]],dtype='<f4')
        self.untouched=np.array([2**53+17,-2**53-3],dtype='<i8')
        self.path=fixture(self.base/'base.safetensors', [('x','F32',self.x.shape,self.x.tobytes()),
            ('untouched','I64',self.untouched.shape,self.untouched.tobytes()),
            ('bf16','BF16',(3,),np.array([0x7fc1,0x8000,0x3f80],dtype='<u2').tobytes())])

    def test_apply_preserves_source_and_unmodified_raw(self):
        operations=[{'op':'scale','tensor':'x','factor':2}, {'op':'set_slice','tensor':'x','start':1,'stop':3,'value':7}]
        before=digest(self.path)
        dry=self.surgery.dry_run(self.path,operations)
        self.assertEqual(dry['parameter_delta'],0)
        self.assertEqual(before,digest(self.path))
        dst=self.base/'derived.safetensors'
        info=self.surgery.apply_operations(self.path,operations,dst)
        source=read_spec(self.path); derived=read_spec(dst)
        self.assertEqual(derived['untouched'],source['untouched'])
        self.assertEqual(derived['bf16'],source['bf16'])
        exp=(self.x*2).flatten();exp[1:3]=7
        np.testing.assert_array_equal(np.frombuffer(derived['x'][2],dtype='<f4'),exp)
        self.assertEqual(before,digest(self.path))
        self.assertTrue(Path(info['manifest_path']).exists())
        manifest=json.loads(Path(info['manifest_path']).read_text())
        self.assertTrue(manifest)
        before_output=digest(dst)
        with self.assertRaises((ValueError,OSError)):
            self.surgery.apply_operations(self.path,operations,dst)
        self.assertEqual(digest(dst),before_output)

    def test_operation_validation_no_partial_export(self):
        before=digest(self.path)
        for label, operations in [
            ('missing-name',[{'op':'scale','tensor':'absent','factor':2}]),
            ('nonfinite-factor',[{'op':'scale','tensor':'x','factor':float('nan')}]),
            ('colliding-clone',[{'op':'clone','tensor':'x','new_name':'untouched'}]),
            ('out-of-bounds-slice',[{'op':'set_slice','tensor':'x','start':0,'stop':99,'value':1}]),
            ('unknown-op',[{'op':'shell','tensor':'x'}]),
            ('partial',[{'op':'scale','tensor':'x','factor':2},{'op':'zero','tensor':'missing'}]),
        ]:
            with self.subTest(op=label):
                out=self.base/(label+'.safetensors')
                with self.assertRaises((ValueError,OSError,KeyError)):
                    self.surgery.apply_operations(self.path,operations,out)
                self.assertFalse(out.exists())
                self.assertEqual(before,digest(self.path))

    def test_clone_split_merge_roundtrip(self):
        out=self.base/'roundtrip.safetensors'
        ops=[{'op':'clone','tensor':'x','new_name':'backup'},
             {'op':'split','tensor':'x','names':['a','b'],'axis':1},
             {'op':'merge','tensors':['a','b'],'new_name':'x','axis':1}]
        self.surgery.apply_operations(self.path,ops,out)
        got=read_spec(out)
        self.assertEqual(got['x'],read_spec(self.path)['x'])
        self.assertEqual(got['backup'],got['x'])
        self.assertEqual(got['untouched'],read_spec(self.path)['untouched'])

    def test_integer_slice_and_numeric_diff_are_exact(self):
        limit=2**63-1
        other=2**53+1
        out=self.base/'integer-edit.safetensors'
        self.surgery.apply_operations(self.path,[{"op":"set_slice","tensor":"untouched","start":0,"stop":1,"value":limit}],out)
        got=np.frombuffer(read_spec(out)['untouched'][2],dtype='<i8')
        self.assertEqual(int(got[0]),limit)
        p=fixture(self.base/'int-a.safetensors',[('integer','I64',(1,),np.array([other],dtype='<i8').tobytes())])
        q=fixture(self.base/'int-b.safetensors',[('integer','I64',(1,),np.array([other-1],dtype='<i8').tobytes())])
        report=self.surgery.compare_models(p,q)
        self.assertIn('integer',report['changed'])
        self.assertEqual(report['numeric'][0]['max_abs'],1)

    def test_grouped_moe_uses_all_original_partitions(self):
        # Create real SwiGLU matrices; grouped surgery must preserve each output
        # mathematically with one expert per group. Check independently by raw bytes.
        rng=np.random.default_rng(123)
        p='model.layers.0.mlp'
        gate=rng.normal(size=(8,4)).astype('<f4'); up=rng.normal(size=(8,4)).astype('<f4'); down=rng.normal(size=(4,8)).astype('<f4')
        path=fixture(self.base/'moe-base.safetensors',[(p+'.gate_proj.weight','F32',gate.shape,gate.tobytes()),(p+'.up_proj.weight','F32',up.shape,up.tobytes()),(p+'.down_proj.weight','F32',down.shape,down.tobytes())])
        out=self.base/'moe.safetensors'
        report=self.surgery.apply_operations(path,[{'op':'grouped_moe','prefix':p,'groups':4,'copies':2}],out)
        self.assertGreater(report['parameter_delta'],0)
        result=read_spec(out)
        self.assertNotIn(p+'.gate_proj.weight',result)
        experts={key:spec for key,spec in result.items() if 'expert' in key}
        self.assertEqual(len(experts),24)
        # Check exact contiguous copies independent of naming convention.
        for kind,source,axis in [('gate',gate,0),('up',up,0),('down',down,1)]:
            expected=np.split(source,4,axis=axis)
            raws=[v[2] for k,v in experts.items() if kind in k]
            self.assertEqual(len(raws),8)
            for item in expected:
                self.assertEqual(raws.count(item.tobytes()),2)
        manifest=json.loads(Path(report['manifest_path']).read_text())
        self.assertTrue(manifest)


class HTTPIntegration(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient
        from overthink.api import create_app
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.base=Path(self.tmp.name)
        self.data=self.base/'registry'
        self.create_app=create_app
        self.client=TestClient(create_app(self.data))
        self.addCleanup(self.client.close)

    def post(self,path,body):
        r=self.client.post(path,json=body)
        self.assertEqual(r.status_code,200,r.text)
        return r.json()

    def make_sharded(self):
        folder=self.base/'indexed';folder.mkdir()
        fixture(folder/'model-1.safetensors',[('x','F32',(2,),np.array([1,2],dtype='<f4').tobytes())])
        fixture(folder/'model-2.safetensors',[('counter','I64',(1,),np.array([2**53+1],dtype='<i8').tobytes())])
        fixture(folder/'private-other.safetensors',[('not-in-model','I8',(1,),b'z')])
        (folder/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{'x':'model-1.safetensors','counter':'model-2.safetensors'}}))
        (folder/'config.json').write_text(json.dumps({'model_type':'test'}))
        (folder/'private.txt').write_text('not for download')
        return folder

    def test_host_guard_blocks_dns_rebinding_and_cross_origin(self):
        for method,path,kwargs in [
            ('GET','/api/models',{}),
            ('POST','/api/models/demo',{'json':{}}),
        ]:
            with self.subTest(method=method):
                r=self.client.request(method,path,headers={'Host':'example.invalid','Origin':'http://example.invalid'},**kwargs)
                self.assertIn(r.status_code,(400,403),r.text)
        r=self.client.post('/api/models/demo',headers={'Origin':'https://example.invalid'})
        self.assertEqual(r.status_code,403)

    def test_actual_import_download_and_exact_registered_shards(self):
        folder=self.make_sharded()
        state=self.post('/api/models/import',{'path':str(folder)})
        model=state['id']
        self.assertEqual(state['parameters'],3)
        r=self.client.get(f'/api/models/{model}/tensor',params={'name':'x','offset':1,'limit':1})
        self.assertEqual(r.status_code,200,r.text)
        self.assertEqual(r.json()['values'],[2.0])
        r=self.client.get(f'/api/models/{model}/download')
        self.assertEqual(r.status_code,200,r.text if r.status_code!=200 else None)
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            self.assertIn('model-1.safetensors',z.namelist())
            self.assertIn('model-2.safetensors',z.namelist())
            self.assertNotIn('private-other.safetensors',z.namelist())
            self.assertNotIn('private.txt',z.namelist())
            self.assertEqual(z.read('model-1.safetensors'),(folder/'model-1.safetensors').read_bytes())

    def test_upload_path_filename_escape_and_unsupported_artifacts(self):
        raw=fixture(self.base/'weights.safetensors',[('x','I8',(1,),b'x')]).read_bytes()
        for name,b in [('../evil.safetensors',raw), ('../../evil.safetensors',raw), ('bad.pt',raw), ('evil\\model.safetensors',raw),('CON.safetensors',raw)]:
            with self.subTest(name=name):
                r=self.client.post('/api/models/upload',files=[('files',(name,b,'application/octet-stream'))])
                self.assertGreaterEqual(r.status_code,400,r.text)
        self.assertEqual(self.client.get('/api/models').json()['models'],[])

    def test_derivative_history_download_registry_and_diff(self):
        path=fixture(self.base/'single.safetensors',[('x','F32',(2,),np.array([1,2],dtype='<f4').tobytes())])
        original=digest(path)
        base=self.post('/api/models/import',{'path':str(path)})['id']
        ops=[{'op':'add_scalar','tensor':'x','value':2}]
        plan=self.post(f'/api/models/{base}/plan',{'operations':ops})
        self.assertEqual(plan['parameter_delta'],0)
        result=self.post(f'/api/models/{base}/apply',{'name':'edited','operations':ops})
        self.assertNotEqual(base,result['id'])
        r=self.client.get(f'/api/models/{result["id"]}/history')
        self.assertEqual(r.status_code,200,r.text)
        info=r.json()
        self.assertEqual([h['id'] for h in info['history']],[result['id'],base])
        self.assertIsNotNone(info['manifest'])
        r=self.post('/api/compare',{'base_id':base,'other_id':result['id']})
        self.assertIn('x',r['changed'])
        d=self.client.get(f'/api/models/{result["id"]}/download')
        self.assertEqual(d.status_code,200)
        with zipfile.ZipFile(io.BytesIO(d.content)) as z:
            self.assertIn('model.safetensors',z.namelist())
            self.assertTrue(any(k.endswith('.manifest.json') for k in z.namelist()))
        self.assertEqual(digest(path),original)
        from fastapi.testclient import TestClient
        with TestClient(self.create_app(self.data)) as restarted:
            self.assertEqual({r['id'] for r in restarted.get('/api/models').json()['models']},{base,result['id']})

    def test_job_cancel_before_registry_commit(self):
        from overthink import surgery
        path=fixture(self.base/'job.safetensors',[('x','F32',(2,),np.array([1,2],dtype='<f4').tobytes())])
        base=self.post('/api/models/import',{'path':str(path)})['id']
        entered=threading.Event()
        release=threading.Event()
        real=surgery.apply_operations
        def slow(*args,**kwargs):
            entered.set()
            if not release.wait(5):
                raise RuntimeError('test timeout')
            return real(*args,**kwargs)
        try:
            with patch('overthink.api.surgery.apply_operations',side_effect=slow):
                job=self.post(f'/api/models/{base}/apply',{'name':'cancelled','operations':[{'op':'zero','tensor':'x'}],'background':True})['job_id']
                self.assertTrue(entered.wait(3))
                cancel=self.client.post(f'/api/jobs/{job}/cancel')
                self.assertEqual(cancel.status_code,200)
                self.assertTrue(cancel.json()['cancel_requested'])
                release.set()
                end=time.monotonic()+5
                final=''
                while time.monotonic()<end:
                    final=self.client.get(f'/api/jobs/{job}').json()['status']
                    if final in ('cancelled','failed','complete'):break
                    time.sleep(.02)
                self.assertEqual(final,'cancelled')
                self.assertEqual(len(self.client.get('/api/models').json()['models']),1)
        finally:
            release.set()


if __name__=='__main__':
    unittest.main()
