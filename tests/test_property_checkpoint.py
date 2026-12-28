"""Deterministic bounded byte-format and surgery property probes.

No giant tensors, arbitrary executable files, model downloads, or random seed
from the environment. Fixtures are independently encoded and compared against
NumPy and optionally the official Safetensors library.
"""
from __future__ import annotations
import json
import struct
import tempfile
import unittest
from pathlib import Path
import numpy as np
from overthink import modelio,surgery
from test_integration import fixture,digest,read_spec

SEED=20261229
DTYPES={"BOOL":"?","U8":"u1","I8":"i1","U16":"<u2","I16":"<i2","U32":"<u4","I32":"<i4",
        "U64":"<u8","I64":"<i8","F16":"<f2","F32":"<f4","F64":"<f8"}


def array(rng,dtype,shape):
    typ=np.dtype(DTYPES[dtype])
    if typ.kind=='b': return rng.integers(0,2,size=shape).astype(typ)
    if typ.kind=='u': return rng.integers(0,100,size=shape).astype(typ)
    if typ.kind=='i':return rng.integers(-100,100,size=shape).astype(typ)
    return rng.normal(size=shape).astype(typ)


def write_header(path,header,payload):
    h=json.dumps(header,separators=(',',':')).encode()
    h+=b' '*(-len(h)%8)
    path.write_bytes(struct.pack('<Q',len(h))+h+payload)


class CheckpointProperties(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.base=Path(self.tmp.name)
        self.rng=np.random.default_rng(SEED)

    def samples(self,rounds=48):
        for i in range(rounds):
            values={};entries=[]
            for j in range(int(self.rng.integers(1,5))):
                dt=list(DTYPES)[int(self.rng.integers(len(DTYPES)))]
                rank=int(self.rng.integers(0,5))
                shape=tuple(int(x) for x in self.rng.integers(0,5,size=rank))
                name=f'model.layers.{j}.weight_{i}'
                a=array(self.rng,dt,shape)
                entries.append((name,dt,shape,a.tobytes()))
                values[name]=a
            yield i,entries,values

    def test_valid_random_tiny_checkpoints_exact(self):
        count=0
        for i,entries,values in self.samples():
            with self.subTest(seed=SEED,case=i):
                p=fixture(self.base/f'{i}.safetensors',entries,{'fixture':str(i)})
                original=digest(p)
                info=modelio.inspect_model(p)
                self.assertEqual(info['parameters'],sum(a.size for a in values.values()))
                self.assertEqual(info['bytes'],sum(a.nbytes for a in values.values()))
                self.assertEqual({r['name'] for r in info['tensors']},set(values))
                for name,dt,shape,raw in entries:
                    self.assertEqual(modelio.raw_tensor(p,name),(dt,list(shape),raw))
                    a=modelio.read_tensor(p,name)
                    self.assertEqual(a.dtype,values[name].dtype)
                    self.assertEqual(a.shape,shape)
                    self.assertEqual(a.tobytes(),raw)
                    if a.size:
                        offset=int(self.rng.integers(a.size)); count_limit=min(3,a.size-offset)
                        sample=modelio.tensor_view(p,name,offset=offset,limit=count_limit)
                        exp=a.reshape(-1)[offset:offset+count_limit].tolist()
                        self.assertEqual(sample['values'],exp)
                out=self.base/f'{i}.copy.safetensors'
                modelio.write_safetensors(out,((k,*modelio.raw_tensor(p,k)) for k in values))
                self.assertEqual(read_spec(p),read_spec(out))
                self.assertEqual(digest(p),original)
                count+=1
        self.assertEqual(count,48)

    def test_official_parser_cross_validation(self):
        try:
            from safetensors.numpy import save_file,load_file
        except ImportError:
            self.skipTest('Optional official Safetensors library')
        count=0
        for i,entries,values in self.samples():
            with self.subTest(seed=SEED,case=i):
                independent=fixture(self.base/f'manual-{i}.safetensors',entries)
                try:
                    decoded=load_file(str(independent))
                except Exception as exc:
                    self.fail(f'Official parser rejected independent valid fixture {i}: {exc}')
                official=self.base/f'native-{i}.safetensors'
                save_file(values,str(official))
                mine=modelio.inspect_model(official)
                self.assertEqual(len(mine['tensors']),len(values))
                for name,expected in values.items():
                    self.assertEqual(decoded[name].shape,expected.shape)
                    self.assertEqual(decoded[name].tobytes(),expected.tobytes())
                    self.assertEqual(modelio.read_tensor(official,name).tobytes(),expected.tobytes())
                ours=self.base/f'ours-{i}.safetensors'
                modelio.write_safetensors(ours,((name,dt,list(shape),raw) for name,dt,shape,raw in entries))
                official_read=load_file(str(ours))
                for name,expected in values.items():
                    self.assertEqual(official_read[name].tobytes(),expected.tobytes())
                count+=1
        self.assertEqual(count,48)

    def test_malformed_random_variants_fail_closed(self):
        count=0
        for i in range(12):
            n=int(self.rng.integers(1,20)); payload=self.rng.bytes(n*4+4)
            base={'a':{'dtype':'F32','shape':[n],'data_offsets':[0,n*4]},
                  'b':{'dtype':'F32','shape':[1],'data_offsets':[n*4,n*4+4]}}
            for mode in ('negative_dim','bool_dim','wrong_size','overlap','gap','negative_offset',
                         'truncated','trailing','unknown_dtype','duplicate_keys','bad_header_length'):
                with self.subTest(seed=SEED,case=i,variant=mode):
                    header=json.loads(json.dumps(base)); b=payload
                    if mode=='negative_dim':header['a']['shape']=[-n]
                    elif mode=='bool_dim':header['a']['shape']=[True]
                    elif mode=='wrong_size':header['a']['shape']=[n+1]
                    elif mode=='overlap':header['b']['data_offsets']=[n*4-1,n*4+3]
                    elif mode=='gap':header['b']['data_offsets']=[n*4+1,n*4+5]; b+=b'\x00'
                    elif mode=='negative_offset':header['a']['data_offsets']=[-1,n*4-1]
                    elif mode=='truncated':b=b[:-1]
                    elif mode=='trailing':b+=b'\x00'
                    elif mode=='unknown_dtype':header['a']['dtype']='invalid'
                    p=self.base/f'{i}-{mode}.safetensors'
                    if mode=='duplicate_keys':
                        h=('{"a":'+json.dumps(header['a'])+',"a":'+json.dumps(header['a'])+',"b":'+json.dumps(header['b'])+'}').encode()
                        h+=b' '*(-len(h)%8)
                        p.write_bytes(struct.pack('<Q',len(h))+h+b)
                    elif mode=='bad_header_length':p.write_bytes(struct.pack('<Q',2**63)+b'{}'+b)
                    else:write_header(p,header,b)
                    before=digest(p)
                    with self.assertRaises(ValueError):modelio.inspect_model(p)
                    with self.assertRaises(ValueError):surgery.dry_run(p,[{'op':'zero','tensor':'a'}])
                    self.assertEqual(digest(p),before)
                    count+=1
        self.assertEqual(count,132)

    def test_random_arithmetic_clone_permute_reshape_properties(self):
        for i in range(36):
            with self.subTest(seed=SEED,case=i):
                shape=tuple(int(x) for x in self.rng.integers(1,5,size=int(self.rng.integers(2,5))))
                source_values=self.rng.integers(-20,21,size=shape).astype('<f4')
                integer=np.array([2**53+int(self.rng.integers(1,100)), -(2**53+3)],dtype='<i8')
                source=fixture(self.base/f'src-{i}.safetensors',[('a','F32',shape,source_values.tobytes()),('int','I64',(2,),integer.tobytes())])
                before=digest(source)
                factor=int(self.rng.choice([-3,-2,-1,1,2,3])); add=int(self.rng.integers(-8,8))
                first=int(self.rng.integers(source_values.size)); end=int(self.rng.integers(first+1,source_values.size+1)); replacement=int(self.rng.integers(-20,20))
                axes=[int(x) for x in self.rng.permutation(len(shape))]; inv=[int(x) for x in np.argsort(axes)]
                exp=source_values*factor+add; exp.reshape(-1)[first:end]=replacement
                operations=[{'op':'clone','tensor':'a','new_name':'before'},
                            {'op':'scale','tensor':'a','factor':factor},{'op':'add_scalar','tensor':'a','value':add},
                            {'op':'set_slice','tensor':'a','start':first,'stop':end,'value':replacement},
                            {'op':'permute','tensor':'a','axes':axes},{'op':'permute','tensor':'a','axes':inv},
                            {'op':'reshape','tensor':'a','shape':[int(exp.size)]}, {'op':'reshape','tensor':'a','shape':list(shape)}]
                plan=surgery.dry_run(source,operations)
                self.assertEqual(plan['parameter_delta'],int(source_values.size))
                output=self.base/f'der-{i}.safetensors'; info=surgery.apply_operations(source,operations,output)
                self.assertEqual(digest(source),before)
                np.testing.assert_array_equal(modelio.read_tensor(output,'a'),exp)
                self.assertEqual(modelio.raw_tensor(output,'before')[2],source_values.tobytes())
                self.assertEqual(modelio.raw_tensor(output,'int')[2],integer.tobytes())
                stored=json.loads(Path(info['manifest_path']).read_text())
                self.assertEqual(stored['output_sha256'],digest(output))
                self.assertEqual(stored['source_fingerprints'][0]['sha256'],before)
                # Invalid shape must never create a derivative or mutate original.
                invalid=self.base/f'invalid-{i}.safetensors'
                with self.assertRaises(ValueError):surgery.apply_operations(source,[{'op':'reshape','tensor':'a','shape':[int(exp.size)+1]}],invalid)
                self.assertFalse(invalid.exists());self.assertFalse(Path(str(invalid)+".manifest.json").exists());self.assertEqual(digest(source),before)

if __name__=='__main__':unittest.main()
