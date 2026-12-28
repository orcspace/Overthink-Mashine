"""Deterministic bounded byte-format and surgery property probes.

No giant tensors, arbitrary executable files, model downloads, or random seed
from the environment. Fixtures are independently encoded and compared against
NumPy and optionally the official Safetensors library.
"""
from __future__ import annotations
import json
import os
import struct
import tempfile
import unittest
from unittest.mock import patch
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


    def test_random_bf16_split_merge_permutation_preserves_raw_bit_patterns(self):
        for i in range(24):
            with self.subTest(seed=SEED,case=i):
                rank=int(self.rng.integers(2,5)); shape=tuple(int(x) for x in self.rng.integers(2,5,size=rank))
                a=self.rng.integers(0,2**16,size=shape,dtype=np.uint16).astype('<u2')
                a.reshape(-1)[:2]=[0x7fc1,0x8000]  # NaN payload and signed zero
                axis=int(self.rng.integers(rank)); cut=int(self.rng.integers(1,shape[axis])); axes=[int(x) for x in self.rng.permutation(rank)]
                inv=[int(x) for x in np.argsort(axes)]
                source=fixture(self.base/f'bf-{i}.safetensors',[('bits','BF16',shape,a.tobytes())]);before=digest(source)
                dest=self.base/f'bf-derived-{i}.safetensors'
                # Negative equivalent axis exercises normalization separately.
                ops=[{'op':'split','tensor':'bits','axis':axis-rank,'names':['left','right'],'sizes':[cut,shape[axis]-cut]},
                     {'op':'merge','tensors':['left','right'],'axis':axis,'new_name':'bits'},
                     {'op':'permute','tensor':'bits','axes':axes},{'op':'permute','tensor':'bits','axes':inv}]
                surgery.apply_operations(source,ops,dest)
                self.assertEqual(modelio.raw_tensor(dest,'bits'),('BF16',list(shape),a.tobytes()))
                self.assertEqual(digest(source),before)

    def test_overflow_and_nonfinite_json_config_rejected(self):
        source=fixture(self.base/'config-model.safetensors',[('a','F32',(1,),np.array([1.],dtype='<f4').tobytes())])
        config=self.base/'config.json'
        for number in ('1e999','-1e999','NaN','Infinity','-Infinity'):
            config.write_text('{"value":'+number+'}')
            with self.subTest(number=number),self.assertRaises(ValueError):modelio.inspect_model(source)
        config.write_text('{"value":1e-12}')
        self.assertEqual(modelio.inspect_model(source)['config']['value'],1e-12)

    def test_actual_stream_chunk_boundary_and_exact_integer_slice(self):
        n=1024*1024//8+11  # first I64 chunk boundary plus eleven values
        ints=np.arange(n,dtype='<i8')+2**53+7
        floats=(np.arange(2*n,dtype='<f4')%31)-15
        source=fixture(self.base/'chunked.safetensors',[('i','I64',(n,),ints.tobytes()),
                                                        ('f','F32',(2*n,),floats.tobytes())])
        before=digest(source); target=self.base/'chunked-derived.safetensors'
        cut=1024*1024//8; new=2**63-1
        ops=[{'op':'set_slice','tensor':'i','start':cut-2,'stop':cut+2,'value':new},
             {'op':'scale','tensor':'f','factor':-3},{'op':'add_scalar','tensor':'f','value':2},
             {'op':'set_slice','tensor':'f','start':2*cut-2,'stop':2*cut+2,'value':9}]
        surgery.apply_operations(source,ops,target)
        iexp=ints.copy(); iexp[cut-2:cut+2]=new
        fexp=floats*-3+2;fexp[2*cut-2:2*cut+2]=9
        self.assertEqual(modelio.raw_tensor(target,'i')[2],iexp.tobytes())
        self.assertEqual(modelio.raw_tensor(target,'f')[2],fexp.tobytes())
        self.assertEqual(digest(source),before)

    def test_non_aligned_stream_fragments_are_reassembled(self):
        values=np.arange(51,dtype='<f4')
        source=fixture(self.base/'frag.safetensors',[('a','F32',(51,),values.tobytes())])
        output=self.base/'frag-derived.safetensors'
        before=digest(source)
        # Simulate odd lower-level stream fragment size, not a production
        # chunk override; dtype alignment must not depend on chunk boundaries.
        with patch('overthink.modelio.CHUNK',13):
            surgery.apply_operations(source,[{'op':'scale','tensor':'a','factor':3},
                                              {'op':'set_slice','tensor':'a','start':3,'stop':19,'value':7}],output)
        expected=values*3;expected[3:19]=7
        self.assertEqual(modelio.raw_tensor(output,'a')[2],expected.tobytes())
        self.assertEqual(digest(source),before)

    def test_portable_output_rejects_windows_ads_and_devices_on_any_host(self):
        src=fixture(self.base/'valid.safetensors',[('a','F32',(1,),np.array([1.],dtype='<f4').tobytes())]);before=digest(src)
        for name in ('model.safetensors:stream.safetensors','NUL.safetensors','COM¹.safetensors','bad*.safetensors'):
            target=self.base/name
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError,'Unsafe portable output filename'):
                    modelio.write_safetensors(target,[('x','F32',[1],b'\x00'*4)])
                with self.assertRaises(ValueError):surgery.apply_operations(src,[{'op':'zero','tensor':'a'}],target)
                self.assertFalse(target.exists());self.assertEqual(digest(src),before)
    def test_checkpoint_member_symlinks_cannot_escape_selected_directory(self):
        outside=self.base/'outside.json'; outside.write_text('{"model_type":"synthetic"}')
        selected=self.base/'selected'; selected.mkdir()
        fixture(selected/'model.safetensors',[('a','F32',(1,),np.array([1.],dtype='<f4').tobytes())])
        linked=selected/'config.json'
        try:linked.symlink_to(outside)
        except OSError as exc:self.skipTest(f'Symlink test unavailable: {exc}')
        with self.assertRaisesRegex(ValueError,'escapes model directory'):
            modelio.inspect_model(selected)
        linked.unlink(); selected.joinpath('model.safetensors').unlink()
        weights=fixture(self.base/'outside.safetensors',[('a','F32',(1,),np.array([1.],dtype='<f4').tobytes())])
        selected.joinpath('weights.safetensors').symlink_to(weights)
        selected.joinpath('model.safetensors.index.json').write_text(json.dumps({'weight_map':{'a':'weights.safetensors'}}))
        with self.assertRaisesRegex(ValueError,'escapes model directory'):
            modelio.inspect_model(selected)

    def test_concurrent_source_change_restore_mtime_fails_closed(self):
        source=fixture(self.base/'source.safetensors',[('a','F32',(2,),np.array([1.,2.],dtype='<f4').tobytes())])
        destination=self.base/'candidate.safetensors'
        write=modelio.write_safetensors
        stat=source.stat()
        def mutate_after_write(*args,**kwargs):
            result=write(*args,**kwargs)
            with source.open('r+b') as fp:
                fp.seek(-4,os.SEEK_END);fp.write(np.array([3.],dtype='<f4').tobytes())
            os.utime(source,ns=(stat.st_atime_ns,stat.st_mtime_ns))
            return result
        with patch('overthink.modelio.write_safetensors',side_effect=mutate_after_write):
            with self.assertRaisesRegex(ValueError,'Source model changed during export'):
                surgery.apply_operations(source,[{'op':'scale','tensor':'a','factor':2}],destination)
        self.assertFalse(destination.exists());self.assertFalse(Path(str(destination)+'.manifest.json').exists())
        # The test deliberately changed source externally; surgery must not try
        # to restore/overwrite someone else's concurrent write.
        np.testing.assert_array_equal(modelio.read_tensor(source,'a'),[1.,3.])

    def test_concurrently_added_config_sidecar_fails_closed(self):
        source=fixture(self.base/'source.safetensors',[('a','F32',(1,),np.array([1.],dtype='<f4').tobytes())])
        destination=self.base/'candidate.safetensors'; config=self.base/'config.json'
        before=digest(source); write=modelio.write_safetensors
        def mutate_after_write(*args,**kwargs):
            result=write(*args,**kwargs); config.write_text('{"model_type":"new"}')
            return result
        with patch('overthink.modelio.write_safetensors',side_effect=mutate_after_write):
            with self.assertRaisesRegex(ValueError,'Source model changed during export'):
                surgery.apply_operations(source,[{'op':'zero','tensor':'a'}],destination)
        self.assertFalse(destination.exists());self.assertFalse(Path(str(destination)+'.manifest.json').exists())
        self.assertEqual(digest(source),before);self.assertTrue(config.exists())

if __name__=='__main__':unittest.main()
