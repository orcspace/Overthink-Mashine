import json
import math
import struct
import tempfile
import unittest
from pathlib import Path
import numpy as np
from overthink import modelio as io


class ModelIOTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def sample(self, name="model.safetensors"):
        file = self.root / name
        io.write_safetensors(file, [
            ("model.embed_tokens.weight","F32",[2,2],io.encode_tensor(np.array([[1,2],[0,4]]),"F32")),
            ("model.layers.0.mlp.gate_proj.weight","BF16",[2,2],io.encode_tensor(np.array([[1,2],[-3,4]]),"BF16")),
            ("model.layers.1.attn.weight","F32",[4],io.encode_tensor(np.array([0,np.nan,np.inf,-np.inf]),"F32")),
            ("scalar","I64",[],io.encode_tensor(np.array(7),"I64")),
            ("empty","F32",[0,2],b""),
        ])
        return file

    def manual(self, header, payload, name="manual.safetensors"):
        data = json.dumps(header).encode()
        path = self.root / name
        path.write_bytes(struct.pack("<Q",len(data)) + data + payload)
        return path

    def test_inferred_architecture_sanitizes_noninteger_hints(self):
        file=self.sample()
        (self.root/"config.json").write_text('{"model_type":["not","family"],"hidden_size":true,"num_hidden_layers":-1}')
        model=io.inspect_model(file)
        self.assertEqual(model["config"]["model_type"],["not","family"])
        self.assertEqual(model["architecture"]["family"],"unknown")
        self.assertIsNone(model["architecture"]["hidden_size"])
        self.assertEqual(model["architecture"]["layer_count"],2)

    def test_config_rejects_nonfinite_and_overflow(self):
        file=self.sample()
        for value in ("1e999","-1e999","NaN","Infinity"):
            with self.subTest(value=value):
                (self.root/"config.json").write_text('{"some_float":'+value+'}')
                with self.assertRaises(io.ModelFormatError):
                    io.inspect_model(file)
        (self.root/"config.json").write_text('{"some_float":1e-12}')
        model=io.inspect_model(file)
        self.assertEqual(model["config"]["some_float"],1e-12)

    def test_inspect_and_architecture(self):
        file = self.sample()
        (self.root / "config.json").write_text(json.dumps({"model_type":"qwen3_5","text_config":{
            "num_hidden_layers": 2, "hidden_size": 2, "layer_types":["linear_attention","full_attention"]}}))
        model = io.inspect_model(file)
        self.assertEqual(model["format"],"safetensors")
        self.assertEqual(model["parameters"],13)
        self.assertEqual(model["bytes"],48)
        self.assertEqual(model["architecture"]["layer_count"],2)
        self.assertEqual(model["architecture"]["family"],"qwen3_5")
        self.assertFalse(model["architecture"]["verified_runtime_graph"])
        self.assertIn("full_attention",[x["type"] for x in model["architecture"]["nodes"]])
        self.assertEqual(len(model["tensors"]),5)

    def test_bf16_and_exact_raw(self):
        file=self.sample()
        name="model.layers.0.mlp.gate_proj.weight"
        a=io.read_tensor(file,name)
        self.assertEqual(a.dtype,np.float32)
        np.testing.assert_array_equal(a,[[1,2],[-3,4]])
        dtype, shape, raw=io.raw_tensor(file,name)
        self.assertEqual((dtype,shape),("BF16",[2,2]))
        self.assertEqual(raw,io.encode_tensor(a,dtype))
        dtype, shape, it=io.stream_tensor(file,name)
        self.assertEqual(b"".join(it),raw)
        self.assertEqual(io.read_tensor(file,"scalar").shape,())
        self.assertEqual(io.read_tensor(file,"empty").shape,(0,2))

    def test_sample_and_nonfinite(self):
        file=self.sample()
        view=io.tensor_view(file,"model.embed_tokens.weight",1,2)
        self.assertEqual(view["values"],[2.0,0.0])
        self.assertEqual(view["stats"]["scope"],"sample")
        self.assertEqual(view["stats"]["sparsity"],0.5)
        self.assertEqual(view["heatmap"]["rows"],1)
        view=io.tensor_view(file,"model.layers.1.attn.weight")
        self.assertEqual(view["values"],[0,None,None,None])
        self.assertEqual(view["stats"]["nan_count"],1)
        self.assertEqual(view["stats"]["inf_count"],2)
        json.dumps(view,allow_nan=False)
        self.assertEqual(io.tensor_view(file,"empty")["values"],[])
        for offset, limit in [(-1,1),(999,2),(0,0),(0,20000),(False,3)]:
            with self.assertRaises(ValueError):
                io.tensor_view(file,"model.embed_tokens.weight",offset,limit)

    def test_reject_overlap_or_holes(self):
        for name, h, p in [
            ("overlap",{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},
                        "b":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}},bytes(4)),
            ("gap",{"a":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}},bytes(8)),
            ("trailing",{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}},bytes(8)),
            ("wrongsize",{"a":{"dtype":"F32","shape":[9],"data_offsets":[0,4]}},bytes(4)),
        ]:
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    io.inspect_model(self.manual(h,p,name+".safetensors"))

    def test_reject_bad_header_duplicate_pickle(self):
        path=self.root / "duplicate.safetensors"
        bad=b'{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}'
        path.write_bytes(struct.pack("<Q",len(bad))+bad+b"x")
        with self.assertRaises(ValueError): io.inspect_model(path)
        path.write_bytes(struct.pack("<Q",2**50)+b"{}")
        with self.assertRaises(ValueError): io.inspect_model(path)
        pt=self.root/"model.pt"; pt.write_bytes(b"pickle")
        with self.assertRaises(ValueError): io.inspect_model(pt)

    def test_sharded_index(self):
        for i in [1,2]:
            io.write_safetensors(self.root/f"shard-{i}.safetensors",
                                [(f"w{i}","F32",[1],io.encode_tensor(np.array([i]),"F32"))])
        index=self.root/"model.safetensors.index.json"
        index.write_text(json.dumps({"weight_map":{"w1":"shard-1.safetensors","w2":"shard-2.safetensors"}}))
        m=io.inspect_model(self.root)
        self.assertEqual(m["parameters"],2)
        self.assertEqual(io.read_tensor(self.root,"w2").item(),2)
        index.write_text(json.dumps({"weight_map":{"w1":"../shard-1.safetensors"}}))
        with self.assertRaises(ValueError): io.inspect_model(self.root)
        index.write_text(json.dumps({"weight_map":{"no_such_name":"shard-1.safetensors"}}))
        with self.assertRaises(ValueError): io.inspect_model(self.root)

    def test_atomic_writer(self):
        file=self.root/"new.safetensors"
        io.write_safetensors(file,[("a","U8",[4],iter([b"a",b"bcd"]))])
        self.assertEqual(io.raw_tensor(file,"a")[2],b"abcd")
        before=file.read_bytes()
        with self.assertRaises(FileExistsError): io.write_safetensors(file,[])
        self.assertEqual(file.read_bytes(),before)
        bad=self.root/"bad.safetensors"
        with self.assertRaises(ValueError):
            io.write_safetensors(bad,[("a","U8",[4],iter([b"ab"]))])
        self.assertFalse(bad.exists())
        self.assertEqual([p.name for p in self.root.iterdir()],["new.safetensors"])

    def test_gguf_unknown_dtype_requires_positive_span(self):
        st=lambda s:struct.pack("<Q",len(s.encode()))+s.encode()
        h=b"GGUF"+struct.pack("<IQQ",3,2,0)
        h+=st("unknown")+struct.pack("<IQIQ",1,32,999,0)
        h+=st("known")+struct.pack("<IQIQ",1,1,0,0)
        h+=bytes((-len(h))%32)
        path=self.root/"overlapping.gguf"
        path.write_bytes(h+struct.pack("<f",1.0))
        with self.assertRaises(io.ModelFormatError):io.inspect_model(path)

    def test_gguf_metadata_and_read(self):
        st=lambda s: struct.pack("<Q",len(s.encode()))+s.encode()
        header=b"GGUF"+struct.pack("<IQQ",3,2,1)
        header+=st("general.architecture")+struct.pack("<I",8)+st("llama")
        header+=st("f32")+struct.pack("<IQIQ",1,2,0,0)
        header+=st("quant")+struct.pack("<IQIQ",1,32,2,32)
        header+=b"\0" * ((-len(header))%32)
        path=self.root/"toy.gguf"
        path.write_bytes(header+struct.pack("<ff",1,2)+bytes(24+18))
        m=io.inspect_model(path)
        self.assertEqual(m["format"],"gguf")
        self.assertFalse(m["editable"])
        self.assertEqual(m["parameters"],34)
        self.assertEqual(m["bytes"],26)
        np.testing.assert_array_equal(io.read_tensor(path,"f32"),[1,2])
        with self.assertRaises(ValueError): io.read_tensor(path,"quant")
        with self.assertRaises(ValueError): io.raw_tensor(path,"f32")
        self.assertEqual(m["architecture"]["family"],"llama")

    def test_unsupported_numeric_dtype(self):
        path=self.root/"f8.safetensors"
        io.write_safetensors(path,[("w","F8_E4M3",[2],b"aa")])
        self.assertFalse(io.inspect_model(path)["tensors"][0]["readable"])
        self.assertEqual(io.raw_tensor(path,"w")[2],b"aa")
        with self.assertRaises(ValueError): io.read_tensor(path,"w")

    def test_extreme_float_histogram_and_exact_int64(self):
        large = np.finfo(np.float64).max
        file = self.root / "extreme.safetensors"
        io.write_safetensors(file, [
            ("f64", "F64", [2], io.encode_tensor([large, large],"F64")),
            ("u64", "U64", [2], io.encode_tensor(np.array([0,2**64-1],dtype=np.uint64),"U64")),
        ], metadata={"format":"pt"})
        view = io.tensor_view(file,"f64")
        json.dumps(view, allow_nan=False)
        self.assertEqual(sum(view["histogram"]["counts"]),2)
        view = io.tensor_view(file,"u64")
        self.assertEqual(view["exact_values"],["0",str(2**64-1)])
        self.assertEqual(io.inspect_model(file)["metadata"],{"format":"pt"})

    def test_integer_encode_rejects_wrap_and_truncation(self):
        with self.assertRaises(ValueError): io.encode_tensor([256],"U8")
        with self.assertRaises(ValueError): io.encode_tensor([1.2],"I32")
        with self.assertRaises(ValueError): io.encode_tensor([float(2**63)],"I64")
        with self.assertRaises(ValueError): io.encode_tensor([float(2**64)],"U64")
        with self.assertRaises(ValueError): io.encode_tensor([1e40],"F32")


if __name__=="__main__":
    unittest.main()
