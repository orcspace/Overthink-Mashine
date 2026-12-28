import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from overthink import modelio,surgery


class LayerGraphTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        self.src=self.root/"source"
        self.src.mkdir()
        self.prefix="model.language_model.layers"
        self.file=self.src/"model.safetensors"
        self.types=["linear_attention","full_attention","linear_attention"]
        (self.src/"config.json").write_text(json.dumps({"text_config":{"num_hidden_layers":3,"layer_types":self.types}}))
        entries=[]
        for i,kind in enumerate(self.types):
            parts=["mlp.gate_proj.weight","input_layernorm.weight",("linear_attn" if kind=="linear_attention" else "self_attn")+".weight"]
            for j,part in enumerate(parts):
                arr=np.full((2,2),100*i+j,dtype=np.float32)
                entries.append((f"{self.prefix}.{i}.{part}","F32",list(arr.shape),arr.tobytes()))
        entries.append(("model.vision.layers.0.weight","F32",[2],np.array([1.,2.],np.float32).tobytes()))
        modelio.write_safetensors(self.file,entries)
        self.before=self.file.read_bytes()

    def tearDown(self):
        self.assertEqual(self.before,self.file.read_bytes())
        self.tmp.cleanup()

    def test_swap_whole_prefix(self):
        ops=[{"op":"layer_swap","a":0,"b":1,"prefix":self.prefix}]
        plan=surgery.dry_run(self.src,ops)
        graph=plan["graph_edits"][0]
        self.assertEqual(graph["final_layer_types"],[self.types[1],self.types[0],self.types[2]])
        self.assertEqual(graph["final_to_original_layer"],[1,0,2])
        self.assertEqual(plan["parameter_delta"],0)
        self.assertFalse(plan["runtime_compatible"])
        output=self.root/"swap.safetensors"
        surgery.apply_operations(self.src,ops,output)
        for i,old in enumerate([1,0,2]):
            self.assertEqual(modelio.raw_tensor(output,f"{self.prefix}.{i}.mlp.gate_proj.weight"),
                             modelio.raw_tensor(self.src,f"{self.prefix}.{old}.mlp.gate_proj.weight"))
        self.assertEqual(modelio.raw_tensor(output,"model.vision.layers.0.weight"),
                         modelio.raw_tensor(self.src,"model.vision.layers.0.weight"))
        # Layer-specific tensors moved, not just shared keys.
        names={t["name"] for t in modelio.inspect_model(output)["tensors"]}
        self.assertIn(f"{self.prefix}.0.self_attn.weight",names)
        self.assertNotIn(f"{self.prefix}.0.linear_attn.weight",names)

    def test_drop_clone_reorder_chain(self):
        ops=[
            {"op":"layer_drop","index":1},
            {"op":"layer_clone","index":1,"insert_at":0},
            {"op":"layer_reorder","order":[2,0,1]},
        ]
        plan=surgery.dry_run(self.src,ops)
        graph=plan["graph_edits"][0]
        self.assertEqual(graph["final_count"],3)
        self.assertEqual(graph["final_to_original_layer"],[2,2,0])
        self.assertEqual(graph["final_layer_types"],[self.types[2],self.types[2],self.types[0]])
        self.assertEqual(graph["proposed_config_patch"],[
            {"path":"text_config.num_hidden_layers","value":3},
            {"path":"text_config.layer_types","value":["linear_attention"]*3}])
        output=self.root/"derivative.safetensors"
        surgery.apply_operations(self.src,ops,output)
        for i,old in enumerate([2,2,0]):
            self.assertEqual(modelio.raw_tensor(output,f"{self.prefix}.{i}.mlp.gate_proj.weight"),
                         modelio.raw_tensor(self.src,f"{self.prefix}.{old}.mlp.gate_proj.weight"))

    def test_drop_count_and_clone_count(self):
        drop=surgery.dry_run(self.src,[{"op":"layer_drop","index":1}])
        self.assertEqual(drop["parameter_delta"],-12)
        self.assertEqual(drop["graph_edits"][0]["final_count"],2)
        clone=surgery.dry_run(self.src,[{"op":"layer_clone","index":1}])
        self.assertEqual(clone["parameter_delta"],12)
        self.assertEqual(clone["graph_edits"][0]["final_count"],4)

    def test_bad_layers_rejected(self):
        for op in ({"op":"layer_swap","a":0,"b":0},
                   {"op":"layer_drop","index":99},
                   {"op":"layer_clone","index":1,"insert_at":-1},
                   {"op":"layer_reorder","order":[0,0,2]},
                   {"op":"layer_drop","index":0,"prefix":"model.vision.layers"}):
            with self.subTest(op=op), self.assertRaises(ValueError):
                surgery.dry_run(self.src,[op])


if __name__=="__main__":
    unittest.main()
