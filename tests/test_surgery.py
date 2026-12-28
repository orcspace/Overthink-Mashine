import itertools
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from overthink import modelio, surgery


class SurgeryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.src = self.root / "source.safetensors"
        self.prefix = "model.layers.3.mlp"
        rng = np.random.default_rng(42)
        self.ffn = {
            "gate": rng.normal(size=(8, 3)).astype(np.float32),
            "up": rng.normal(size=(8, 3)).astype(np.float32),
            "down": rng.normal(size=(3, 8)).astype(np.float32),
        }
        self.data = np.arange(12, dtype=np.float32).reshape(3,4)
        self.integer = np.array([2**63-1, -(2**63), 17], dtype=np.int64)
        entries = [
            ("weight", "F32", list(self.data.shape), self.data.tobytes()),
            ("integer", "I64", list(self.integer.shape), self.integer.tobytes()),
        ]
        for name, arr in self.ffn.items():
            entries.append((f"{self.prefix}.{name}_proj.weight", "F32", list(arr.shape), arr.tobytes()))
        modelio.write_safetensors(self.src, entries)
        self.before = self.src.read_bytes()

    def tearDown(self):
        self.assertEqual(self.src.read_bytes(), self.before, "Source must stay immutable")
        self.tmp.cleanup()

    def apply(self, operations, name="result.safetensors"):
        output = self.root/name
        report = surgery.apply_operations(self.src, operations, output)
        self.assertTrue(output.exists())
        manifest = json.loads(Path(report["manifest_path"]).read_text())
        self.assertEqual(manifest["output_sha256"], report["output_sha256"])
        self.assertEqual(report["validation"], "export_metadata_verified")
        return output, report

    def test_arithmetic_and_slice(self):
        ops = [
            {"op": "scale", "tensor":"weight","factor":2},
            {"op": "add_scalar", "tensor":"weight","value":1},
            {"op": "set_slice", "tensor":"weight","start":2,"stop":5,"value":-7},
            {"op": "set_slice", "tensor":"integer","start":1,"stop":2,"value":2**63-1},
        ]
        plan = surgery.dry_run(self.src, ops)
        self.assertEqual(plan["parameter_delta"],0)
        self.assertEqual(plan["validation"],"metadata_preflight_only")
        self.assertFalse(plan["structural"])
        expected = self.data*2 + 1
        expected.reshape(-1)[2:5] = -7
        actual, report = self.apply(ops)
        np.testing.assert_array_equal(modelio.read_tensor(actual,"weight"), expected)
        np.testing.assert_array_equal(modelio.read_tensor(actual,"integer"), [2**63-1, 2**63-1,17])
        for n in ("gate","up","down"):
            key = f"{self.prefix}.{n}_proj.weight"
            self.assertEqual(modelio.raw_tensor(self.src,key), modelio.raw_tensor(actual,key))
        self.assertEqual(report["parameter_delta"],0)

    def test_zero_and_clone(self):
        actual, report = self.apply([
            {"op":"clone","tensor":"weight","new_name":"backup"},
            {"op":"zero","tensor":"weight"},
        ])
        self.assertEqual(report["parameter_delta"],12)
        self.assertTrue(report["structural"])
        np.testing.assert_array_equal(modelio.read_tensor(actual,"backup"),self.data)
        np.testing.assert_array_equal(modelio.read_tensor(actual,"weight"),np.zeros_like(self.data))

    def test_rename_split_merge_exact_bits(self):
        actual, report = self.apply([
            {"op":"rename","tensor":"weight","new_name":"renamed"},
            {"op":"split","tensor":"renamed","names":["left","right"],"axis":1,"sizes":[1,3]},
            {"op":"merge","tensors":["left","right"],"new_name":"weight","axis":-1},
        ])
        self.assertEqual(report["parameter_delta"],0)
        self.assertEqual(modelio.raw_tensor(actual,"weight"),modelio.raw_tensor(self.src,"weight"))
        self.assertFalse(any(n in ("left","right","renamed") for n in [t["name"] for t in modelio.inspect_model(actual)["tensors"]]))

    def test_permute_reshape_and_replace(self):
        actual,report = self.apply([
            {"op":"permute","tensor":"weight","axes":[1,0]},
            {"op":"reshape","tensor":"weight","shape":[12]},
            {"op":"clone","tensor":"weight","new_name":"backup"},
            {"op":"replace","tensor":"weight","values":list(range(12))},
            {"op":"replace","tensor":"weight","from_tensor":"backup"},
        ])
        self.assertTrue(report["structural"])
        np.testing.assert_array_equal(modelio.read_tensor(actual,"weight"),self.data.T.flatten())

    def test_compact_ffn_explicit_indices(self):
        indices=[6,1,3,4]
        actual,report=self.apply([{"op":"compact_ffn","prefix":self.prefix,"indices":indices}])
        self.assertEqual(report["parameter_delta"],-36)
        self.assertFalse(report["runtime_compatible"])
        self.assertEqual(report["edits"][0]["compact_width"],4)
        for n,axis in (("gate",0),("up",0),("down",1)):
            out=modelio.read_tensor(actual,f"{self.prefix}.{n}_proj.weight")
            self.assertEqual(out.tobytes(),np.take(self.ffn[n],indices,axis=axis).tobytes())
        self.assertEqual(modelio.raw_tensor(actual,"integer"),modelio.raw_tensor(self.src,"integer"))
        plan=surgery.dry_run(self.src,[{"op":"compact_ffn","prefix":self.prefix,"width":6}])
        self.assertEqual(plan["edits"][0]["selection"],"first_channels_baseline")
        self.assertEqual(plan["edits"][0]["compact_width"],6)

    def test_grouped_moe_all_routes_and_inverse(self):
        actual, report = self.apply([{"op":"grouped_moe","prefix":self.prefix,"groups":4,"copies":2}])
        prefix = self.prefix
        self.assertEqual(report["parameter_delta"], 72 + 24 + 1)
        self.assertFalse(report["runtime_compatible"])
        self.assertEqual(report["runtime_validation"],"not_run")
        np.testing.assert_array_equal(modelio.read_tensor(actual,prefix+".router.weight"),np.zeros((8,3)))
        self.assertEqual(modelio.read_tensor(actual,prefix+".loop_gates.0").item(),0)
        self.assertEqual(report["edits"][0]["expert_count"],8)
        x = np.random.default_rng(23).normal(size=(7,3)).astype(np.float32)
        def silu(v):
            return v/(1+np.exp(-v))
        baseline = (silu(x@self.ffn["gate"].T)*(x@self.ffn["up"].T))@self.ffn["down"].T
        for route in itertools.product((0,1),repeat=4):
            result = np.zeros_like(baseline)
            for g,c in enumerate(route):
                p = f"{prefix}.experts.{g}.{c}."
                gate,up,down = [modelio.read_tensor(actual,p+part) for part in ("gate","up","down")]
                result += (silu(x@gate.T)*(x@up.T))@down.T
            np.testing.assert_allclose(baseline,result,atol=1e-5,rtol=1e-5)
        gate_parts = [modelio.read_tensor(actual,f"{prefix}.experts.{g}.0.gate") for g in range(4)]
        self.assertEqual(np.concatenate(gate_parts,axis=0).tobytes(),self.ffn["gate"].tobytes())

    def test_invalid_plans_do_not_write(self):
        bad=[
            {"op":"scale","tensor":"integer","factor":2},
            {"op":"scale","tensor":"weight","factor":float("nan")},
            {"op":"set_slice","tensor":"integer","start":0,"stop":1,"value":2**63},
            {"op":"set_slice","tensor":"weight","start":0,"stop":13,"value":1},
            {"op":"clone","tensor":"weight","new_name":"integer"},
            {"op":"split","tensor":"weight","names":["a","b"],"axis":0},
            {"op":"merge","tensors":["weight","integer"],"new_name":"m","axis":0},
            {"op":"grouped_moe","prefix":self.prefix,"groups":3,"copies":2},
        ]
        for i,op in enumerate(bad):
            out = self.root/f"bad{i}.safetensors"
            with self.subTest(op=op):
                with self.assertRaises(ValueError):
                    surgery.dry_run(self.src,[op])
                with self.assertRaises(ValueError):
                    surgery.apply_operations(self.src,[op],out)
                self.assertFalse(out.exists())

    def test_overflow_aborts_export(self):
        out = self.root/"overflow.safetensors"
        with self.assertRaises(ValueError):
            surgery.apply_operations(self.src,[{"op":"scale","tensor":"weight","factor":1e100}],out)
        self.assertFalse(out.exists())
        self.assertFalse(Path(str(out)+".manifest.json").exists())

    def test_existing_derivative_not_overwritten(self):
        actual, _ = self.apply([{"op":"zero","tensor":"weight"}])
        before = actual.read_bytes()
        with self.assertRaises(FileExistsError):
            surgery.apply_operations(self.src,[{"op":"zero","tensor":"integer"}],actual)
        self.assertEqual(before,actual.read_bytes())
        with self.assertRaises((ValueError,FileExistsError)):
            surgery.apply_operations(self.src,[{"op":"zero","tensor":"weight"}],self.src)

    def test_compare(self):
        actual, _ = self.apply([
            {"op":"add_scalar","tensor":"weight","value":2},
            {"op":"clone","tensor":"integer","new_name":"new"},
        ])
        report=surgery.compare_models(self.src,actual)
        self.assertEqual(report["added"],["new"])
        self.assertIn("weight",report["changed"])
        metric = next(m for m in report["numeric"] if m["name"] == "weight")
        self.assertEqual(metric["max_abs"],2)
        self.assertEqual(metric["mean_abs"],2)


if __name__=="__main__":
    unittest.main()
