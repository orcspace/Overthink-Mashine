import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
import time
import overthink
from overthink import runtime
from fastapi.testclient import TestClient
from overthink.api import create_app

class ActivationRouteTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.fake=SimpleNamespace(inspect_activations=Mock(return_value={"activations":[],"ablation":None}),
                                  list_activation_modules=Mock(return_value={"modules":["model.layers.0.mlp"]}))
        self.patch=patch.object(overthink,"activations",self.fake,create=True);self.patch.start();self.addCleanup(self.patch.stop)
        self.client=TestClient(create_app(Path(self.temp.name)/"reg"),base_url="http://localhost")
        self.client.__enter__();self.addCleanup(self.client.__exit__,None,None,None)
        self.mid=self.client.post("/api/models/demo").json()["id"]
        self.route=f"/api/models/{self.mid}/activations"
        self.module="model.layers.0.mlp"

    def test_module_list_and_probe_kwargs(self):
        r=self.client.post(f"/api/models/{self.mid}/activation-modules",json={})
        self.assertEqual(r.status_code,200,r.text)
        self.assertEqual(r.json()["modules"],[self.module])
        self.assertEqual(self.fake.list_activation_modules.call_args.kwargs["graph_execution"],False)
        r=self.client.post(self.route,json={"modules":[self.module],"token_ids":[1,2,3],"max_samples":17,
                                            "ablation":{"module":self.module,"channels":[0,2]}})
        self.assertEqual(r.status_code,200,r.text)
        args,kwargs=self.fake.inspect_activations.call_args
        self.assertTrue(Path(args[0]).is_dir())
        self.assertEqual(args[1:],([self.module],[1,2,3]))
        self.assertEqual(kwargs["max_samples"],17);self.assertEqual(kwargs["graph_execution"],False)
        self.assertEqual(kwargs["ablation"],{"module":self.module,"channels":[0,2]})
        self.assertIsNone(kwargs["source_revision"])

    def test_invalid_requests_no_model_load(self):
        base={"modules":[self.module],"token_ids":[1]}
        variants=[
            {**base,"modules":[self.module]*2},
            {**base,"modules":[self.module]*5},
            {**base,"modules":["../../secret"]},
            {**base,"token_ids":[True]},
            {**base,"token_ids":[1]*65},
            {**base,"max_samples":1025},
            {**base,"extra":"payload"},
            {**base,"ablation":{"module":"other","channels":[0]}},
            {**base,"ablation":{"module":self.module,"channels":[0,0]}},
            {**base,"ablation":{"module":self.module,"channels":[-1]}},
        ]
        for body in variants:
            with self.subTest(body=body):
                self.assertEqual(self.client.post(self.route,json=body).status_code,422)
        self.fake.inspect_activations.assert_not_called()

    def test_background_job(self):
        result=self.client.post(self.route,json={"modules":[self.module],"token_ids":[1],"background":True})
        self.assertEqual(result.status_code,200,result.text)
        job=result.json()["job_id"]
        for _ in range(30):
            r=self.client.get("/api/jobs/"+job)
            self.assertEqual(r.status_code,200,r.text)
            if r.json()["status"] in ("complete","failed"):
                self.assertEqual(r.json()["status"],"complete",r.text)
                self.fake.inspect_activations.assert_called_once()
                return
            time.sleep(.02)
        self.fail("Background activation probe did not complete")

@unittest.skipUnless(runtime.available_capabilities()["runtime_available"],"Optional native runtime unavailable")
class NativeActivationRouteTests(unittest.TestCase):
    def test_real_tiny_llama_activation_and_ablation(self):
        import torch
        from transformers import LlamaConfig,LlamaForCausalLM
        torch.manual_seed(42);torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); path=root/"native"
            model=LlamaForCausalLM(LlamaConfig(vocab_size=64,hidden_size=16,intermediate_size=32,
                num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,tie_word_embeddings=True)).eval()
            model.save_pretrained(path,safe_serialization=True)
            before=(path/"model.safetensors").read_bytes()
            with TestClient(create_app(root/"reg"),base_url="http://localhost") as client:
                r=client.post("/api/models/import",json={"path":str(path)})
                self.assertEqual(r.status_code,200,r.text);mid=r.json()["id"]
                r=client.post(f"/api/models/{mid}/activation-modules",json={})
                self.assertEqual(r.status_code,200,r.text)
                name="model.layers.0.mlp.gate_proj"
                self.assertIn(name,r.json()["modules"])
                r=client.post(f"/api/models/{mid}/activations",json={"modules":[name],"token_ids":[1,2,3],
                    "max_samples":7,"ablation":{"module":name,"channels":[0,1]}})
                self.assertEqual(r.status_code,200,r.text);x=r.json()
                obs=x["activations"][0]
                self.assertTrue(obs["executed"]);self.assertEqual(obs["shape"],[1,3,32])
                self.assertEqual(obs["sample_count"],7)
                self.assertFalse(x["ablation"]["weights_modified"])
                self.assertGreater(x["ablation"]["logit_difference"]["max_abs"],0)
            self.assertEqual((path/"model.safetensors").read_bytes(),before)

if __name__=="__main__":unittest.main()
