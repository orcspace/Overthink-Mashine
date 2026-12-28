import io
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
import zipfile

from fastapi.testclient import TestClient
import numpy as np

from overthink import modelio
from overthink.api import create_app
from overthink.cli import main

class ApiTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)
        self.app=create_app(self.root/"registry")
        self.client=TestClient(self.app,base_url="http://localhost")
    def tearDown(self):
        self.client.close()
        self.temp.cleanup()

    def demo(self):
        r=self.client.post("/api/models/demo")
        self.assertEqual(r.status_code,200,r.text)
        return r.json()

    def weights(self,path:Path):
        a=np.arange(12,dtype="<f4").reshape(3,4)
        modelio.write_safetensors(path,[("layers.0.weight","F32",list(a.shape),a.tobytes())])
        return a

    def test_demo_tensor_preview(self):
        result=self.demo()
        mid=result["id"]
        self.assertEqual(result["format"],"safetensors")
        self.assertEqual(result["config"]["overthink_fixture"],True)
        r=self.client.get(f"/api/models/{mid}/tensor",params={"name":"model.layers.0.mlp.gate_proj.weight","offset":1,"limit":5})
        self.assertEqual(r.status_code,200,r.text)
        self.assertEqual(r.json()["count"],5)
        self.assertEqual(len(r.json()["values"]),5)
        self.assertEqual(self.client.get(f"/api/models/{mid}").json()["id"],mid)

    def test_registry_reloads(self):
        d=self.demo()
        with TestClient(create_app(self.root/"registry"),base_url="http://localhost") as other:
            self.assertEqual(other.get("/api/models").json()["models"][0]["id"],d["id"])
            self.assertEqual(other.get(f"/api/models/{d['id']}").status_code,200)

    def test_real_import_apply_compare_history_download(self):
        src=self.root/"fixture.safetensors"
        arr=self.weights(src)
        original=src.read_bytes()
        a=self.client.post("/api/models/import",json={"path":str(src)})
        self.assertEqual(a.status_code,200,a.text)
        base=a.json()["id"]
        ops=[{"op":"scale","tensor":"layers.0.weight","factor":3}]
        plan=self.client.post(f"/api/models/{base}/plan",json={"operations":ops})
        self.assertEqual(plan.status_code,200,plan.text)
        self.assertEqual(plan.json()["parameter_delta"],0)
        res=self.client.post(f"/api/models/{base}/apply",json={"operations":ops,"name":"scaled"})
        self.assertEqual(res.status_code,200,res.text)
        new=res.json()
        self.assertNotEqual(new["id"],base)
        self.assertEqual(src.read_bytes(),original)
        b=self.client.get(f"/api/models/{new['id']}/tensor",params={"name":"layers.0.weight"})
        np.testing.assert_array_equal(np.array(b.json()["values"]).reshape(arr.shape),arr*3)
        comp=self.client.post("/api/compare",json={"base_id":base,"other_id":new["id"]})
        self.assertEqual(comp.status_code,200,comp.text)
        self.assertIn("layers.0.weight",comp.json()["changed"])
        history=self.client.get(f"/api/models/{new['id']}/history").json()
        self.assertEqual(len(history["history"]),2)
        self.assertEqual(history["history"][1]["id"],base)
        self.assertIsNotNone(history["manifest"])
        download=self.client.get(f"/api/models/{new['id']}/download")
        self.assertEqual(download.status_code,200)
        with zipfile.ZipFile(io.BytesIO(download.content)) as z:
            self.assertIn("model.safetensors",z.namelist())
            self.assertIn("model.safetensors.manifest.json",z.namelist())

    def test_external_registered_source_change_requires_reimport(self):
        path=self.root/"fixture.safetensors"
        self.weights(path)
        imported=self.client.post("/api/models/import",json={"path":str(path)}).json()
        mid=imported["id"]
        original=path.read_bytes()
        path.write_bytes(original) # same bytes, new file mutation identity
        detail=self.client.get(f"/api/models/{mid}")
        self.assertEqual(detail.status_code,200,detail.text)
        self.assertTrue(detail.json()["source_changed"])
        response=self.client.post(f"/api/models/{mid}/plan",json={"operations":[{"op":"zero","tensor":"layers.0.weight"}]})
        self.assertEqual(response.status_code,409,response.text)
        self.assertEqual(self.client.post("/api/models/import",json={"path":str(path)}).status_code,200)

    def test_upload_real_checkpoint(self):
        src=self.root/"fixture.safetensors"
        self.weights(src)
        resp=self.client.post("/api/models/upload",files=[("files",("sample.safetensors",src.read_bytes(),"application/octet-stream"))])
        self.assertEqual(resp.status_code,200,resp.text)
        self.assertEqual(resp.json()["parameters"],12)
        download=self.client.get(f"/api/models/{resp.json()['id']}/download")
        self.assertEqual(download.content,src.read_bytes())

    def test_bad_inputs(self):
        invalid=self.root/"unsafe.pt"; invalid.write_bytes(b"pickle content")
        self.assertEqual(self.client.post("/api/models/import",json={"path":str(invalid)}).status_code,415)
        bad=self.client.post("/api/models/upload",files=[("files",("../escape.safetensors",b"bad"))])
        self.assertEqual(bad.status_code,400)
        self.assertFalse((self.root/"escape.safetensors").exists())
        malformed=self.client.post("/api/models/upload",files=[("files",("broken.safetensors",b"malformed"))])
        self.assertGreaterEqual(malformed.status_code,400)
        self.assertEqual(self.client.get("/api/models").json()["models"],[])
        d=self.demo()
        self.assertEqual(self.client.get("/api/models/unknown").status_code,404)
        bad_plan=self.client.post(f"/api/models/{d['id']}/plan",json={"operations":[{"op":"delete-everything"}]})
        self.assertGreaterEqual(bad_plan.status_code,400)
        self.assertEqual(len(self.client.get("/api/models").json()["models"]),1)

    def test_cross_origin_write_denied(self):
        response=self.client.post("/api/models/demo",headers={"origin":"https://hostile.example"})
        self.assertEqual(response.status_code,403)

    def test_rebinding_host_rejected_even_when_origin_matches(self):
        result=self.client.post("/api/models/demo",headers={"host":"evil.example","origin":"http://evil.example"})
        self.assertEqual(result.status_code,403)
        self.assertEqual(self.client.get("/api/models",headers={"host":"evil.example"}).status_code,403)

    def test_single_upload_retains_associated_config(self):
        src=self.root/"fixture.safetensors"
        self.weights(src)
        config=json.dumps({"model_type":"llama","hidden_size":4}).encode()
        res=self.client.post("/api/models/upload",files=[
            ("files",("model.safetensors",src.read_bytes())),("files",("config.json",config))])
        self.assertEqual(res.status_code,200,res.text)
        self.assertEqual(res.json()["config"]["model_type"],"llama")

    def test_single_shard_package_bundle_and_metadata_identity(self):
        src=self.root/"fixture.safetensors"
        self.weights(src)
        config=json.dumps({"model_type":"llama","hidden_size":4}).encode()
        tokenizer=b'{"model":{"type":"WordLevel"}}'
        index=json.dumps({"weight_map":{"layers.0.weight":"model.safetensors"}}).encode()
        res=self.client.post("/api/models/upload",files=[
            ("files",("model.safetensors",src.read_bytes())),("files",("CONFIG.JSON",config)),
            ("files",("TOKENIZER.JSON",tokenizer)),("files",("MODEL.SAFETENSORS.INDEX.JSON",index))])
        self.assertEqual(res.status_code,200,res.text)
        mid=res.json()["id"]
        download=self.client.get(f"/api/models/{mid}/download")
        self.assertEqual(download.status_code,200,download.text if download.status_code!=200 else "")
        with zipfile.ZipFile(io.BytesIO(download.content)) as z:
            self.assertEqual(set(z.namelist()),{"model.safetensors","config.json","tokenizer.json","model.safetensors.index.json"})
        record=self.app.state.registry.lookup(mid)
        (Path(record["path"]).parent/"generation_config.json").write_text("{}")
        self.assertEqual(self.client.get(f"/api/models/{mid}/download").status_code,409)

    def test_upload_aliases_metadata_bound_and_index(self):
        src=self.root/"fixture.safetensors"
        self.weights(src)
        for alias in ("CON .safetensors","NUL.safetensors","LPT1 .safetensors"):
            res=self.client.post("/api/models/upload",files=[("files",(alias,src.read_bytes()))])
            self.assertEqual(res.status_code,400,res.text)
        with patch("overthink.api.MAX_ARTIFACT_JSON",5):
            res=self.client.post("/api/models/upload",files=[("files",("model.safetensors",src.read_bytes())),
                                                            ("files",("CONFIG.JSON",b'{"hidden_size":2}'))])
            self.assertEqual(res.status_code,413,res.text)
        bad_index=json.dumps({"weight_map":{"missing.weight":"model.safetensors"}}).encode()
        res=self.client.post("/api/models/upload",files=[("files",("model.safetensors",src.read_bytes())),
                                                        ("files",("model.safetensors.index.json",bad_index))])
        self.assertEqual(res.status_code,422,res.text)

    def test_download_omits_unreferenced_shards(self):
        folder=self.root/"indexed";folder.mkdir()
        a=folder/"model-00001-of-00002.safetensors"
        b=folder/"model-00002-of-00002.safetensors"
        self.weights(a)
        modelio.write_safetensors(b,[("layers.1.weight","F32",[1],np.ones(1,dtype="<f4").tobytes())])
        unrelated=folder/"unrelated.safetensors"; self.weights(unrelated)
        (folder/"model.safetensors.index.json").write_text(json.dumps({"weight_map":{
            "layers.0.weight":a.name,"layers.1.weight":b.name}}))
        r=self.client.post("/api/models/import",json={"path":str(folder)})
        self.assertEqual(r.status_code,200,r.text)
        result=self.client.get(f"/api/models/{r.json()['id']}/download")
        self.assertEqual(result.status_code,200,result.text if result.status_code!=200 else "")
        with zipfile.ZipFile(io.BytesIO(result.content)) as z:
            self.assertEqual(set(z.namelist()),{a.name,b.name,"model.safetensors.index.json"})

    def test_pinned_hf_import_defaults_to_offline(self):
        def mock_download(repo,revision,dest,local_files_only,max_bytes):
            self.assertTrue(local_files_only)
            self.assertEqual(revision,"a"*40)
            dest.mkdir()
            self.weights(dest/"model.safetensors")
            return {"repo_id":repo,"revision":revision,"directory":str(dest),"local_files_only":local_files_only}
        with patch("overthink.runtime.download_hf",side_effect=mock_download):
            r=self.client.post("/api/models/hf-import",json={"repo_id":"org/model","revision":"a"*40})
        self.assertEqual(r.status_code,200,r.text)
        self.assertEqual(r.json()["parameters"],12)
        self.assertTrue(r.json()["import"]["local_files_only"])
        self.assertEqual(self.client.post("/api/models/hf-import",json={"repo_id":"org/model","revision":"main"}).status_code,422)

    def test_chunked_json_body_limit(self):
        # Content-Length absent so middleware must count received bytes.
        def chunks():
            yield b'{"path":"'
            yield b'x'*1000
            yield b'"}'
        with patch("overthink.api.MAX_JSON",64):
            response=self.client.post("/api/models/import",content=chunks(),
                                      headers={"content-type":"application/json"})
        self.assertEqual(response.status_code,413,response.text)

    def test_chunked_upload_body_limit(self):
        def multipart():
            yield b'--XYZ\r\nContent-Disposition: form-data; name="files"; filename="fake.safetensors"\r\nContent-Type: application/octet-stream\r\n\r\n'
            yield b'x'*4096
            yield b'\r\n--XYZ--\r\n'
        with patch("overthink.api.MAX_UPLOAD",64),patch("overthink.api.MULTIPART_OVERHEAD",256):
            response=self.client.post("/api/models/upload",content=multipart(),
                                      headers={"content-type":"multipart/form-data; boundary=XYZ"})
        self.assertEqual(response.status_code,413,response.text)
        self.assertEqual(self.client.get("/api/models").json()["models"],[])

    def test_graph_runtime_routing_and_label_no_original_parity(self):
        d=self.demo()
        mid=d["id"]
        operations=[{"op":"compact_ffn","prefix":"model.layers.0.mlp","width":16}]
        r=self.client.post(f"/api/models/{mid}/apply",json={"operations":operations,"name":"compact"})
        self.assertEqual(r.status_code,200,r.text)
        nid=r.json()["id"]
        with patch("overthink.graph_runtime.validate_graph_execution",
                   return_value={"passed":True,"check_count":4,"max_abs":1e-6}) as graph:
            res=self.client.post("/api/validate",json={"base_id":mid,"other_id":nid})
            self.assertEqual(res.status_code,200,res.text)
            data=res.json()
            self.assertEqual(data["validation_kind"],"graph_execution_cache_consistency")
            self.assertEqual(data["parity_with_original"],"not_expected")
            self.assertTrue(graph.called)
            explicit=self.client.post(f"/api/models/{nid}/validate-graph",json={"steps":2})
            self.assertEqual(explicit.status_code,200,explicit.text)
        with patch("overthink.graph_runtime.inspect_graph_runtime",return_value={"loaded":True}) as graph:
            result=self.client.post(f"/api/models/{nid}/runtime",json={})
            self.assertEqual(result.status_code,200,result.text)
            self.assertTrue(graph.called)

    def test_optional_runtime_failure_is_structured(self):
        from overthink import runtime
        d=self.demo()
        with patch("overthink.runtime.inspect_runtime",side_effect=runtime.RuntimeUnavailable("Install runtime extras")):
            r=self.client.post(f"/api/models/{d['id']}/runtime",json={})
        self.assertEqual(r.status_code,503)
        self.assertIn("Install runtime",r.json()["detail"])

    def test_cancel_async_derivative_before_registration(self):
        from overthink import surgery
        import threading
        created=threading.Event(); proceed=threading.Event()
        original=surgery.apply_operations
        def slow(*args,**kwargs):
            result=original(*args,**kwargs)
            created.set()
            if not proceed.wait(4):
                raise RuntimeError("Timed out in test")
            return result
        d=self.demo(); mid=d["id"]
        with patch("overthink.surgery.apply_operations",side_effect=slow):
            r=self.client.post(f"/api/models/{mid}/apply",json={"operations":[{"op":"zero","tensor":"model.norm.weight"}],"name":"cancelled","background":True})
            self.assertTrue(created.wait(4))
            job=r.json()["job_id"]
            cancel=self.client.post("/api/jobs/"+job+"/cancel")
            self.assertTrue(cancel.json()["cancel_requested"])
            proceed.set()
            until=time.monotonic()+4
            while time.monotonic()<until:
                state=self.client.get("/api/jobs/"+job).json()
                if state["status"] in {"complete","failed","cancelled"}: break
                time.sleep(.03)
            self.assertEqual(state["status"],"cancelled",state)
            self.assertEqual(len(self.client.get("/api/models").json()["models"]),1)

    def test_background_apply(self):
        d=self.demo(); mid=d["id"]
        r=self.client.post(f"/api/models/{mid}/apply",json={"operations":[{"op":"zero","tensor":"model.norm.weight"}],"name":"async","background":True})
        self.assertEqual(r.status_code,200,r.text)
        job=r.json()["job_id"]
        deadline=time.monotonic()+10
        while time.monotonic()<deadline:
            state=self.client.get("/api/jobs/"+job).json()
            if state["status"] in ("complete","failed","cancelled"):
                break
            time.sleep(.05)
        self.assertEqual(state["status"],"complete",state)
        self.assertEqual(state["progress"],1)
        self.assertNotEqual(state["result"]["id"],mid)
    
    def test_cli_uses_actual_engine_and_refuses_remote(self):
        src=self.root/"tiny.safetensors"; self.weights(src)
        import contextlib
        captured=io.StringIO()
        with contextlib.redirect_stdout(captured):
            status=main(["inspect",str(src)])
        self.assertEqual(status,0)
        self.assertEqual(json.loads(captured.getvalue())["parameters"],12)
        err=io.StringIO()
        with contextlib.redirect_stderr(err):
            status=main(["serve","--host","0.0.0.0"])
        self.assertEqual(status,1)
        self.assertIn("loopback",err.getvalue())

from overthink import runtime
@unittest.skipUnless(runtime.available_capabilities()["runtime_available"],"Optional native runtime not installed")
class NativeGraphApiTest(unittest.TestCase):
    def test_real_tiny_native_graph_through_http(self):
        import torch
        from transformers import LlamaConfig,LlamaForCausalLM
        torch.manual_seed(22)
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            config=LlamaConfig(vocab_size=128,hidden_size=32,intermediate_size=64,num_hidden_layers=3,
                              num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=256,
                              tie_word_embeddings=True)
            config._attn_implementation="eager"
            model=LlamaForCausalLM(config).eval()
            source=root/"base"
            model.save_pretrained(source,safe_serialization=True)
            with TestClient(create_app(root/"registry"),base_url="http://localhost") as client:
                original=client.post("/api/models/import",json={"path":str(source)})
                self.assertEqual(original.status_code,200,original.text)
                mid=original.json()["id"]
                prefix=next(x["name"].split(".0.mlp.gate_proj.weight")[0]
                            for x in original.json()["tensors"] if x["name"].endswith(".layers.0.mlp.gate_proj.weight"))
                derivative=client.post(f"/api/models/{mid}/apply",json={"operations":[
                    {"op":"layer_drop","prefix":prefix,"index":1},
                    {"op":"compact_ffn","prefix":prefix+".0.mlp","width":32}],"name":"native graph"})
                self.assertEqual(derivative.status_code,200,derivative.text)
                did=derivative.json()["id"]
                validation=client.post("/api/validate",json={"base_id":mid,"other_id":did,
                                                              "token_ids":[[1,4,5,6]],"steps":3})
                self.assertEqual(validation.status_code,200,validation.text)
                report=validation.json()
                self.assertTrue(report["passed"],report)
                self.assertEqual(report["layer_count"],2)
                self.assertEqual(report["layer_intermediate_sizes"],{"0":32,"1":64})
                self.assertEqual(report["check_count"],4)
                self.assertEqual(report["parity_with_original"],"not_expected")
                native=client.post(f"/api/models/{did}/runtime",json={})
                self.assertEqual(native.status_code,200,native.text)
                self.assertTrue(native.json()["graph_adapter"])

if __name__=="__main__":
    unittest.main()
