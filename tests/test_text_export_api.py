import io,json,threading,time,tempfile,unittest,zipfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from fastapi.testclient import TestClient
from overthink import modelio,text_export
from overthink.api import create_app

class TextProjectionApiTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.src=self.root/"source";self.src.mkdir()
        cfg={"model_type":"qwen3_5","text_config":{"model_type":"qwen3_5_text","tie_word_embeddings":True,
            "num_hidden_layers":1,"hidden_size":4,"vocab_size":8,"intermediate_size":8,"mtp_num_hidden_layers":1}}
        (self.src/"config.json").write_text(json.dumps(cfg));(self.src/"tokenizer_config.json").write_text("{}")
        items=[]
        for name,shape in [("model.language_model.embed_tokens.weight",[8,4]),("model.language_model.norm.weight",[4]),
            ("model.language_model.layers.0.mlp.gate_proj.weight",[8,4]),("model.language_model.layers.0.mlp.up_proj.weight",[8,4]),
            ("model.language_model.layers.0.mlp.down_proj.weight",[4,8]),("model.visual.patch_embed.weight",[3,4]),("mtp.fc.weight",[4,4])]:
            a=np.arange(np.prod(shape),dtype="<f4").reshape(shape)
            items.append((name,"F32",shape,a.tobytes()))
        modelio.write_safetensors(self.src/"model.safetensors",items)
        self.source_bytes=(self.src/"model.safetensors").read_bytes()
        self.registry=self.root/"registry"
        self.client=TestClient(create_app(self.registry),base_url="http://localhost")
        self.client.__enter__();self.addCleanup(self.client.__exit__,None,None,None)
        r=self.client.post("/api/models/import",json={"path":str(self.src)})
        self.assertEqual(r.status_code,200,r.text);self.mid=r.json()["id"]
        self.route=f"/api/models/{self.mid}/text-only"

    def wait_job(self,job):
        for _ in range(100):
            state=self.client.get("/api/jobs/"+job).json()
            if state["status"] in ("complete","failed","cancelled"):return state
            time.sleep(.02)
        self.fail("job not done")

    def test_plan_export_history_bundle_and_standalone_runtime_target(self):
        r=self.client.post(self.route+"/plan",json={})
        self.assertEqual(r.status_code,200,r.text);p=r.json()
        self.assertEqual(p["source_tensors"],7);self.assertEqual(p["text_tensors"],5)
        self.assertEqual(p["removed_parameters"],28)
        self.assertEqual(p["removed_vision_parameters"],12);self.assertEqual(p["removed_mtp_parameters"],16)
        self.assertEqual(p["new_config"]["model_type"],"qwen3_5_text")
        self.assertEqual(len(self.client.get("/api/models").json()["models"]),1)
        r=self.client.post(self.route+"/export",json={"name":"Text derivative"})
        self.assertEqual(r.status_code,200,r.text)
        result=self.wait_job(r.json()["job_id"])
        self.assertEqual(result["status"],"complete",result)
        d=result["result"];did=d["id"]
        self.assertTrue(d["text_export"]["all_kept_payloads_byte_exact"])
        self.assertEqual(d["parent_id"],self.mid)
        self.assertEqual(d["config"]["model_type"],"qwen3_5_text")
        self.assertEqual((self.src/"model.safetensors").read_bytes(),self.source_bytes)
        h=self.client.get(f"/api/models/{did}/history").json()
        self.assertIsNone(h["manifest"]);self.assertEqual(h["history"][1]["id"],self.mid)
        self.assertTrue(h["text_export"]["source_unchanged"])
        dld=self.client.get(f"/api/models/{did}/download")
        self.assertEqual(dld.status_code,200,dld.text if dld.status_code!=200 else "")
        with zipfile.ZipFile(io.BytesIO(dld.content)) as archive:
            self.assertEqual(set(archive.namelist()),{"model.safetensors","config.json","tokenizer_config.json","text-export-report.json"})
        with patch("overthink.runtime.inspect_runtime",return_value={"loaded":True}) as mock:
            r=self.client.post(f"/api/models/{did}/runtime",json={})
            self.assertEqual(r.status_code,200,r.text)
            self.assertEqual(Path(mock.call_args.args[0]),self.registry/"models"/did)
            self.assertNotIn("base_model_dir",mock.call_args.kwargs)
        self.assertEqual(self.client.post(f"/api/models/{did}/text-only/plan").status_code,422)
        # Independent text-only checkpoint does not reuse its historical parent.
        (self.src/"tokenizer_config.json").write_text('{"changed":true}')
        with patch("overthink.activations.list_activation_modules",return_value={"modules":[]}):
            r=self.client.post(f"/api/models/{did}/activation-modules",json={})
            self.assertEqual(r.status_code,200,r.text)
        self.assertEqual(self.client.post(self.route+"/plan").status_code,409)

    def test_cancel_before_commit_removes_only_new_folder(self):
        created=threading.Event();proceed=threading.Event();original=text_export.export
        def slow(*args,**kwargs):
            r=original(*args,**kwargs);created.set()
            if not proceed.wait(4):raise RuntimeError("test timeout")
            return r
        with patch("overthink.text_export.export",side_effect=slow):
            r=self.client.post(self.route+"/export",json={})
            self.assertEqual(r.status_code,200,r.text);job=r.json()["job_id"]
            self.assertTrue(created.wait(4))
            self.assertTrue(self.client.post(f"/api/jobs/{job}/cancel").json()["cancel_requested"])
            proceed.set();state=self.wait_job(job)
            self.assertEqual(state["status"],"cancelled",state)
        self.assertEqual(len(self.client.get("/api/models").json()["models"]),1)
        self.assertEqual(list((self.registry/"models").iterdir()),[])
        self.assertEqual((self.src/"model.safetensors").read_bytes(),self.source_bytes)

    def test_reject_unknown_and_source_change(self):
        demo=self.client.post("/api/models/demo").json()["id"]
        self.assertEqual(self.client.post(f"/api/models/{demo}/text-only/plan").status_code,422)
        (self.src/"tokenizer_config.json").write_text('{"changed":true}')
        self.assertEqual(self.client.post(self.route+"/plan").status_code,409)

if __name__=="__main__":unittest.main()
