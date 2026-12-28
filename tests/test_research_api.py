import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from overthink.api import create_app
from overthink import research

class ResearchTests(unittest.TestCase):
    def test_curated_endpoint(self):
        with tempfile.TemporaryDirectory() as td, TestClient(create_app(Path(td)/"registry"),base_url="http://localhost") as client:
            response=client.get("/api/research")
            self.assertEqual(response.status_code,200)
            result=response.json()
            self.assertEqual(set(result),{"reports"})
            self.assertTrue(result["reports"])
            self.assertEqual(client.get("/api/research?path=/etc/passwd").json(),result)
            for item in result["reports"]:
                self.assertEqual(set(item),{"id","title","scope","provenance","source","status","sha256","limitations","metrics"})
                self.assertFalse(Path(item["source"]).is_absolute())
                self.assertNotIn("..",Path(item["source"]).parts)
                self.assertIn(item["status"],{"measured","synthetic","target_unmeasured"})
                if item["status"]=="target_unmeasured":
                    self.assertEqual(item["metrics"],[])
                else:
                    self.assertEqual(len(item["sha256"]),64)
                    self.assertTrue(item["metrics"])
                    for metric in item["metrics"]:
                        self.assertIn(type(metric["value"]),(int,float,bool,type(None)))
            self.assertEqual(client.post("/api/research",json={"path":"/etc/passwd"}).status_code,405)

    def test_approved_numbers_only_and_symlink_block(self):
        report=research.Report("test","Test","reports/f.json","measured","scope","fixed",(),
                  (research.m("count","count"),research.m("raw","secret"),research.m("object","nested")))
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)/"repo"; folder=root/"reports";folder.mkdir(parents=True)
            outside=Path(td)/"private.json"; outside.write_text('{"count":999}')
            p=folder/"f.json"; p.write_text(json.dumps({"count":3,"secret":"private local path","nested":{"pw":"do not expose"}}))
            with patch.object(research,"_REPO",root),patch.object(research,"REPORTS",(report,)):
                item=research.list_research()["reports"][0]
                self.assertEqual(item["metrics"],[{"label":"count","value":3}])
                self.assertNotIn("private local path",str(item))
                self.assertNotIn("do not expose",str(item))
                p.unlink();p.symlink_to(outside)
                blocked=research.list_research()["reports"][0]
                self.assertEqual(blocked["status"],"target_unmeasured");self.assertEqual(blocked["metrics"],[])
                self.assertIsNone(blocked["sha256"])
                p.unlink()
                missing=research.list_research()["reports"][0]
                self.assertEqual(missing["metrics"],[])

    def test_partial_report_status_guard(self):
        report=research.Report("test","Test","report.json","measured","scope","fixed",(),
            (research.m("count","full.count"),),require_status=("full.status","complete"))
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);p=root/"report.json"
            with patch.object(research,"_REPO",root),patch.object(research,"REPORTS",(report,)):
                p.write_text(json.dumps({"full":{"status":"in_progress","count":2}}))
                item=research.list_research()["reports"][0]
                self.assertEqual(item["status"],"target_unmeasured");self.assertEqual(item["metrics"],[])
                p.write_text(json.dumps({"full":{"status":"complete","count":3}}))
                item=research.list_research()["reports"][0]
                self.assertEqual(item["status"],"measured");self.assertEqual(item["metrics"],[{"label":"count","value":3}])

if __name__=="__main__":unittest.main()
