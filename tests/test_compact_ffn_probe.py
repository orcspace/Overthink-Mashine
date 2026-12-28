import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments import compact_ffn_probe as probe


class CompactFFNTests(unittest.TestCase):
    def fixture(self):
        rng=np.random.default_rng(19)
        x=rng.normal(size=(24,5)).astype(np.float32)
        gate=rng.normal(size=(16,5)).astype(np.float32)
        up=rng.normal(size=(16,5)).astype(np.float32)
        down=rng.normal(size=(5,16)).astype(np.float32)
        train=np.arange(18)
        test=np.arange(18,24)
        return x,gate,up,down,train,test

    def test_full_width_and_matched_widths(self):
        report,packs,a,y=probe.compact_probe(*self.fixture())
        self.assertLessEqual(report["full_width_max_abs"],1e-6)
        self.assertEqual([n["width"] for n in report["modes"]],[12,8])
        for width,p in packs.items():
            self.assertEqual(p[0].shape,(width,5))
            self.assertEqual(p[1].shape,(width,5))
            self.assertEqual(p[2].shape,(5,width))
            self.assertTrue(all(v.flags.c_contiguous for v in p))
        for m in report["modes"]:
            self.assertEqual(len(m["metrics"]["random"]["per_seed"]),5)
            self.assertEqual(m["metrics"]["selected_calibration_method"]["held_out"]["samples"],6)

    def test_heldout_perturb_does_not_change_fit(self):
        fixture=self.fixture()
        report1,packs1,_,_=probe.compact_probe(*fixture)
        x,gate,up,down,train,test=fixture
        altered=x.copy()
        altered[test] *= 300
        report2,packs2,_,_=probe.compact_probe(altered,gate,up,down,train,test)
        for first,second in zip(report1["modes"],report2["modes"]):
            self.assertEqual(first["inner_calibration"], second["inner_calibration"])
        for k,v in packs1.items():
            for t1,t2 in zip(v,packs2[k]):
                np.testing.assert_array_equal(t1,t2)
        self.assertNotEqual(report1["modes"][0]["metrics"]["selected_calibration_method"]["held_out"],
                            report2["modes"][0]["metrics"]["selected_calibration_method"]["held_out"])

    def test_salience_picks_largest_isolated_contribution(self):
        a=np.array([[1,10,1,0],[1,-10,1,0]],dtype=np.float32)
        down=np.array([[1,1,20,100]],dtype=np.float32)
        np.testing.assert_array_equal(probe.pick_channels(a,down,2),[1,2])

    def test_ridge_refit_improves_known_relation(self):
        rng=np.random.default_rng(777)
        a=rng.normal(size=(40,4)).astype(np.float32)
        y=a@rng.normal(size=(4,3)).astype(np.float32)
        prior=np.zeros((3,4),dtype=np.float32)
        norm=np.maximum(np.linalg.norm(y,axis=1),1e-6)
        d=probe.ridge_refit(a[:30],y[:30],prior,norm[:30],.01)
        self.assertLess(float(np.mean((a[30:]@d.T-y[30:])**2)),float(np.mean(y[30:]**2))*.02)

    def test_group_dispatch_matches_explicit_selected_channels(self):
        x,g,u,d,train,test=self.fixture()
        a=probe.silu(x@g.T)*(x@u.T); y=a@d.T
        groups=[probe.pack(g,u,d,np.arange(i*2,(i+1)*2)) for i in range(8)]
        router=probe._group_router(x,a,y,d,train,4)
        scores=x[test]@router[0]+router[1]
        routes=np.argsort(-scores,axis=1,kind="stable")[:,:4]
        expected=[]
        for row,route in zip(test,routes):
            ids=np.concatenate([np.arange(i*2,(i+1)*2) for i in route])
            expected.append(probe.forward(x[row:row+1],*probe.pack(g,u,d,ids))[0])
        actual=probe._group_forward(x[test],groups,router,4)
        np.testing.assert_allclose(actual,expected,rtol=1e-5,atol=1e-5)

    def test_invalid_split_and_report_cli(self):
        x,g,u,d,train,test=self.fixture()
        with self.assertRaises(ValueError):
            probe.validate(x,g,u,d,train,np.array([1,19,20,21]))
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            bad=root/"bad.npz";np.savez(bad,x=x)
            with self.assertRaises(ValueError):probe.load_npz(bad)
            capture=root/"fixture.npz"
            np.savez(capture,x=x,gate=g,up=u,down=d,train_idx=train,test_idx=test)
            output=root/"aggregate.json"
            result=probe.run(capture,output,threads=1,repeats=5)
            obj=json.loads(output.read_text())
            self.assertEqual(obj,result)
            self.assertEqual(obj["split"],{"calibration":18,"held_out":6,"provided":True})
            self.assertEqual(obj["microbenchmark"]["repeats"],5)
            self.assertNotIn("weights",obj)
            with self.assertRaises(FileExistsError):probe.run(capture,output,threads=1,repeats=5)


if __name__=="__main__":
    unittest.main()
