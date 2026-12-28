"""Real localhost API-path matrix diagnostic latency; no native model load."""
from __future__ import annotations
import argparse,hashlib,json,platform,statistics,tempfile,time
from pathlib import Path
from fastapi.testclient import TestClient
from overthink.api import create_app


def percentile(vals,p):
    values=sorted(vals);pos=(len(values)-1)*p
    lo=int(pos);hi=min(lo+1,len(values)-1)
    return values[lo]+(values[hi]-values[lo])*(pos-lo)


def bench(source:Path,tensor:str,repeats:int):
    if not 3<=repeats<=100:raise ValueError("repeats must be 3..100")
    with tempfile.TemporaryDirectory() as d, TestClient(create_app(Path(d)/"registry"),base_url="http://localhost") as c:
        imported=c.post("/api/models/import",json={"path":str(source)})
        imported.raise_for_status();mid=imported.json()["id"]
        route=f"/api/models/{mid}/tensor/diagnostics"
        def once(n):
            start=time.perf_counter_ns()
            r=c.get(route,params={"name":tensor,"max_rows":n,"max_cols":n})
            r.raise_for_status();v=r.json()
            elapsed=(time.perf_counter_ns()-start)/1e6
            # Hash the response excluding variable timing fields if any; no raw weights saved.
            digest=hashlib.sha256(json.dumps(v,sort_keys=True,separators=(",",":")).encode()).hexdigest()
            return elapsed,digest,v
        first={n:once(n) for n in (32,64)}
        data={n:[] for n in (32,64)}
        for rep in range(repeats):
            for n in ((32,64) if rep%2==0 else (64,32)):
                elapsed,h,_=once(n)
                if h!=first[n][1]:raise RuntimeError("Nondeterministic matrix diagnostic response")
                data[n].append(elapsed)
        variants={}
        for n,values in data.items():
            _,h,v=first[n]
            variants[str(n)]={"sample_shape":v["sampled_shape"],"bytes_read":v["bytes_read"],"sample_count":v["sample_count"],
                              "scope":v["scope"],"response_sha256":h,"first_ms":first[n][0],
                              "warm_p50_ms":statistics.median(values),"warm_p95_ms":percentile(values,.95),
                              "repeats":repeats,"effective_rank_sample":v["effective_rank"]}
        return {"scope":"Actual local FastAPI TestClient request→JSON; file-backed deterministic matrix diagnostic. No browser, network, full matrix, native model or inference. CPU concurrent research workload may affect timing; OS caches not reset.",
                "tensor":tensor,"model_parameters":imported.json()["parameters"],"tensor_count":len(imported.json()["tensors"]),
                "host":platform.machine(),"variants":variants}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("source",type=Path);p.add_argument("tensor");p.add_argument("--repeats",type=int,default=20)
    p.add_argument("--output",type=Path);p.add_argument("--revision")
    a=p.parse_args();r=bench(a.source,a.tensor,a.repeats);r["source_revision"]=a.revision
    text=json.dumps(r,indent=2)+"\n"
    if a.output:
        if a.output.exists():raise FileExistsError(a.output)
        a.output.write_text(text)
    print(text)


if __name__=="__main__":main()
