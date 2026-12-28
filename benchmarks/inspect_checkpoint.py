"""Reproducible metadata/bounded tensor inspection benchmark; never loads model runtime."""
import argparse
import json
import math
from pathlib import Path
import statistics
import time
try:
    import resource
except ImportError:  # Windows
    resource = None
from overthink.modelio import inspect_model, tensor_view


def summary(values):
    ordered = sorted(values)
    return {"n": len(values), "p50": statistics.median(values),
            "p95": ordered[math.ceil(len(values)*.95)-1], "min": min(values), "max": max(values)}


def benchmark(source, tensor_name, repeats=30, revision=None):
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss if resource else None
    start = time.perf_counter()
    metadata = inspect_model(source)
    first_ms = (time.perf_counter()-start)*1000
    tensor = next((item for item in metadata["tensors"]
                   if item["name"] == tensor_name), None)
    if not tensor or tensor["params"] < 256 or not tensor.get("readable", True):
        raise ValueError("Choose a readable tensor with at least 256 values")
    meta, view = [], []
    for i in range(repeats):
        start = time.perf_counter()
        inspect_model(source)
        meta.append((time.perf_counter()-start)*1000)
        start = time.perf_counter()
        tensor_view(source,tensor_name,(i*256) % (tensor["params"]-255),256)
        view.append((time.perf_counter()-start)*1000)
    after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss if resource else None
    return {"source_revision":revision,"params":metadata["parameters"],
            "tensor_count":len(metadata["tensors"]),"first_inspect_ms":first_ms,
            "warm_inspect_ms":summary(meta),"bounded_256_tensor_view_ms":summary(view),
            "process_peak_rss_delta_platform_units":after-before if before is not None else None,
            "peak_rss_platform_units":after,
            "limitations":"Local metadata/section reads only; not model inference. RSS units platform dependent."}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("tensor")
    parser.add_argument("--revision")
    parser.add_argument("--repeats",type=int,default=30)
    args=parser.parse_args()
    if not 1<=args.repeats<=1000:
        parser.error("repeats must be 1–1000")
    print(json.dumps(benchmark(args.source,args.tensor,args.repeats,args.revision),indent=2))
