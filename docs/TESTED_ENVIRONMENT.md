# Tested environment and release reproducibility

The local source was exercised on an x86_64 cloud Linux CPU environment,
Python 3.12, not on the owner's physical Windows RTX 3070 or Apple Silicon.
Software versions observed in the full optional Python test environment:

| Component | Observed version |
|---|---|
| NumPy | 2.6.0 |
| FastAPI | 0.141.1 |
| Uvicorn | 0.52.1 |
| python-multipart | 0.0.32 |
| httpx | 0.29.0 |
| PyTorch | 2.9.1+cpu |
| Transformers | 5.3.0 |
| Safetensors | 0.8.0 |
| Hugging Face Hub | 1.33.0 |
| ONNX parser | 1.24.0 |
| MCP | 1.29.0 |
| scikit-learn | 1.8.0 |
| Node.js | 24.24.0 |
| npm | 11.21.3 |

Versions here are observed, not a platform-independent dependency lock.
Use `requirements.txt` and the npm lockfile for the local lab. Optional
native runtime users must install the Torch wheel appropriate to their device
and driver. The benchmark report captures its own runtime, dtype, source
hash and thread count where applicable. The voice experiments used separate
optional environments and pinned model/card hashes, see [voice model budget](voice-model-budget.md).

The application was built using real TypeScript/Vite production tooling and
tested through React DOM against actual localhost FastAPI, including real
tiny native Llama and text-only checkpoint export, not fabricated mock
responses. Chromium browser screenshot/pixel acceptance could not be tested
in this container because the available wrapper lacked its actual executable;
no visual screenshot is represented as an observed result. The architecture
SVG is a diagram, not a captured running UI. Windows PowerShell launch scripts
are supplied, but actual Windows execution has not been verified here.

The repository's GitHub Actions workflow is manual-only; no paid runner or
remote training job was dispatched. Use local tests for verification:

```bash
python -m unittest discover -s tests -v
cd frontend
npm ci
npm run typecheck
npm run build
npm run test:dom
```

Optional dependencies enable more tests; skipped tests are not passing actual
native validation. Preserve original models and only share verified source code,
sanitized aggregate/synthetic reports, and the small source bundle. The
provided `tools/verify_source_release.py` scans committed regular source blobs
for common weight/audio artifacts and credentials; it is not a full security
certification.
