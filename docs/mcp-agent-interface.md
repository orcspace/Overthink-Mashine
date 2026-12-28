# Overthink Machine: local stdio MCP interface

The workbench now has an optional Model Context Protocol server using the official Python MCP SDK's FastMCP implementation. It speaks MCP over **stdio only**: the client starts a subprocess, no TCP/HTTP/SSE listener or remote model access exists. The regular HTTP API and CLI are separate interfaces.

## Install and configure

From the repository, in the Python environment that the coding agent can run:

```sh
python -m pip install -e '.[mcp]'
python -m overthink.mcp_server --workspace /absolute/path/to/model-workspace
```

Add `onnx` to the extras if ONNX inspection is desired (`.[mcp,onnx]`). The MCP server does not require Torch/Transformers, load models for execution, download weights, or access a network. In the client, choose an actual Python interpreter from your own environment and an **existing dedicated model directory**, not your home directory or filesystem root. Standard MCP client JSON configuration example:

```json
{
  "mcpServers": {
    "overthink-machine": {
      "command": "/absolute/path/to/venv/bin/python",
      "args": ["-m", "overthink.mcp_server", "--workspace", "/absolute/path/to/model-workspace"]
    }
  }
}
```

For local TOML-configured MCP clients that accept `mcp_servers` entries, the same subprocess pattern is:

```toml
[mcp_servers.overthink_machine]
command = "/absolute/path/to/venv/bin/python"
args = ["-m", "overthink.mcp_server", "--workspace", "/absolute/path/to/model-workspace"]
```

No client's personal configuration is modified automatically. The entry point `overthink-mcp` is also installed by the package.

## Tools and permissions

| MCP tool | Meaning |
|---|---|
| `inspect_model(path, offset, limit)` | Header/config summary, tensor inventory page, graph summary and counts. Large config/metadata blocks and shard listings are capped. |
| `architecture_view(path, node_offset, edge_offset, group_offset, limit)` | Bounded pages of graph nodes/edges/group summaries. Safetensors/GGUF connection hints are inferred, ONNX top-level graph is serialized, neither is verified runtime execution. |
| `tensor_view(path, name, offset, limit)` | Bounded numeric samples and statistics, including explicitly approximate supported GGUF decoded samples. |
| `plan_operations(path, operations, offset, limit)` | Safetensors dry-run: validates a JSON array of operations and reports predicted edits/parameters/bytes/paginated tensor metadata only. |
| `compare_models(a, b, sample_limit, max_numeric, offset, limit)` | Bounded sampled numeric comparison and paginated change lists, not full equivalence. |
| `apply_operations(path, operations, output, offset, limit)` | **Not registered by default.** Requires explicit server startup with `--allow-write`. Creates a new Safetensors derivative and adjacent manifest only; original remains intact, output must not exist. |

Inventory/graph page limit is 1–512; tensor numeric sample retains the modelio cap, and comparison samples/operation JSON are bounded. Paths must be relative to the configured workspace and may not use absolute paths, `..` traversal, drive-relative paths, symlink/junction components, ADS colons, reserved DOS devices (even with extensions), Windows-forbidden characters or trailing spaces/dots. The same component policy applies on every platform and to indexed shard names and derivative output basenames. A sole `.` selects the explicitly authorized workspace root. The server rejects a replaced workspace root by filesystem identity. Existing model internals (indexed shards/configs) are validated by modelio. Output must be `.safetensors` in an existing directory. The original checkpoint, its directory-based source package and preexisting derivative/manifest may not be overwritten. GGUF and ONNX are inspection-only. Derivative publication is no-replace; on failed verification, cleanup is guarded by the published file identity to avoid deleting an observed replacement. The filesystem trust boundary is local user ownership of the workspace: this is not an operating-system sandbox against another hostile local process racing filesystem changes or creating hard links. Use only a dedicated, trusted model directory and normal OS access controls. Do not store unrelated sensitive files there.

Only enable writes when actually intended:

```sh
python -m overthink.mcp_server --workspace /absolute/path/to/model-workspace --allow-write
```

An agent should inspect, submit a plan, check the predicted effects, request any relevant owner approval and only then apply to a new path. Example tool arguments (all paths relative to the configured directory):

```json
{"path":"base/model.safetensors","operations":[{"op":"cast_dtype","tensor":"model.layers.0.mlp.gate_proj.weight","dtype":"F16"}]}
```

After review, the write-enabled `apply_operations` receives the same JSON array plus an unused output such as `"output":"derivatives/model-f16.safetensors"`. Export metadata verification does not establish behavior or executable runtime compatibility. No automatic runtime loading or publication is offered by this server.

## Actual protocol validation

Tests run `python -m unittest discover -s tests -p test_mcp_server.py -v`. They use official SDK client sessions and real stdio subprocess servers (MCP SDK 1.29.0 tested), initialize the protocol, list tools, retrieve a tensor, verify rejection of traversal, confirm write tool absence by default and apply a derivative when opted in. Unit fixtures also verify symlink/absolute path refusal, Windows alias rejection on POSIX as well, workspace replacement rejection, malicious shard names, no overwrite and exact source preservation. No full model is loaded or remote service called.
