"""Optional local-only stdio Model Context Protocol adapter.

Explicit workspace; read-only by default. No HTTP/SSE, remote downloads,
model execution, arbitrary Python, or paths outside the selected root.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path, PureWindowsPath
from typing import Any
from . import modelio, surgery
from .path_policy import portable_component

MAX_PAGE=512
MAX_CONFIG_RESPONSE=64*1024
MAX_OPERATION_INPUT=2*1024*1024


class Workspace:
    def __init__(self,root:str|Path,allow_write:bool=False):
        self.root=Path(root).expanduser().resolve(strict=True)
        if not self.root.is_dir():raise ValueError('Workspace must be an existing directory')
        self.allow_write=allow_write
        st=self.root.stat();self._root_identity=(st.st_dev,st.st_ino)

    @staticmethod
    def _link(path):
        return path.is_symlink() or getattr(path,'is_junction',lambda:False)()

    def _verify_root(self):
        if self._link(self.root) or not self.root.is_dir():raise ValueError('Workspace root changed')
        st=self.root.stat()
        if (st.st_dev,st.st_ino)!=self._root_identity:raise ValueError('Workspace root changed')

    def locate(self,path:str,*,output=False)->Path:
        # Only caller-relative paths even if an absolute path points inside root.
        # Reject Windows drive-relative/device paths and ambiguous separators too.
        if not isinstance(path,str) or not path or len(path)>4096 or '\x00' in path or '\\' in path:
            raise ValueError('Use a nonempty workspace-relative path')
        self._verify_root()
        lexical=Path(path);win=PureWindowsPath(path)
        if lexical.is_absolute() or win.drive or win.root or '..' in lexical.parts:
            raise ValueError('Absolute or parent-traversal paths are forbidden')
        # Check raw components before pathlib normalizes away dots or separators.
        # A sole '.' intentionally selects the already-authorized workspace root.
        if path != '.' and not all(portable_component(part) for part in path.split('/')):
            raise ValueError('Unsafe portable path component (device name, ADS, trailing dot/space or forbidden character)')
        cursor=self.root
        for i,part in enumerate(lexical.parts):
            cursor=cursor/part
            if self._link(cursor):raise ValueError('Symlink or junction paths are forbidden')
            if i<len(lexical.parts)-1 and not cursor.is_dir():raise ValueError('Parent directory must exist')
        if output:
            if not self.allow_write:raise ValueError('Writes are disabled')
            if cursor.suffix.lower()!='.safetensors' or cursor.exists() or not cursor.parent.is_dir():
                raise ValueError('Output must be a new .safetensors file in an existing workspace directory')
            manifest=Path(str(cursor)+'.manifest.json')
            if manifest.exists() or self._link(manifest):raise ValueError('Derivative sidecar already exists')
            resolved=cursor.parent.resolve(strict=True)/cursor.name
        else:
            resolved=cursor.resolve(strict=True)
            if not (resolved.is_file() or resolved.is_dir()):raise ValueError('Input must be a regular file or directory')
        if not resolved.is_relative_to(self.root):raise ValueError('Path escapes workspace')
        self._verify_root()
        return resolved

    def relative(self,path):
        try:return Path(path).resolve(strict=False).relative_to(self.root).as_posix()
        except (ValueError,TypeError,OSError):return '<outside-workspace>'

    @staticmethod
    def page(offset,limit):
        if type(offset) is not int or offset<0 or type(limit) is not int or not 1<=limit<=MAX_PAGE:
            raise ValueError(f'Offset must be nonnegative, limit 1..{MAX_PAGE}')

    @staticmethod
    def operations(operations):
        if not isinstance(operations,list):raise ValueError('Operations must be JSON array')
        if len(json.dumps(operations,ensure_ascii=False,allow_nan=False).encode())>MAX_OPERATION_INPUT:
            raise ValueError('Operations exceed bounded JSON input cap')
        return operations

    def inspect(self,path,offset=0,limit=128):
        self.page(offset,limit);m=modelio.inspect_model(self.locate(path));tensors=m.pop('tensors');arch=m.pop('architecture')
        m['path']=self.relative(m['path']);files=m['files'];m['files']=[self.relative(p) for p in files[:MAX_PAGE]]
        m['files_count']=len(files);m['files_truncated']=len(files)>MAX_PAGE
        rows=[]
        for t in tensors[offset:offset+limit]:
            row=dict(t);row['source']=self.relative(row['source']);rows.append(row)
        m['tensors']=rows;m['tensor_page']={'offset':offset,'limit':limit,'returned':len(rows),'total':len(tensors)}
        m['architecture']={k:v for k,v in arch.items() if k not in {'groups','nodes','edges'}}|{
            'group_count':len(arch.get('groups',[])),'node_count':len(arch.get('nodes',[])),'edge_count':len(arch.get('edges',[])),
            'note_pagination':'Use architecture_view to retrieve bounded graph pages.'}
        # Large raw config/metadata blobs may exceed an agent's context. Inventory
        # remains complete through pagination and no arbitrary metadata is executed.
        for key in ('config','metadata'):
            data=m.get(key,{})
            if len(json.dumps(data,ensure_ascii=False,allow_nan=False).encode())>MAX_CONFIG_RESPONSE:
                m[key]={'omitted':True,'key_count':len(data),'sample_keys':list(data)[:128]}
        return m

    def architecture(self,path,node_offset=0,edge_offset=0,group_offset=0,limit=128):
        for x in (node_offset,edge_offset,group_offset):self.page(x,limit)
        a=modelio.inspect_model(self.locate(path))['architecture'];result={k:v for k,v in a.items() if k not in {'nodes','edges','groups'}}
        for key,offset in [('nodes',node_offset),('edges',edge_offset),('groups',group_offset)]:
            rows=a.get(key,[]);page=rows[offset:offset+limit]
            if key=='groups':page=[{k:v for k,v in r.items() if k!='tensors'} for r in page]
            result[key]=page;result[key+'_page']={'offset':offset,'limit':limit,'returned':len(page),'total':len(rows)}
        return result

    def tensor(self,path,name,offset=0,limit=256):
        # Preserve modelio's stricter numeric bounds and dtype provenance.
        return modelio.tensor_view(self.locate(path),name,offset,limit)

    def _plan_page(self,r,offset,limit):
        tensors=r.pop('tensors',[]);r['tensors']=tensors[offset:offset+limit]
        r['tensor_page']={'offset':offset,'limit':limit,'returned':len(r['tensors']),'total':len(tensors)}
        for key in ('source','output_path','manifest_path'):
            if key in r:r[key]=self.relative(r[key])
        return r

    def plan(self,path,operations,offset=0,limit=128):
        self.page(offset,limit);ops=self.operations(operations)
        return self._plan_page(surgery.dry_run(self.locate(path),ops),offset,limit)

    def compare(self,a,b,sample_limit=256,max_numeric=32,offset=0,limit=128):
        self.page(offset,limit)
        if type(max_numeric) is not int or not 0<=max_numeric<=128:raise ValueError('max_numeric must be 0..128')
        r=surgery.compare_models(self.locate(a),self.locate(b),sample_limit=sample_limit,max_numeric=max_numeric)
        for key in ('common','added','removed','changed'):
            rows=r[key];r[key]=rows[offset:offset+limit];r[key+'_page']={'offset':offset,'limit':limit,'returned':len(r[key]),'total':len(rows)}
        # Error messages from failed reads are capped, alongside bounded numeric rows.
        r['warnings']=r.get('warnings',[])[:128]
        return r

    def apply(self,path,operations,output,offset=0,limit=128):
        self.page(offset,limit);ops=self.operations(operations)
        if not self.allow_write:raise ValueError('Writes are disabled; restart explicitly with --allow-write')
        source=self.locate(path);dest=self.locate(output,output=True)
        self._verify_root()
        return self._plan_page(surgery.apply_operations(source,ops,dest),offset,limit)


def build_server(workspace:Workspace):
    try:
        from mcp.server.fastmcp import FastMCP
        from mcp.types import ToolAnnotations
    except ImportError as exc:
        raise RuntimeError("Optional MCP SDK unavailable; install with pip install '.[mcp]' or use the typed CLI") from exc
    mode='derivative-write opt-in' if workspace.allow_write else 'read-only'
    server=FastMCP('Overthink Machine',instructions=f'Local explicitly configured model workspace; {mode}; all paths relative to workspace. No network downloads or model execution. Inspect/plan results are paginated; no inferred graph is verified executable.')
    ro=ToolAnnotations(readOnlyHint=True,destructiveHint=False,idempotentHint=True,openWorldHint=False)
    @server.tool(annotations=ro)
    def inspect_model(path:str,offset:int=0,limit:int=128)->dict[str,Any]:
        """Inspect supported local model metadata and one bounded tensor inventory page."""
        return workspace.inspect(path,offset,limit)
    @server.tool(annotations=ro)
    def architecture_view(path:str,node_offset:int=0,edge_offset:int=0,group_offset:int=0,limit:int=128)->dict[str,Any]:
        """Page graph hints/serialized graph. Not runtime execution verification."""
        return workspace.architecture(path,node_offset,edge_offset,group_offset,limit)
    @server.tool(annotations=ro)
    def tensor_view(path:str,name:str,offset:int=0,limit:int=256)->dict[str,Any]:
        """Bounded flat numeric sample, histogram and approximate flags where applicable."""
        return workspace.tensor(path,name,offset,limit)
    @server.tool(annotations=ro)
    def plan_operations(path:str,operations:list[dict[str,Any]],offset:int=0,limit:int=128)->dict[str,Any]:
        """Dry-run a JSON array of Safetensors operations; never writes data."""
        return workspace.plan(path,operations,offset,limit)
    @server.tool(annotations=ro)
    def compare_models(a:str,b:str,sample_limit:int=256,max_numeric:int=32,offset:int=0,limit:int=128)->dict[str,Any]:
        """Bounded sampled comparison and paginated structural difference lists."""
        return workspace.compare(a,b,sample_limit,max_numeric,offset,limit)
    if workspace.allow_write:
        @server.tool(annotations=ToolAnnotations(readOnlyHint=False,destructiveHint=False,idempotentHint=False,openWorldHint=False))
        def apply_operations(path:str,operations:list[dict[str,Any]],output:str,offset:int=0,limit:int=128)->dict[str,Any]:
            """Write a new immutable-source Safetensors derivative and manifest, never overwrite. Plan first."""
            return workspace.apply(path,operations,output,offset,limit)
    return server


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace',required=True,type=Path,help='Existing local directory, explicit scope')
    parser.add_argument('--allow-write',action='store_true',help='Opt into new derivative writes; default read-only')
    args=parser.parse_args(argv)
    server=build_server(Workspace(args.workspace,args.allow_write));server.run(transport='stdio')

if __name__=='__main__':main()
