import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
from overthink import modelio
from overthink.mcp_server import Workspace

class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)/'workspace';self.root.mkdir()
        self.source=self.root/'model.safetensors';modelio.write_safetensors(self.source,[('x','F32',[3],np.array([1.,2.,3.],dtype='<f4').tobytes())]);self.original=self.source.read_bytes()
        self.ops=[{'op':'scale','tensor':'x','factor':2}]
    def test_scope_and_readonly(self):
        w=Workspace(self.root)
        self.assertEqual(w.inspect('model.safetensors',0,1)['tensors'][0]['source'],'model.safetensors')
        self.assertEqual(w.tensor('model.safetensors','x')['values'],[1.,2.,3.]);self.assertTrue(w.plan('model.safetensors',self.ops)['ok'])
        for path in ('../model.safetensors',str(self.source),'C:/tmp/model.safetensors','../workspace/model.safetensors'):
            with self.assertRaises(ValueError):w.locate(path)
        outside=Path(self.tmp.name)/'outside.safetensors';outside.write_bytes(self.original)
        (self.root/'escape.safetensors').symlink_to(outside)
        with self.assertRaises(ValueError):w.inspect('escape.safetensors')
        with self.assertRaises(ValueError):w.apply('model.safetensors',self.ops,'new.safetensors')
        self.assertEqual(self.source.read_bytes(),self.original)
    def test_windows_path_aliases_rejected_on_all_platforms(self):
        w=Workspace(self.root,True)
        bad=['model.safetensors:stream','folder:stream/model.safetensors','CON.safetensors','prn.txt',
             'AUX','NUL.safetensors','com1.safetensors','LPT9.txt','COM¹.txt','LPT².txt','CONIN$.safetensors',
             'NUL .txt','folder./model.safetensors','folder /model.safetensors','model.safetensors.',
             'model.safetensors ','folder/./model.safetensors','folder//model.safetensors','bad?.safetensors','bad|.safetensors']
        for path in bad:
            with self.subTest(path=path):
                with self.assertRaises(ValueError):w.locate(path)
                with self.assertRaises(ValueError):w.locate(path,output=True)
        self.assertEqual(w.locate('.'),self.root.resolve())
    def test_workspace_identity_change(self):
        w=Workspace(self.root)
        old=self.root.with_name('old-workspace');self.root.rename(old);self.root.mkdir()
        modelio.write_safetensors(self.root/'model.safetensors',[('x','F32',[1],np.array([9.],dtype='<f4').tobytes())])
        with self.assertRaisesRegex(ValueError,'Workspace root changed'):w.inspect('model.safetensors')
    def test_shard_index_aliases_rejected(self):
        folder=self.root/'shards';folder.mkdir();idx=folder/'model.safetensors.index.json'
        for name in ('base:stream.safetensors','NUL.safetensors','x.safetensors '):
            idx.write_text(json.dumps({'weight_map':{'x':name}}))
            with self.assertRaisesRegex(ValueError,'Invalid checkpoint shard path'):Workspace(self.root).inspect('shards')
    def test_write_optin_new_path(self):
        w=Workspace(self.root,True);r=w.apply('model.safetensors',self.ops,'new.safetensors');self.assertEqual(r['output_path'],'new.safetensors')
        self.assertEqual(w.tensor('new.safetensors','x')['values'],[2.,4.,6.]);self.assertEqual(self.source.read_bytes(),self.original)
        self.assertTrue((self.root/'new.safetensors.manifest.json').is_file())
        with self.assertRaises(ValueError):w.apply('model.safetensors',self.ops,'new.safetensors')
        with self.assertRaises(ValueError):w.apply('model.safetensors',self.ops,'../outside.safetensors')
        self.assertEqual(w.compare('model.safetensors','new.safetensors')['changed'],['x'])

@unittest.skipUnless(importlib.util.find_spec('mcp') is not None,'Optional MCP SDK not installed')
class RealStdioMCPTests(unittest.IsolatedAsyncioTestCase):
    async def test_protocol_readonly_and_optin(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);path=root/'base.safetensors';modelio.write_safetensors(path,[('x','F32',[2],np.array([3.,4.],dtype='<f4').tobytes())]);original=path.read_bytes()
            for write in (False,True):
                params=StdioServerParameters(command=sys.executable,args=['-m','overthink.mcp_server','--workspace',d]+(['--allow-write'] if write else []),cwd=Path(__file__).resolve().parents[1])
                async with stdio_client(params) as (reader,writer):
                    async with ClientSession(reader,writer) as session:
                        await session.initialize();tools={t.name for t in (await session.list_tools()).tools}
                        self.assertIn('tensor_view',tools);self.assertEqual('apply_operations' in tools,write)
                        result=await session.call_tool('tensor_view',{'path':'base.safetensors','name':'x'})
                        self.assertFalse(result.isError,result)
                        self.assertEqual(result.structuredContent['values'],[3.,4.])
                        err=await session.call_tool('inspect_model',{'path':'../escape.safetensors'});self.assertTrue(err.isError)
                        for invalid in ('base.safetensors:stream','CON.safetensors','base.safetensors.'):
                            err=await session.call_tool('inspect_model',{'path':invalid});self.assertTrue(err.isError)
                        if write:
                            result=await session.call_tool('apply_operations',{'path':'base.safetensors','operations':[{'op':'zero','tensor':'x'}],'output':'new.safetensors'})
                            self.assertFalse(result.isError,result);self.assertEqual(result.structuredContent['output_path'],'new.safetensors')
                            self.assertEqual(modelio.tensor_view(root/'new.safetensors','x')['values'],[0.,0.])
            self.assertEqual(path.read_bytes(),original)
