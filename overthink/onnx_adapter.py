"""Read-only ONNX protobuf inspection; never loads external data or executes graphs."""
from __future__ import annotations
import io
import os
from pathlib import Path
import numpy as np

MAX_ONNX_BYTES = 128 * 1024**2  # protobuf parser materializes model in memory
MAX_GRAPH_ITEMS = 50_000
MAX_GRAPH_EDGES = 200_000
DTYPES = {1:('F32',4), 2:('U8',1), 3:('I8',1), 4:('U16',2), 5:('I16',2),
          6:('I32',4), 7:('I64',8), 9:('BOOL',1), 10:('F16',2), 11:('F64',8),
          12:('U32',4), 13:('U64',8), 14:('C64',8), 15:('C128',16), 16:('BF16',2),
          17:('F8_E4M3FN',1), 18:('F8_E4M3FNUZ',1),19:('F8_E5M2',1),20:('F8_E5M2FNUZ',1)}
PACKED = {21:'UINT4',22:'INT4',23:'FLOAT4E2M1',25:'UINT2',26:'INT2'}
TYPED = {'F32': 'float_data', 'F64': 'double_data', 'I64': 'int64_data',
         'U64':'uint64_data','U32':'uint64_data','I32':'int32_data','I8':'int32_data',
         'U8':'int32_data','U16':'int32_data','I16':'int32_data','BOOL':'int32_data',
         'F16':'int32_data','BF16':'int32_data'}


def _load(path: Path):
    from .modelio import ModelFormatError
    try:
        import onnx
    except ImportError as exc:
        raise ModelFormatError('ONNX inspection requires optional dependency: pip install .[onnx]') from exc
    try:
        with path.open('rb') as fp:
            if os.fstat(fp.fileno()).st_size > MAX_ONNX_BYTES:
                raise ModelFormatError('ONNX protobuf exceeds 128 MiB inspection cap; external weights are never loaded')
            payload = fp.read(MAX_ONNX_BYTES + 1)
        if len(payload)>MAX_ONNX_BYTES:
            raise ModelFormatError('ONNX protobuf exceeds inspection cap')
        # Parsing bytes ensures the parser cannot infer a filesystem location.
        model = onnx.load_model(io.BytesIO(payload), load_external_data=False)
    except ModelFormatError:
        raise
    except Exception as exc:
        raise ModelFormatError('Malformed ONNX protobuf') from exc
    if not model.HasField('graph') or model.ir_version < 1:
        raise ModelFormatError('ONNX model graph or IR version missing')
    return model


def _external(t):
    # Even a malformed inline tensor with external_data must never read a path.
    return bool(t.external_data) or t.data_location == 1


def _describe(t, path: Path):
    from .modelio import _shape, _record, ModelFormatError
    shape, params = _shape(list(t.dims))
    if not t.name or len(t.name) > 4096:
        raise ModelFormatError('Invalid ONNX initializer name')
    external = _external(t)
    dtype,size = DTYPES.get(t.data_type,(f'ONNX_{t.data_type}',0))
    if t.data_type in PACKED:
        dtype = PACKED[t.data_type]
        nbytes = (params * (2 if t.data_type in (25,26) else 4)+7)//8
    else:
        nbytes = params*size
    # nbytes = logical fixed-width payload (not protobuf size), external size unverified.
    readable = not external and dtype in TYPED and not t.HasField('segment')
    if readable:
        if t.raw_data:
            if len(t.raw_data) != nbytes:
                raise ModelFormatError(f'Invalid ONNX raw initializer length: {t.name}')
        elif len(getattr(t,TYPED[dtype])) != params:
            raise ModelFormatError(f'Invalid ONNX typed initializer length: {t.name}')
    return _record(t.name,dtype,shape,params,nbytes,path,None,readable=readable,
                   exact_bytes=bool(size and not external),quantized=t.data_type in PACKED or t.data_type in (17,18,19,20),
                   external=external,byte_semantics='logical fixed-width bytes; excludes protobuf overhead',
                   storage='external_unread' if external else 'inline')


def inspect(path: Path):
    from .modelio import ModelFormatError
    model = _load(path)
    graph = model.graph
    if sum(map(len,(graph.initializer,graph.node,graph.input,graph.output,graph.sparse_initializer))) > MAX_GRAPH_ITEMS:
        raise ModelFormatError('ONNX graph exceeds inspection item cap')
    records = [_describe(t,path) for t in graph.initializer]
    names = {t['name'] for t in records}
    if len(names) != len(records):
        raise ModelFormatError('Duplicate ONNX initializer names')
    nodes=[]; edges=[]; producers={}
    def register(value, node):
        if not value: return
        if len(producers)>=MAX_GRAPH_EDGES:
            raise ModelFormatError("ONNX graph exceeds value cap")
        if len(value)>4096 or value in producers:
            raise ModelFormatError('ONNX graph contains invalid or multiply-produced value')
        producers[value]=node
    def add_node(id,label,typ,**kwargs):
        nodes.append({'id':id,'label':label[:4096],'type':typ,'tensor_count':0,'parameters':0,'layer_index':None}|kwargs)
    for i,t in enumerate(records):
        id=f'initializer:{i}'; register(t['name'],id)
        add_node(id,t['name'],'initializer',tensor_count=1,parameters=t['params'])
    for i,t in enumerate(graph.sparse_initializer):
        id=f'sparse:{i}'; register(t.values.name,id)
        add_node(id,t.values.name,'sparse_initializer_uninspected')
    for i,t in enumerate(graph.input):
        if t.name in producers: continue  # legacy initializer also listed as input
        id=f'input:{i}'; register(t.name,id); add_node(id,t.name,'graph_input')
    nested=0
    for i,node in enumerate(graph.node):
        id=f'node:{i}'; add_node(id,node.name or node.op_type,node.op_type,domain=node.domain[:4096],op_type=node.op_type[:4096])
        for value in node.output: register(value,id)
        nested += sum(int(a.HasField('g'))+len(a.graphs) for a in node.attribute)
    def edge(value,target,index):
        if not value: return  # optional absent operand
        if value not in producers:
            raise ModelFormatError('ONNX graph references an unresolved top-level value')
        if len(edges)>=MAX_GRAPH_EDGES:
            raise ModelFormatError('ONNX graph exceeds edge cap')
        edges.append({'source':producers[value],'target':target,'kind':'serialized_value_flow','value':value,'input_index':index})
    for i,node in enumerate(graph.node):
        for j,value in enumerate(node.input): edge(value,f'node:{i}',j)
    for i,t in enumerate(graph.output):
        id=f'output:{i}'; add_node(id,t.name,'graph_output'); edge(t.name,id,0)
    groups=[{'id':'initializers','label':'ONNX initializers','layer_index':None,'tensor_count':len(records),
             'parameters':sum(t['params'] for t in records),'bytes':sum(t['nbytes'] for t in records),'tensors':sorted(names)}]
    architecture={'source':'onnx_serialized_graph','family':'onnx','verified_runtime_graph':False,
          'serialized_graph':True,'hidden_size':None,'layer_count':None,'inferred_layer_count':None,
          'nodes':nodes,'edges':edges,'groups':groups,'operator_count':len(graph.node),
          'nested_graph_count':nested,'sparse_initializer_count':len(graph.sparse_initializer),
          'note':'Actual serialized top-level value flow, not runtime verified. Nested subgraphs, sparse initializers, local function internals, attributes and shape inference are not inspected.'}
    return records, {'ir_version':model.ir_version,'producer_name':model.producer_name[:4096],
                     'opsets':[{'domain':x.domain[:4096],'version':x.version} for x in model.opset_import[:1024]],
                     'external_initializer_count':sum(t['external'] for t in records)},architecture


def sample(path: Path,name:str,offset:int,count:int):
    from .modelio import ModelFormatError, _decode, NP_DTYPES
    model=_load(path)
    found=[t for t in model.graph.initializer if t.name==name]
    if len(found)!=1: raise ModelFormatError('ONNX initializer missing or duplicated')
    t=found[0]; info=_describe(t,path); dtype=info['dtype']
    if count>1_000_000:
        raise ModelFormatError("ONNX numerical access limited to one million values per call; use a sample")
    if not info['readable'] or offset<0 or count<0 or offset+count>info['params']:
        raise ModelFormatError('ONNX initializer sample unavailable or outside bounds')
    if t.raw_data:
        size=DTYPES[t.data_type][1]; return _decode(t.raw_data[offset*size:(offset+count)*size],dtype)
    data=getattr(t,TYPED[dtype]); values=data[offset:offset+count]
    if dtype in ('F16','BF16'):
        if any(not 0<=v<=65535 for v in values): raise ModelFormatError('Invalid ONNX 16-bit bit pattern')
        return _decode(np.asarray(values,dtype='<u2').tobytes(),dtype)
    typ=np.dtype(NP_DTYPES[dtype])
    if typ.kind in 'iu':
        limits=np.iinfo(typ)
        if any(v<limits.min or v>limits.max for v in values): raise ModelFormatError('ONNX integer initializer out of range')
    if dtype=='BOOL' and any(v not in (0,1) for v in values): raise ModelFormatError('Invalid ONNX BOOL initializer')
    return np.asarray(values,dtype=typ)
