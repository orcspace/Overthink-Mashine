"""Controlled synthetic graph-composition adapter study (no pretrained model).

Each example has a randomly generated directed permutation graph, an anchor,
and answer after one/two/three transitions. The graph is shuffled as edge pairs.
A shared residual attention cell is compared with an untied three-cell control
(equal per-step width/compute), and parameter-matched one-shot MLP control.
"""
from __future__ import annotations
import argparse
import json
import math
import time
from pathlib import Path
import numpy as np


def make_splits(nodes=12,counts=(6000,800,1200),seed=42):
    if nodes<5 or sum(counts)>math.factorial(nodes): raise ValueError('Cannot generate requested unique graphs')
    rng=np.random.default_rng(seed); unique=set(); splits=[]
    for count in counts:
        graphs=[]
        while len(graphs)<count:
            p=tuple(map(int,rng.permutation(nodes)))
            if p in unique: continue
            unique.add(p); graphs.append(p)
        mapping=np.array(graphs,dtype=np.int64)
        anchor=rng.integers(nodes,size=count,dtype=np.int64)
        src=np.array([rng.permutation(nodes) for _ in graphs],dtype=np.int64)
        dst=np.take_along_axis(mapping,src,axis=1)
        targets=[]; current=anchor
        for _ in range(3):
            current=mapping[np.arange(count),current]; targets.append(current.copy())
        splits.append({'mapping':mapping,'src':src,'dst':dst,'anchor':anchor,'targets':np.stack(targets,axis=1)})
    return splits


def model_classes():
    import torch
    from torch import nn
    import torch.nn.functional as F
    class ResidualCell(nn.Module):
        def __init__(self,width):
            super().__init__(); self.q=nn.Linear(width,width,bias=False);self.k=nn.Linear(width,width,bias=False)
            self.v=nn.Linear(width,width,bias=False);self.o=nn.Linear(width,width,bias=False)
            self.gate=nn.Parameter(torch.tensor(0.0)); self.norm=nn.LayerNorm(width)
        def forward(self,h,src,dst):
            score=torch.einsum('bd,bnd->bn',self.q(self.norm(h)),self.k(src))/math.sqrt(h.shape[-1])
            value=torch.einsum('bn,bnd->bd',score.softmax(-1),self.v(dst))
            return h+self.gate*self.o(value)
    class Iterative(nn.Module):
        def __init__(self,n,width,shared=True):
            super().__init__(); self.embed=nn.Embedding(n,width);self.decoder=nn.Linear(width,n);self.shared=shared
            self.cells=nn.ModuleList([ResidualCell(width) for _ in range(1 if shared else 3)])
        def logits(self,src,dst,anchor,steps=3):
            h=self.embed(anchor); initial=self.decoder(h); results=[initial]
            if steps==0:return torch.stack(results,dim=1)
            s,d=self.embed(src),self.embed(dst)
            for i in range(steps):
                h=self.cells[0 if self.shared else i](h,s,d);results.append(self.decoder(h))
            return torch.stack(results,dim=1)
    class Direct(nn.Module):
        def __init__(self,n,width,hidden):
            super().__init__();self.n=n; self.embed=nn.Embedding(n,width);self.decoder=nn.Linear(width,n)
            self.net=nn.Sequential(nn.Linear(n*n+n+3,hidden),nn.GELU(),nn.Linear(hidden,width))
            self.gate=nn.Parameter(torch.tensor(0.0))
        def logits(self,src,dst,anchor,steps=3):
            h=self.embed(anchor); results=[self.decoder(h)]
            if steps==0:return torch.stack(results,dim=1)
            # One-shot unrestricted MLP observes graph adjacency, anchor, and requested depth.
            # No explicit composition operator; graph is materialized from shuffled pairs.
            adjacency=F.one_hot(src,self.n).transpose(1,2).float()@F.one_hot(dst,self.n).float()
            a=F.one_hot(anchor,self.n).float();x=torch.cat([adjacency.flatten(1),a],dim=1)
            for i in range(steps):
                depth=F.one_hot(torch.full_like(anchor,i),3).float()
                results.append(self.decoder(h+self.gate*self.net(torch.cat([x,depth],dim=-1))))
            return torch.stack(results,dim=1)
    return ResidualCell,Iterative,Direct


def experiment(nodes=12,width=32,counts=(6000,800,1200),epochs=50,seed=42,train_seed=11,controls=None):
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(2); torch.manual_seed(train_seed)
    _,Iterative,Direct=model_classes(); split=make_splits(nodes,counts,seed)
    data=[{k:torch.tensor(v) for k,v in d.items() if k!='mapping'} for d in split]
    def params(m):return sum(p.numel() for p in m.parameters())
    torch.manual_seed(train_seed); shared=Iterative(nodes,width,True)
    torch.manual_seed(train_seed); untied=Iterative(nodes,width,False)
    # All cells begin at zero residual gate; match direct params to recurrent within a few percent.
    target=params(shared); fixed=nodes*width+width*nodes+nodes+width+1
    hidden=max(1,round((target-fixed)/(nodes*nodes+nodes+3+1+width)))
    torch.manual_seed(train_seed); direct=Direct(nodes,width,hidden)
    narrow_width=min(range(1,width+1),key=lambda w:abs(3*(4*w*w+2*w+1)+2*nodes*w+nodes-target))
    torch.manual_seed(train_seed); narrow=Iterative(nodes,narrow_width,False)
    def batch(d,indices):return d['src'][indices],d['dst'][indices],d['anchor'][indices],d['targets'][indices]
    def metric(m,d,steps=3):
        m.eval()
        with torch.inference_mode():
            a,b,c,y=batch(d,slice(None)); pred=m.logits(a,b,c,steps).argmax(-1)
            accuracies=(pred[:,:,None]==y[:,None,:]).float().mean(0).numpy().tolist()
            return {'step_vs_target_horizon_accuracy':accuracies,'matched_horizons':[accuracies[i][i-1] for i in range(1,steps+1)]}
    results=[]
    candidates=[('shared_recurrent',shared),('untied_feedforward_cells',untied),('parameter_matched_direct_mlp',direct),('parameter_matched_narrow_untied',narrow)]
    if controls is None: controls=[name for name,_ in candidates]
    for name,m in candidates:
        if name not in controls: continue
        optimizer=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=1e-4)
        generator=torch.Generator().manual_seed(train_seed+100)
        best=None; best_dev=-1.; best_epoch=0; updates=0
        start=time.perf_counter()
        for epoch in range(epochs):
            m.train()
            for ids in torch.randperm(counts[0],generator=generator).split(128):
                a,b,c,y=batch(data[0],ids); logits=m.logits(a,b,c,3)
                # Exact same matched horizon deep supervision and zero-step anchor loss.
                targets=torch.cat([c[:,None],y],1)
                loss=F.cross_entropy(logits.flatten(0,1),targets.flatten())
                optimizer.zero_grad(); loss.backward();optimizer.step();updates+=1
            dev=metric(m,data[1]);score=float(np.mean(dev['matched_horizons']))
            if score>best_dev:
                best_dev=score;best_epoch=epoch+1;best={k:v.detach().clone() for k,v in m.state_dict().items()}
        elapsed=time.perf_counter()-start
        m.load_state_dict(best);m.eval()
        results.append({'name':name,'trainable_parameters':params(m),'best_dev_epoch':best_epoch,'optimizer_updates':updates,
                        'train_seconds':elapsed,'dev':metric(m,data[1]),'test':metric(m,data[2]),
                        'gates':[float(p.detach()) for n,p in m.named_parameters() if n.endswith('gate')],
                        'compute_note':'3 equal-width attention cell evaluations; shared weights' if name=='shared_recurrent' else ('3 equal-width attention cell evaluations; separate weights' if name=='untied_feedforward_cells' else ('3 narrower attention cell evaluations; separate weights, approximate shared parameter count' if name=='parameter_matched_narrow_untied' else '3 independent depth-conditioned one-shot MLP evaluations; one per requested horizon, graph adjacency construction included'))})
    return {'architecture':'Learned attention residual cell over explicit edge memory; synthetic directed permutation graphs',
            'nodes':nodes,'width':width,'epochs':epochs,'seed':seed,'train_seed':train_seed,'split_graph_counts':dict(zip(['train','dev','test'],counts)),
            'disjointness':'Entire directed graph permutations are unique globally; split by graph, not question.',
            'metric':'Rows = compute steps 0/1/2/3; columns = target transition depths 1/2/3; matched_horizons is diagonal excluding row 0.',
            'chance_accuracy':1/nodes,'controls':results,'parameter_matched_direct_hidden':hidden,'parameter_matched_narrow_untied_width':narrow_width,
            'limits':['Graph composition explicitly exposes edges and node identities; learned recurrent attention has a task-aligned inductive bias.',
                      'Training randomly initialized tiny adapters, not a pretrained Qwen model or natural-language reasoning test.',
                      'Three horizons supervised during training; no evidence about longer unseen composition.',
                      'Untied uses equal per-step operations and larger parameter budget; direct control approximately matches parameter count but not compute.',
                      'Narrower untied control approximately matches parameters but uses fewer per-step activation channels and compute.',
                      'CPU elapsed training times contextual only, not model inference latency.']}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--epochs',type=int,default=50);p.add_argument('--train-seed',type=int,default=11);p.add_argument('--control',action='append',choices=['shared_recurrent','untied_feedforward_cells','parameter_matched_direct_mlp','parameter_matched_narrow_untied']); a=p.parse_args()
    r=experiment(epochs=a.epochs,train_seed=a.train_seed,controls=a.control);a.output.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n');print(json.dumps(r,indent=2))
