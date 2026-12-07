"""CPU toy framework control, never actual SparseCoop qualification.

Compare eight persistent logical models with four executors carrying two state
banks; retain trainable BN, dropout, Python/NumPy/Torch RNG, temporal metadata,
SGD momentum, clipping and activation-checkpoint recomputation. No real inputs.
"""
import copy
import json
import platform
from pathlib import Path
import random
import sys
import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from logical_state_bank import LogicalStateBank

TOL = 1e-12  # Synthetic FP64 control only; not a new SparseCoop threshold.


def need(ok, message):
    if not ok:
        raise ValueError(message)


def equal(a, b, name):
    if isinstance(a, torch.Tensor):
        need(isinstance(b, torch.Tensor) and a.shape == b.shape and a.dtype == b.dtype, name+' tensor identity')
        if a.dtype.is_floating_point:
            need(torch.allclose(a,b,atol=TOL,rtol=TOL), name+' tensor values')
        else:
            need(torch.equal(a,b), name+' integer state')
    elif isinstance(a, np.ndarray):
        need(isinstance(b,np.ndarray) and np.array_equal(a,b), name+' numpy state')
    elif isinstance(a, dict):
        need(set(a)==set(b), name+' keys')
        for key in a:equal(a[key],b[key],name+'.'+str(key))
    elif isinstance(a, (tuple,list)):
        need(type(a) is type(b) and len(a)==len(b), name+' layout')
        for i,(x,y) in enumerate(zip(a,b)):equal(x,y,name+'.'+str(i))
    else:
        need(a==b,name+' scalar')


def rng():
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state())


def restore_rng(state):
    random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch'])


class Toy(nn.Module):
    def __init__(self, use_checkpoint):
        super().__init__()
        self.weight=nn.Parameter(torch.tensor([0.75,-0.25],dtype=torch.float64))
        self.bn=nn.BatchNorm1d(2,momentum=0.1,affine=True).double()
        self.dropout=nn.Dropout(0.25)
        self.temporal=torch.zeros(2,dtype=torch.float64)
        self.frame_count=0
        self.identity_map={}
        self.use_checkpoint=use_checkpoint
    def block(self,x):
        return self.bn(self.dropout(x))
    def forward(self,x):
        y=checkpoint(self.block,x) if self.use_checkpoint else self.block(x)
        bias=random.random()*0.001+float(np.random.rand())*0.001
        y=(y+self.temporal*0.01+bias)*self.weight
        self.temporal=y.detach().mean(0).clone()
        self.frame_count+=1
        self.identity_map[self.frame_count]=self.temporal.clone()
        return y


def state(model):
    return dict(buffers={name:value.detach().clone() for name,value in model.named_buffers()},
                temporal=model.temporal.clone(),frame_count=model.frame_count,
                identity_map=copy.deepcopy(model.identity_map))


def restore(model,snapshot):
    current=dict(model.named_buffers())
    need(set(current)==set(snapshot['buffers']),'all toy buffers')
    with torch.no_grad():
        for name,value in current.items():value.copy_(snapshot['buffers'][name])
    model.temporal=snapshot['temporal'].clone()
    model.frame_count=snapshot['frame_count']
    model.identity_map=copy.deepcopy(snapshot['identity_map'])


def batch(step,rank):
    x=torch.arange(12,dtype=torch.float64).reshape(6,2)/7+rank/10+step/100
    return x.requires_grad_(True),torch.full((6,2),0.2+rank/100,dtype=torch.float64)


def run_case(use_checkpoint):
    ref=[Toy(use_checkpoint) for _ in range(8)]
    physical=[Toy(use_checkpoint) for _ in range(4)]
    ref_optim=[torch.optim.SGD(m.parameters(),lr=0.01,momentum=0.9) for m in ref]
    phys_optim=[torch.optim.SGD(m.parameters(),lr=0.01,momentum=0.9) for m in physical]
    initial={}
    for rank in range(8):
        random.seed(1337+rank);np.random.seed(1337+rank);torch.manual_seed(1337+rank)
        initial[rank]=rng()
    ref_rng=copy.deepcopy(initial)
    banks=[]
    for p,model in enumerate(physical):
        banks.append(LogicalStateBank(p,lambda model=model:state(model),
            lambda s,model=model:restore(model,s),rng,restore_rng,
            {rank:initial[rank] for rank in (p,p+4)}))
    for step in range(3):
        outputs={};snapshots={};rng_snapshots={}
        for rank,model in enumerate(ref):
            model.zero_grad();restore_rng(ref_rng[rank]);x,target=batch(step,rank)
            y=model(x);((y-target)**2).mean().backward()
            outputs[rank]=y.detach().clone();snapshots[rank]=state(model)
            ref_rng[rank]=rng();rng_snapshots[rank]=copy.deepcopy(ref_rng[rank])
        reference_grads=[torch.stack([list(m.parameters())[i].grad.detach() for m in ref]).mean(0) for i in range(3)]
        for optimizer,model in zip(ref_optim,ref):
            for param,grad in zip(model.parameters(),reference_grads):param.grad=grad.clone()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.5);optimizer.step()
        for model in physical:model.zero_grad()
        for rank in range(8):
            p=rank%4;model=physical[p];bank=banks[p]
            bank.begin(step,rank);x,target=batch(step,rank);y=model(x)
            equal(y.detach(),outputs[rank],'forward')
            (((y-target)**2).mean()/2).backward();bank.finish(backward_complete=True)
            observed_state,observed_rng=bank.inspect(rank)
            equal(observed_state,snapshots[rank],'logical model state')
            equal(observed_rng,rng_snapshots[rank],'logical RNG state')
            need(observed_state['frame_count']==step+1,'stream temporal continuity')
            expected_batches=(step+1)*(2 if use_checkpoint else 1)
            need(int(observed_state['buffers']['bn.num_batches_tracked'])==expected_batches,'BN checkpoint clock')
        physical_grads=[torch.stack([list(m.parameters())[i].grad.detach() for m in physical]).mean(0) for i in range(3)]
        for a,b in zip(reference_grads,physical_grads):equal(a,b,'full logical batch gradient')
        for p,(optimizer,model) in enumerate(zip(phys_optim,physical)):
            for param,grad in zip(model.parameters(),physical_grads):param.grad=grad.clone()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.5);optimizer.step();banks[p].optimizer_updated(step)
            for candidate,original in zip(model.parameters(),ref[0].parameters()):
                equal(candidate.detach(),original.detach(),'updated shared weights')
                equal(optimizer.state[candidate],ref_optim[0].state[original],'momentum state')
    return dict(activation_checkpointing=use_checkpoint,optimizer_steps=3,logical_streams=8,
                physical_executors=4,logical_forwards_per_side=24,
                state_RNG_forward_gradient_optimizer_checks_passed=True)


def main():
    need(platform.system()=='Linux','Linux only; no Mac testing')
    path=Path(sys.argv[1]);need(not path.exists(),'retain earlier control results')
    torch_version=str(torch.__version__)
    cases=[run_case(False),run_case(True)]
    # Protocol rejects must not be mistaken for real experiment retries.
    rejects=[]
    def reject(label,fn):
        try:fn()
        except ValueError:rejects.append(label)
        else:raise ValueError('accepted bad stream protocol: '+label)
    current={'n':0}
    bank=LogicalStateBank(0,lambda:copy.deepcopy(current),lambda x:current.update(x),lambda:0,lambda x:None,{0:0,4:0})
    reject('wrong first logical stream',lambda:bank.begin(0,4))
    bank.begin(0,0)
    reject('switch before backward',lambda:bank.begin(0,4))
    reject('finish before backward',lambda:bank.finish(False))
    bank.finish(True)
    reject('early optimizer update',lambda:bank.optimizer_updated(0))
    bank.begin(0,4);bank.finish(True);bank.optimizer_updated(0)
    reject('duplicate optimizer update',lambda:bank.optimizer_updated(0))
    reject('skipped optimizer step',lambda:bank.begin(2,0))
    report=dict(torch_version=torch_version,numpy_version=str(np.__version__),dtype='float64',synthetic_ATOL_RTOL=[TOL,TOL],cases=cases,protocol_rejections=rejects,all_software_controls_passed=True,
        actual_SparseCoop_or_dataset_or_weights_executed=False,
        original_Py38_Torch113_runtime_qualified=False,real_four_GPU_execution_qualified=False,
        full_SparseCoop_four_card_qualified=False,CUDA_globally_disabled=False)
    with path.open('x') as stream:json.dump(report,stream,indent=2);stream.write('\n')
    print(json.dumps(dict(torch=torch_version,controls_passed=True,cases=len(cases),full_SparseCoop_four_card_qualified=False)))


if __name__=='__main__':main()
