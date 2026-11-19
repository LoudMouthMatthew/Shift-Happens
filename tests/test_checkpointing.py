import torch
from torch import nn
from src.training.checkpointing import save_checkpoint,load_checkpoint
def test_checkpoint_roundtrip(tmp_path):
    m=nn.Linear(3,2); opt=torch.optim.Adam(m.parameters()); x=torch.randn(4,3); before=m(x).detach()
    p=tmp_path/"x.pt"; save_checkpoint(p,model=m,optimizer=opt,epoch=2,best_metric=.5,metadata={"holdout":"Ningbo"})
    r=nn.Linear(3,2); ro=torch.optim.Adam(r.parameters()); payload=load_checkpoint(p,model=r,optimizer=ro)
    torch.testing.assert_close(before,r(x)); assert payload["metadata"]["holdout"]=="Ningbo"
