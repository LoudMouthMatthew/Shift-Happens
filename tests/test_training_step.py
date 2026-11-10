import pytest,torch
from torch import nn
from torch.utils.data import DataLoader,Dataset
from src.training.losses import build_multilabel_loss
from src.training.trainer import Trainer

class D(Dataset):
    def __init__(self):
        g=torch.Generator().manual_seed(1); self.x=torch.randn(12,12,64,generator=g); self.y=torch.randint(0,2,(12,3),generator=g).float()
    def __len__(self): return len(self.x)
    def __getitem__(self,i):
        valid=40+i%20; tm=torch.arange(64)<valid; x=self.x[i].clone(); x[:,~tm]=0
        return {"waveform":x,"labels":self.y[i],"time_mask":tm,"label_mask":torch.ones(3),
                "record_key":f"PTB-XL/r{i}","metadata":{"record_id":f"r{i}","dataset_id":"PTB-XL"}}
class M(nn.Module):
    def __init__(self): super().__init__(); self.pool=nn.AdaptiveAvgPool1d(1); self.fc=nn.Linear(12,3)
    def forward(self,x,time_mask=None):
        if time_mask is not None: x=x.masked_fill(~time_mask[:,None,:],0)
        return self.fc(self.pool(x).squeeze(-1))
def make(strategy="standard"):
    m=M(); opt=torch.optim.SGD(m.parameters(),lr=.1)
    return Trainer(model=m,optimizer=opt,criterion=build_multilabel_loss(),device="cpu",training_strategy=strategy,lead_sampling_seed=7)
@pytest.mark.parametrize("strategy",["standard","structured_lead_dropout"])
def test_train_validate_predict(strategy):
    loader=DataLoader(D(),batch_size=4,shuffle=False); t=make(strategy)
    assert t.train_epoch(loader)["loss"]>0
    pred=t.predict(loader,lead_count=2)
    assert pred["y_prob"].shape==(12,3) and pred["record_key"]==[f"PTB-XL/r{i}" for i in range(12)]
def test_stale_optimizer_rejected():
    m,other=M(),M()
    with pytest.raises(ValueError,match="Optimizer parameters do not match"):
        Trainer(model=m,optimizer=torch.optim.SGD(other.parameters(),lr=.1),criterion=build_multilabel_loss(),device="cpu")
def test_model_without_time_mask_rejects_padded():
    class N(nn.Module):
        def __init__(self): super().__init__(); self.p=nn.Parameter(torch.zeros(1))
        def forward(self,x): return torch.zeros(x.shape[0],3)+self.p
    m=N(); t=Trainer(model=m,optimizer=torch.optim.SGD(m.parameters(),lr=.1),criterion=build_multilabel_loss(),device="cpu")
    with pytest.raises(TypeError,match="Padded batch"):
        t.train_epoch(DataLoader(D(),batch_size=4))
