import pytest,torch
from torch.utils.data import DataLoader,Dataset
from src.models.residual_cnn import ResidualCNN
from src.training.losses import build_multilabel_loss
from src.training.trainer import Trainer
class D(Dataset):
    def __len__(self): return 4
    def __getitem__(self,i):
        g=torch.Generator().manual_seed(i); x=torch.randn(12,5000,generator=g); valid=2500 if i==0 else 5000
        tm=torch.arange(5000)<valid; x[:,~tm]=0
        return {"waveform":x,"labels":torch.tensor([1.,0.,0.,1.]),"time_mask":tm,"label_mask":torch.ones(4),
                "record_key":f"Georgia/E{i:05d}","metadata":{"record_id":f"E{i:05d}","dataset_id":"Georgia"}}
@pytest.mark.parametrize("strategy",["standard","structured_lead_dropout"])
def test_rescnn_through_shared_trainer(strategy):
    m=ResidualCNN(4); opt=torch.optim.Adam(m.parameters(),lr=1e-4)
    t=Trainer(model=m,optimizer=opt,criterion=build_multilabel_loss(),device="cpu",training_strategy=strategy,lead_sampling_seed=42)
    loader=DataLoader(D(),batch_size=2,shuffle=False)
    assert t.train_epoch(loader)["loss"]>0
    p=t.predict(loader,lead_count=3)
    assert p["y_prob"].shape==(4,4) and p["record_key"][0]=="Georgia/E00000"
