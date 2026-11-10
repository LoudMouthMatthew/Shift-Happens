#!/usr/bin/env python3
"""Synthetic end-to-end smoke test for the shared trainer."""
import argparse, tempfile
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader,Dataset
from src.training.checkpointing import load_checkpoint
from src.training.losses import build_multilabel_loss
from src.training.seed import seed_everything
from src.training.trainer import Trainer,resolve_device

class D(Dataset):
    def __init__(self,n=32,t=128,k=4):
        g=torch.Generator().manual_seed(123); self.x=torch.randn(n,12,t,generator=g)
        self.y=(self.x[:,:k].mean(-1)>0).float()
    def __len__(self): return len(self.x)
    def __getitem__(self,i):
        valid=80+(i%48); mask=torch.arange(self.x.shape[-1])<valid
        x=self.x[i].clone(); x[:,~mask]=0
        return {"waveform":x,"labels":self.y[i],"time_mask":mask,"label_mask":torch.ones(4),
                "record_key":f"synthetic/r{i}","metadata":{"record_id":f"r{i}","dataset_id":"synthetic"}}

class M(nn.Module):
    def __init__(self): super().__init__(); self.conv=nn.Conv1d(12,8,3,padding=1); self.fc=nn.Linear(8,4)
    def forward(self,x,time_mask=None):
        if time_mask is not None: x=x.masked_fill(~time_mask[:,None,:],0)
        return self.fc(torch.relu(self.conv(x)).mean(-1))

def run(strategy,device):
    seed_everything(42,deterministic=True); dev=resolve_device(device); model=M().to(dev)
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-2)
    trainer=Trainer(model=model,optimizer=optimizer,criterion=build_multilabel_loss(),device=dev,
                    training_strategy=strategy,lead_sampling_seed=42)
    loader=DataLoader(D(),batch_size=8,shuffle=False)
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/"best.pt"
        trainer.fit(loader,loader,epochs=2,checkpoint_path=path)
        assert path.exists()
        clone=M(); load_checkpoint(path,model=clone)
        for lead in (12,6,4,3,2): assert trainer.predict(loader,lead_count=lead)["y_prob"].shape==(32,4)
    print(f"PASS: {strategy}")

def main():
    p=argparse.ArgumentParser(); p.add_argument("--device",default="cpu"); a=p.parse_args()
    run("standard",a.device); run("structured_lead_dropout",a.device); print("PASS: Person E smoke")
if __name__=="__main__": main()
