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


def test_predict_preserves_label_mask_and_validate_requires_mask_aware_metric():
    batch={
        "waveform":torch.zeros(2,12,64),
        "labels":torch.tensor([[1.,float("nan"),0.],[0.,1.,1.]]),
        "time_mask":torch.ones(2,64,dtype=torch.bool),
        "label_mask":torch.tensor([[1.,0.,1.],[1.,1.,1.]]),
        "record_key":["PTB-XL/a","PTB-XL/b"],
        "metadata":[
            {"record_id":"a","dataset_id":"PTB-XL"},
            {"record_id":"b","dataset_id":"PTB-XL"},
        ],
    }
    m=M(); opt=torch.optim.SGD(m.parameters(),lr=.1)
    t=Trainer(model=m,optimizer=opt,criterion=build_multilabel_loss(),device="cpu")
    pred=t.predict([batch],lead_count=12)
    torch.testing.assert_close(pred["label_mask"],batch["label_mask"])

    t.metric_fn=lambda y_true,y_prob: {"dummy":0.0}
    with pytest.raises(TypeError,match="Nontrivial label_mask requires"):
        t.validate([batch],lead_count=12)

    seen={}
    def metric(y_true,y_prob,label_mask):
        seen["mask"]=label_mask.clone()
        return {"dummy":1.0}
    t.metric_fn=metric
    result=t.validate([batch],lead_count=12)
    torch.testing.assert_close(seen["mask"],batch["label_mask"])
    torch.testing.assert_close(result["label_mask"],batch["label_mask"])
    assert result["dummy"]==1.0


def test_mask_aware_metric_internal_typeerror_is_not_misclassified():
    batch={
        "waveform":torch.zeros(1,12,64),
        "labels":torch.tensor([[1.,0.,1.]]),
        "time_mask":torch.ones(1,64,dtype=torch.bool),
        "label_mask":torch.tensor([[1.,0.,1.]]),
    }
    m=M(); opt=torch.optim.SGD(m.parameters(),lr=.1)
    t=Trainer(model=m,optimizer=opt,criterion=build_multilabel_loss(),device="cpu")
    def broken_metric(y_true,y_prob,label_mask):
        raise TypeError("metric-internal")
    t.metric_fn=broken_metric
    with pytest.raises(TypeError,match="metric-internal"):
        t.validate([batch],lead_count=12)


def test_real_smoke_structured_gate_excludes_full_lead_configuration():
    from scripts.real_smoke import _smoke_lead_configurations
    assert _smoke_lead_configurations("standard") == (12,)
    structured = _smoke_lead_configurations("structured_lead_dropout")
    assert structured == (6, 4, 3, 2)
    assert 12 not in structured


def test_fit_early_stopping_restores_best_checkpoint(tmp_path):
    t=make("standard")
    values=iter([0.5,0.4,0.45,0.46])
    epoch={"n":0}

    def fake_train(_loader):
        epoch["n"]+=1
        with torch.no_grad():
            t.model.fc.weight.fill_(float(epoch["n"]))
            t.model.fc.bias.fill_(float(epoch["n"]))
        return {"loss":float(epoch["n"])}

    def fake_validate(_loader,*,lead_count=12):
        return {"loss":next(values)}

    t.train_epoch=fake_train
    t.validate=fake_validate
    checkpoint=tmp_path/"best.pt"
    history=t.fit([],[],epochs=10,validation_lead_count=6,monitor="loss",
                  monitor_mode="min",patience=1,checkpoint_path=checkpoint)

    assert [row["monitor_value"] for row in history]==[0.5,0.4,0.45,0.46]
    assert [row["improved"] for row in history]==[True,True,False,False]
    assert all(row["validation_lead_count"]==6 for row in history)
    assert checkpoint.is_file()
    torch.testing.assert_close(t.model.fc.weight,torch.full_like(t.model.fc.weight,2.0))
    torch.testing.assert_close(t.model.fc.bias,torch.full_like(t.model.fc.bias,2.0))


def test_fit_patience_zero_stops_on_first_non_improvement():
    t=make("standard")
    values=iter([0.4,0.5,0.3])
    t.train_epoch=lambda _loader: {"loss":1.0}
    t.validate=lambda _loader,lead_count=12: {"loss":next(values)}
    history=t.fit([],[],epochs=3,monitor="loss",monitor_mode="min",patience=0,
                  restore_best_at_end=False)
    assert len(history)==2
    assert [row["improved"] for row in history]==[True,False]


def test_fit_lead_conditions_aggregates_monitor_and_restores_best_checkpoint(tmp_path):
    t=make("standard")
    epoch={"n":0}
    per_epoch=[
        {12:0.60,6:0.50,4:0.40,3:0.30,2:0.20},
        {12:0.70,6:0.60,4:0.50,3:0.40,2:0.30},
        {12:0.65,6:0.55,4:0.45,3:0.35,2:0.25},
    ]

    def fake_train(_loader):
        epoch["n"]+=1
        with torch.no_grad():
            t.model.fc.weight.fill_(float(epoch["n"]))
            t.model.fc.bias.fill_(float(epoch["n"]))
        return {"loss":float(epoch["n"])}

    def fake_validate(_loader,*,lead_count=12):
        return {"loss":1.0, "macro_auroc":per_epoch[epoch["n"]-1][lead_count]}

    t.train_epoch=fake_train
    t.validate=fake_validate
    checkpoint=tmp_path/"best5.pt"

    history=t.fit_lead_conditions(
        [],[],epochs=3,validation_lead_counts=(12,6,4,3,2),
        monitor="macro_auroc",aggregate_monitor_name="mean_macro_auroc_5lead",
        monitor_mode="max",patience=None,
        checkpoint_path=checkpoint,
    )

    assert [round(row["monitor_value"],6) for row in history] == [0.4,0.5,0.45]
    assert [row["improved"] for row in history] == [True,True,False]
    assert all(row["monitor"] == "mean_macro_auroc_5lead" for row in history)
    assert all(row["validation_lead_counts"] == [12,6,4,3,2] for row in history)
    assert history[1]["validation"]["6"]["macro_auroc"] == 0.60
    torch.testing.assert_close(t.model.fc.weight,torch.full_like(t.model.fc.weight,2.0))
    torch.testing.assert_close(t.model.fc.bias,torch.full_like(t.model.fc.bias,2.0))

    payload=torch.load(checkpoint,map_location="cpu",weights_only=False)
    assert payload["best_metric"] == pytest.approx(0.5)
    assert payload["metadata"]["selection_monitor"] == "mean_macro_auroc_5lead"
    assert payload["metadata"]["selection_lead_counts"] == [12,6,4,3,2]


def test_fit_lead_conditions_rejects_nonfinite_or_duplicate_leads():
    t=make("standard")
    t.train_epoch=lambda _loader: {"loss":1.0}
    t.validate=lambda _loader,lead_count=12: {"loss":1.0,"macro_auroc":float("nan")}
    with pytest.raises(FloatingPointError,match="Non-finite monitored metric"):
        t.fit_lead_conditions([],[],epochs=1)
    with pytest.raises(ValueError,match="nonempty and unique"):
        t.fit_lead_conditions([],[],epochs=1,validation_lead_counts=(12,12))


def test_trainer_state_restore_normalizes_generator_state_to_cpu():
    t=make("structured_lead_dropout")
    state=t.state_dict()

    class CapturingGenerator:
        def __init__(self):
            self.state=None
        def set_state(self,value):
            self.state=value

    capture=CapturingGenerator()
    t._lead_generator=capture
    t.load_state_dict(state)

    assert capture.state.device.type=="cpu"
    assert capture.state.dtype==torch.uint8
    torch.testing.assert_close(capture.state,state["lead_generator_state"])


def test_trainer_state_restore_rejects_invalid_generator_state():
    t=make("structured_lead_dropout")
    with pytest.raises(TypeError,match="lead_generator_state"):
        t.load_state_dict({"format_version":1,"lead_generator_state":[1,2,3]})


def test_fit_lead_conditions_resumes_from_latest_checkpoint(tmp_path):
    leads=(12,6,4,3,2)
    config={"run":"resume-test"}
    metadata={"architecture":"test","training_strategy":"standard"}

    def attach_deterministic_epoch_behavior(trainer):
        with torch.no_grad():
            trainer.model.fc.weight.zero_()
            trainer.model.fc.bias.zero_()

        def fake_train(_loader):
            with torch.no_grad():
                trainer.model.fc.weight.add_(1.0)
                trainer.model.fc.bias.add_(1.0)
            return {"loss":float(trainer.model.fc.weight.mean())}

        def fake_validate(_loader,*,lead_count=12):
            value=float(trainer.model.fc.weight.mean())
            return {"loss":1.0,"macro_auroc":value}

        trainer.train_epoch=fake_train
        trainer.validate=fake_validate

    first=make("standard")
    attach_deterministic_epoch_behavior(first)
    best=tmp_path/"best.pt"
    latest=tmp_path/"latest.pt"

    first_history=first.fit_lead_conditions(
        [],[],epochs=2,validation_lead_counts=leads,
        monitor="macro_auroc",aggregate_monitor_name="mean_macro_auroc_5lead",
        monitor_mode="max",checkpoint_path=best,latest_checkpoint_path=latest,
        checkpoint_config=config,checkpoint_metadata=metadata,
        restore_best_at_end=False,
    )
    assert [row["epoch"] for row in first_history]==[1,2]

    resumed=make("standard")
    attach_deterministic_epoch_behavior(resumed)
    resumed_history=resumed.fit_lead_conditions(
        [],[],epochs=4,validation_lead_counts=leads,
        monitor="macro_auroc",aggregate_monitor_name="mean_macro_auroc_5lead",
        monitor_mode="max",checkpoint_path=best,latest_checkpoint_path=latest,
        resume_checkpoint_path=latest,checkpoint_config=config,
        checkpoint_metadata=metadata,restore_best_at_end=False,
    )

    assert [row["epoch"] for row in resumed_history]==[1,2,3,4]
    assert [row["monitor_value"] for row in resumed_history]==pytest.approx([1.0,2.0,3.0,4.0])
    payload=torch.load(latest,map_location="cpu",weights_only=False)
    assert payload["epoch"]==4
    assert payload["best_metric"]==pytest.approx(4.0)
    assert [row["epoch"] for row in payload["trainer_state"]["fit_state"]["history"]]==[1,2,3,4]
