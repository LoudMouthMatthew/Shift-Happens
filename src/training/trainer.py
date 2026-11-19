"""Architecture-agnostic shared trainer for Shift-Happens."""
from __future__ import annotations
import inspect
import time
from copy import deepcopy
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any, Literal
import torch
from torch import Tensor, nn
from torch.optim import Optimizer
from src.augmentation.perturbations import apply_perturbations
from src.evaluation.contracts import validate_prediction_bundle
from src.masking.lead_masks import DEFAULT_LEAD_CONFIGURATIONS, apply_lead_mask, sample_lead_configurations
from src.training.checkpointing import load_checkpoint, save_checkpoint

TrainingStrategy=Literal["standard","structured_lead_dropout"]
MetricFn=Callable[...,dict[str,float]]


def validate_augmentation_config(config:dict[str,Any]|None, seed:int|None)->dict[str,Any]|None:
    """Validate/copy a perturbation mapping without advancing any training RNG."""
    if config is None:
        if seed is not None:
            raise ValueError("augmentation_seed requires augmentation_config")
        return None
    if not isinstance(config,dict) or not config:
        raise ValueError("augmentation_config must be a nonempty dict")
    if type(seed) is not int or seed < 0:
        raise ValueError("augmentation_seed must be an explicit non-negative int")
    candidate=deepcopy(config)
    validation_generator=torch.Generator(device="cpu").manual_seed(seed)
    waveform=torch.zeros((1,12,2),dtype=torch.float32)
    time_mask=torch.ones((1,2),dtype=torch.bool)
    apply_perturbations(waveform,time_mask,12,validation_generator,candidate)
    return candidate


def resolve_device(device:str|torch.device="auto")->torch.device:
    if isinstance(device,torch.device): return device
    if device=="auto":
        if torch.cuda.is_available(): return torch.device("cuda")
        if hasattr(torch.backends,"mps") and torch.backends.mps.is_available(): return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)

class Trainer:
    """Trainer for models returning raw logits [B,K].

    Shared batch keys: waveform [B,12,T], labels [B,K], optional time_mask [B,T],
    optional label_mask [B,K], record_key, and metadata.
    """
    def __init__(self, *, model:nn.Module, optimizer:Optimizer, criterion:nn.Module,
                 device:str|torch.device="auto", training_strategy:TrainingStrategy="standard",
                 lead_configurations:Sequence[int]=DEFAULT_LEAD_CONFIGURATIONS,
                 lead_probabilities:Sequence[float]|None=None, metric_fn:MetricFn|None=None,
                 gradient_clip_norm:float|None=None, lead_sampling_seed:int|None=None,
                 augmentation_config:dict[str,Any]|None=None, augmentation_seed:int|None=None):
        if training_strategy not in ("standard","structured_lead_dropout"):
            raise ValueError("Unknown training strategy")
        if gradient_clip_norm is not None and gradient_clip_norm<=0:
            raise ValueError("gradient_clip_norm must be positive")
        self.device=resolve_device(device)
        self.model=model.to(self.device)
        self.optimizer=optimizer
        self._validate_optimizer_parameters()
        self.criterion=criterion.to(self.device)
        self.training_strategy=training_strategy
        self.lead_configurations=tuple(int(x) for x in lead_configurations)
        self.lead_probabilities=None if lead_probabilities is None else tuple(float(x) for x in lead_probabilities)
        self.metric_fn=metric_fn
        self.gradient_clip_norm=gradient_clip_norm
        self._lead_generator=torch.Generator(device="cpu")
        self._lead_generator.manual_seed(int(torch.initial_seed()) if lead_sampling_seed is None else int(lead_sampling_seed))
        self.augmentation_config=validate_augmentation_config(augmentation_config,augmentation_seed)
        self._augmentation_generator=None
        if self.augmentation_config is not None:
            self._augmentation_generator=torch.Generator(device="cpu")
            self._augmentation_generator.manual_seed(int(augmentation_seed))
        params=inspect.signature(self.model.forward).parameters.values()
        signature=inspect.signature(self.model.forward).parameters
        self._accepts_time_mask="time_mask" in signature or any(p.kind==inspect.Parameter.VAR_KEYWORD for p in params)

    def _validate_optimizer_parameters(self)->None:
        model_ids={id(p) for p in self.model.parameters() if p.requires_grad}
        optimizer_ids={id(p) for g in self.optimizer.param_groups for p in g["params"]}
        if model_ids != optimizer_ids:
            raise ValueError("Optimizer parameters do not match the model after device placement. Move model to target device before constructing optimizer.")

    def state_dict(self)->dict[str,Any]:
        state={"format_version":1,"lead_generator_state":self._lead_generator.get_state()}
        if self._augmentation_generator is not None:
            state["format_version"]=2
            state["augmentation_generator_state"]=self._augmentation_generator.get_state()
        return state

    def load_state_dict(self,state:dict[str,Any])->None:
        if not state: return
        version=state.get("format_version")
        if version not in (1,2): raise ValueError("Unsupported trainer state")
        generator_state=state.get("lead_generator_state")
        if not isinstance(generator_state,Tensor) or generator_state.dtype!=torch.uint8:
            raise TypeError("lead_generator_state must be a torch.uint8 Tensor")
        # Checkpoint loading with map_location=self.device moves every tensor in the
        # payload, including CPU-generator RNG state, onto CUDA/MPS. CPU
        # torch.Generator instances require CPU ByteTensors.
        self._lead_generator.set_state(generator_state.detach().cpu())
        if self._augmentation_generator is None:
            if version==2:
                raise RuntimeError("Trainer state contains augmentation RNG but augmentation is disabled")
            return
        if version!=2:
            raise RuntimeError("Augmentation-enabled resume requires trainer state format_version 2")
        augmentation_state=state.get("augmentation_generator_state")
        if not isinstance(augmentation_state,Tensor) or augmentation_state.dtype!=torch.uint8:
            raise TypeError("augmentation_generator_state must be a torch.uint8 Tensor")
        self._augmentation_generator.set_state(augmentation_state.detach().cpu())

    @staticmethod
    def _extract(batch:dict[str,Any])->tuple[Tensor,Tensor,Tensor|None,Tensor|None]:
        if not isinstance(batch,dict): raise TypeError("Batch must be dict")
        if "waveform" not in batch or "labels" not in batch: raise KeyError("Batch requires waveform and labels")
        x,y=batch["waveform"],batch["labels"]
        if not isinstance(x,Tensor) or not isinstance(y,Tensor): raise TypeError("waveform/labels must be tensors")
        if x.ndim!=3 or x.shape[1]!=12: raise ValueError("waveform must be [B,12,T]")
        if y.ndim!=2 or y.shape[0]!=x.shape[0]: raise ValueError("labels must be [B,K]")
        tm=batch.get("time_mask")
        if tm is not None:
            if not isinstance(tm,Tensor) or tm.dtype!=torch.bool or tm.shape!=(x.shape[0],x.shape[2]):
                raise ValueError("time_mask must be bool [B,T]")
            if not tm[:,0].all() or (tm[:,1:] & ~tm[:,:-1]).any():
                raise ValueError("time_mask must be a nonempty valid prefix")
        lm=batch.get("label_mask")
        if lm is not None:
            if not isinstance(lm,Tensor) or lm.shape!=y.shape: raise ValueError("label_mask must be [B,K]")
            if not torch.isfinite(lm).all() or not torch.all((lm==0)|(lm==1)): raise ValueError("label_mask must be binary")
        return x,y,tm,lm

    def _prepare(self,batch):
        x,y,tm,lm=self._extract(batch)
        x=x.to(self.device,dtype=torch.float32,non_blocking=True)
        y=y.to(self.device,dtype=torch.float32,non_blocking=True)
        if tm is not None: tm=tm.to(self.device,dtype=torch.bool,non_blocking=True)
        if lm is not None: lm=lm.to(self.device,dtype=torch.float32,non_blocking=True)
        return x,y,tm,lm

    def _forward(self,x:Tensor,tm:Tensor|None)->Tensor:
        if tm is None: return self.model(x)
        if self._accepts_time_mask: return self.model(x,time_mask=tm)
        if bool(tm.all()): return self.model(x)
        raise TypeError("Padded batch requires model forward(waveform, time_mask=...)")

    def _loss(self,logits,y,lm):
        if lm is not None:
            try: return self.criterion(logits,y,lm)
            except TypeError as exc:
                if not bool((lm==1).all()): raise TypeError("Criterion does not support nontrivial label_mask") from exc
        return self.criterion(logits,y)

    def _training_mask(self,x):
        # Historical no-augmentation implementation: keep this path unchanged.
        if self.training_strategy=="standard": return apply_lead_mask(x,12)
        configs=sample_lead_configurations(x.shape[0],configurations=self.lead_configurations,
                                           probabilities=self.lead_probabilities,generator=self._lead_generator)
        return apply_lead_mask(x,configs)

    def _training_input(self,x,tm):
        if self.augmentation_config is None:
            return self._training_mask(x)
        if self.training_strategy=="standard":
            configuration=12
        else:
            configuration=sample_lead_configurations(
                x.shape[0],configurations=self.lead_configurations,
                probabilities=self.lead_probabilities,generator=self._lead_generator)
        masked=apply_lead_mask(x,configuration)
        assert self._augmentation_generator is not None
        return apply_perturbations(masked,tm,configuration,self._augmentation_generator,
                                   self.augmentation_config)

    def train_epoch(self,loader:Iterable[dict[str,Any]])->dict[str,float]:
        self.model.train(); total=0.; n=0
        for batch in loader:
            x,y,tm,lm=self._prepare(batch); x=self._training_input(x,tm)
            self.optimizer.zero_grad(set_to_none=True)
            logits=self._forward(x,tm)
            if logits.shape!=y.shape: raise ValueError("Model output must match labels [B,K]")
            loss=self._loss(logits,y,lm)
            if not torch.isfinite(loss): raise FloatingPointError("Non-finite training loss")
            loss.backward()
            if self.gradient_clip_norm is not None: torch.nn.utils.clip_grad_norm_(self.model.parameters(),self.gradient_clip_norm)
            self.optimizer.step()
            total+=float(loss.detach())*x.shape[0]; n+=x.shape[0]
        if n==0: raise ValueError("Training loader produced zero examples")
        return {"loss":total/n}

    @staticmethod
    def _identity(batch:dict[str,Any],n:int)->tuple[list[Any],list[Any],list[Any]]:
        def values(key):
            v=batch.get(key)
            if v is None: return [None]*n
            if isinstance(v,Tensor): return v.detach().cpu().tolist()
            if isinstance(v,(list,tuple)) and len(v)==n: return list(v)
            if n==1: return [v]
            raise ValueError(f"Invalid batched metadata field {key}")
        keys,ids,datasets=values("record_key"),values("record_id"),values("dataset_id")
        metadata=batch.get("metadata")
        if metadata is not None:
            if isinstance(metadata,dict):
                metadata=[{k:(v[i].item() if isinstance(v,Tensor) and v.ndim==1 else v[i] if isinstance(v,(Tensor,list,tuple)) else v)
                           for k,v in metadata.items()} for i in range(n)]
            if not isinstance(metadata,(list,tuple)) or len(metadata)!=n: raise ValueError("metadata must have one dict per example")
            for i,item in enumerate(metadata):
                if ids[i] is None: ids[i]=item.get("record_id")
                if datasets[i] is None: datasets[i]=item.get("dataset_id")
                if keys[i] is None and ids[i] is not None and datasets[i] is not None: keys[i]=f"{datasets[i]}/{ids[i]}"
        return keys,ids,datasets

    @torch.no_grad()
    def predict(self,loader,*,lead_count:int)->dict[str,Any]:
        self.model.eval(); ys=[]; ps=[]; masks=[]; keys=[]; ids=[]; datasets=[]
        for batch in loader:
            x,y,tm,lm=self._prepare(batch); k,i,d=self._identity(batch,x.shape[0]); keys+=k; ids+=i; datasets+=d
            logits=self._forward(apply_lead_mask(x,lead_count),tm)
            if logits.shape!=y.shape: raise ValueError("Model output must match labels [B,K]")
            p=torch.sigmoid(logits)
            if not torch.isfinite(p).all(): raise FloatingPointError("Non-finite probabilities")
            ys.append(y.cpu()); ps.append(p.cpu()); masks.append((torch.ones_like(y) if lm is None else lm).cpu())
        if not ys: raise ValueError("Prediction loader produced zero examples")
        bundle={"y_true":torch.cat(ys),"y_prob":torch.cat(ps),"label_mask":torch.cat(masks),
                "record_key":keys,"record_id":ids,"dataset_id":datasets,"lead_count":lead_count}
        return validate_prediction_bundle(bundle)

    @torch.no_grad()
    def validate(self,loader,*,lead_count:int=12)->dict[str,Any]:
        self.model.eval(); total=0.; n=0; ys=[]; ps=[]; masks=[]
        for batch in loader:
            x,y,tm,lm=self._prepare(batch); logits=self._forward(apply_lead_mask(x,lead_count),tm)
            if logits.shape!=y.shape: raise ValueError("Model output must match labels [B,K]")
            loss=self._loss(logits,y,lm)
            if not torch.isfinite(loss): raise FloatingPointError("Non-finite validation loss")
            total+=float(loss)*x.shape[0]; n+=x.shape[0]; ys.append(y.cpu()); ps.append(torch.sigmoid(logits).cpu())
            masks.append((torch.ones_like(y) if lm is None else lm).cpu())
        if n==0: raise ValueError("Validation loader produced zero examples")
        y_true,y_prob,label_mask=torch.cat(ys),torch.cat(ps),torch.cat(masks)
        out={"loss":total/n,"y_true":y_true,"y_prob":y_prob,"label_mask":label_mask}
        if self.metric_fn is not None:
            nontrivial=not bool((label_mask==1).all())
            if nontrivial:
                try:
                    params=inspect.signature(self.metric_fn).parameters.values()
                except (TypeError,ValueError) as exc:
                    raise TypeError("Cannot verify that metric_fn accepts label_mask") from exc
                positional=sum(p.kind in (inspect.Parameter.POSITIONAL_ONLY,inspect.Parameter.POSITIONAL_OR_KEYWORD)
                               for p in params)
                variadic=any(p.kind==inspect.Parameter.VAR_POSITIONAL for p in params)
                if positional<3 and not variadic:
                    raise TypeError("Nontrivial label_mask requires metric_fn(y_true, y_prob, label_mask)")
                metrics=self.metric_fn(y_true,y_prob,label_mask)
            else:
                metrics=self.metric_fn(y_true,y_prob)
            if not isinstance(metrics,dict): raise TypeError("metric_fn must return dict")
            out.update(metrics)
        return out

    def validate_lead_conditions(self,loader,*,lead_counts:Sequence[int]=DEFAULT_LEAD_CONFIGURATIONS):
        return {int(c):self.validate(loader,lead_count=int(c)) for c in lead_counts}

    def fit_lead_conditions(self,train_loader,validation_loader,*,epochs:int,
                            validation_lead_counts:Sequence[int]=DEFAULT_LEAD_CONFIGURATIONS,
                            monitor:str="macro_auroc",aggregate_monitor_name:str|None=None,
                            monitor_mode:Literal["min","max"]="max",patience:int|None=None,
                            checkpoint_path:str|Path|None=None,
                            latest_checkpoint_path:str|Path|None=None,
                            resume_checkpoint_path:str|Path|None=None,
                            checkpoint_config=None,checkpoint_metadata=None,
                            restore_best_at_end:bool=True)->list[dict[str,Any]]:
        """Train with one checkpoint objective averaged across lead conditions.

        Each per-lead monitored value must be finite. This supports the frozen
        project rule selecting both deep strategies by mean validation macro
        AUROC across 12/6/4/3/2 leads.
        """
        if epochs<=0: raise ValueError("epochs must be positive")
        if monitor_mode not in ("min","max"): raise ValueError("monitor_mode must be min/max")
        if patience is not None and patience<0: raise ValueError("patience must be >=0 or None")
        leads=tuple(int(x) for x in validation_lead_counts)
        if not leads or len(set(leads))!=len(leads):
            raise ValueError("validation_lead_counts must be nonempty and unique")
        if any(lead not in DEFAULT_LEAD_CONFIGURATIONS for lead in leads):
            raise ValueError("validation_lead_counts contains unsupported lead count")
        aggregate_name=aggregate_monitor_name or f"mean_{monitor}"
        if not isinstance(aggregate_name,str) or not aggregate_name:
            raise ValueError("aggregate_monitor_name must be a nonempty string")
        best=None; stale=0; history=[]; start_epoch=1
        elapsed_before=0.0
        if resume_checkpoint_path is not None:
            # Load resumable state through CPU so torch/global RNG and CPU
            # generator states remain valid ByteTensors. load_state_dict moves
            # model/optimizer tensors to their parameter devices as needed.
            payload=load_checkpoint(resume_checkpoint_path,model=self.model,optimizer=self.optimizer,
                                    map_location="cpu",restore_rng=True)
            if checkpoint_config is not None and payload.get("config")!=checkpoint_config:
                raise RuntimeError("Resume checkpoint config does not match this run")
            expected_metadata=dict(checkpoint_metadata or {})
            stored_metadata=payload.get("metadata") or {}
            for key,value in expected_metadata.items():
                if stored_metadata.get(key)!=value:
                    raise RuntimeError(f"Resume checkpoint metadata mismatch for {key}")
            trainer_state=payload.get("trainer_state") or {}
            self.load_state_dict(trainer_state)
            fit_state=trainer_state.get("fit_state") or {}
            history=list(fit_state.get("history") or [])
            stale=int(fit_state.get("stale",0))
            elapsed_before=float(fit_state.get("elapsed_seconds",0.0))
            best=payload.get("best_metric")
            start_epoch=int(payload["epoch"])+1
            if history and int(history[-1].get("epoch",-1))!=int(payload["epoch"]):
                raise RuntimeError("Resume checkpoint history does not end at checkpoint epoch")
            loader_state=fit_state.get("train_loader_generator_state")
            loader_generator=getattr(train_loader,"generator",None)
            if loader_state is not None:
                if not isinstance(loader_generator,torch.Generator):
                    raise RuntimeError("Resume checkpoint has DataLoader RNG state but loader has no generator")
                if not isinstance(loader_state,Tensor) or loader_state.dtype!=torch.uint8:
                    raise TypeError("train_loader_generator_state must be a torch.uint8 Tensor")
                loader_generator.set_state(loader_state.detach().cpu())
        session_started=time.perf_counter()
        for epoch in range(start_epoch,epochs+1):
            epoch_started=time.perf_counter()
            tr=self.train_epoch(train_loader)
            by_lead=self.validate_lead_conditions(validation_loader,lead_counts=leads)
            values=[]; summaries={}
            for lead in leads:
                val=by_lead[lead]
                if monitor not in val: raise KeyError(f"Missing monitored metric {monitor} at {lead} leads")
                current=float(val[monitor])
                if not torch.isfinite(torch.tensor(current)):
                    raise FloatingPointError(f"Non-finite monitored metric at {lead} leads")
                values.append(current)
                summaries[str(lead)]={"loss":float(val["loss"]),monitor:current}
            aggregate=float(sum(values)/len(values))
            improved=best is None or (monitor_mode=="min" and aggregate<best) or (monitor_mode=="max" and aggregate>best)
            epoch_seconds=time.perf_counter()-epoch_started
            elapsed_seconds=elapsed_before+(time.perf_counter()-session_started)
            completed_epochs=len(history)+1
            mean_epoch_seconds=(
                sum(float(row.get("epoch_seconds",0.0)) for row in history)
                + epoch_seconds
            ) / completed_epochs
            eta_seconds=max(0,epochs-epoch)*mean_epoch_seconds

            history.append({"epoch":epoch,"train_loss":tr["loss"],
                            "validation_lead_counts":list(leads),"validation":summaries,
                            "monitor":aggregate_name,"monitor_value":aggregate,
                            "improved":improved,
                            "epoch_seconds":epoch_seconds,
                            "elapsed_seconds":elapsed_seconds})
            if improved:
                best=aggregate; stale=0
            else:
                stale+=1
            metadata=dict(checkpoint_metadata or {})
            metadata.update({"selection_monitor":aggregate_name,
                             "selection_lead_counts":list(leads)})
            trainer_state=self.state_dict()
            loader_generator=getattr(train_loader,"generator",None)
            trainer_state["fit_state"]={
                "history":history,
                "stale":stale,
                "elapsed_seconds":elapsed_seconds,
                "train_loader_generator_state":(
                    loader_generator.get_state() if isinstance(loader_generator,torch.Generator) else None
                ),
            }
            if improved and checkpoint_path is not None:
                save_checkpoint(checkpoint_path,model=self.model,optimizer=self.optimizer,
                                epoch=epoch,best_metric=best,config=checkpoint_config,
                                metadata=metadata,trainer_state=trainer_state)
            if latest_checkpoint_path is not None:
                save_checkpoint(latest_checkpoint_path,model=self.model,optimizer=self.optimizer,
                                epoch=epoch,best_metric=best,config=checkpoint_config,
                                metadata=metadata,trainer_state=trainer_state)

            print(
                f"Epoch {epoch}/{epochs} | "
                f"train_loss={tr['loss']:.6f} | "
                f"{aggregate_name}={aggregate:.6f} | "
                f"best={float(best):.6f} | "
                f"epoch={epoch_seconds/60:.1f}m | "
                f"elapsed={elapsed_seconds/60:.1f}m | "
                f"ETA(max)={eta_seconds/60:.1f}m | "
                f"stale={stale}"
            , flush=True)

            if patience is not None and not improved and stale>patience: break
        if restore_best_at_end and checkpoint_path is not None and best is not None:
            payload=load_checkpoint(checkpoint_path,model=self.model,optimizer=self.optimizer,
                                    map_location=self.device)
            self.load_state_dict(payload.get("trainer_state",{}))
        return history

    def fit(self,train_loader,validation_loader,*,epochs:int,validation_lead_count:int=12,
            monitor:str="loss",monitor_mode:Literal["min","max"]="min",patience:int|None=None,
            checkpoint_path:str|Path|None=None,checkpoint_config=None,checkpoint_metadata=None,
            restore_best_at_end:bool=True)->list[dict[str,Any]]:
        if epochs<=0: raise ValueError("epochs must be positive")
        if monitor_mode not in ("min","max"): raise ValueError("monitor_mode must be min/max")
        if patience is not None and patience<0: raise ValueError("patience must be >=0 or None")
        best=None; stale=0; history=[]
        for epoch in range(1,epochs+1):
            tr=self.train_epoch(train_loader); val=self.validate(validation_loader,lead_count=validation_lead_count)
            if monitor not in val: raise KeyError(f"Missing monitored metric {monitor}")
            current=float(val[monitor])
            if not torch.isfinite(torch.tensor(current)): raise FloatingPointError("Non-finite monitored metric")
            improved=best is None or (monitor_mode=="min" and current<best) or (monitor_mode=="max" and current>best)
            history.append({"epoch":epoch,"train_loss":tr["loss"],"validation_loss":val["loss"],
                            "validation_lead_count":validation_lead_count,"monitor":monitor,
                            "monitor_value":current,"improved":improved})
            if improved:
                best=current; stale=0
                if checkpoint_path is not None:
                    save_checkpoint(checkpoint_path,model=self.model,optimizer=self.optimizer,epoch=epoch,best_metric=best,
                                    config=checkpoint_config,metadata=checkpoint_metadata,trainer_state=self.state_dict())
            else: stale+=1
            # patience=0 means stop on the first non-improving epoch.
            if patience is not None and not improved and stale>patience: break
        if restore_best_at_end and checkpoint_path is not None and best is not None:
            payload=load_checkpoint(checkpoint_path,model=self.model,optimizer=self.optimizer,map_location=self.device)
            self.load_state_dict(payload.get("trainer_state",{}))
        return history
