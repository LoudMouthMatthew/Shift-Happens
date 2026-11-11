import pytest,torch
from src.training.losses import build_multilabel_loss
def test_masked_unknown_target():
    c=build_multilabel_loss(); logits=torch.tensor([[.1,-.2]],requires_grad=True); mask=torch.tensor([[1.,0.]])
    a=c(logits,torch.tensor([[1.,float("nan")]]),mask); b=c(logits,torch.tensor([[1.,0.]]),mask)
    torch.testing.assert_close(a,b)
def test_empty_mask_rejected():
    with pytest.raises(ValueError): build_multilabel_loss()(torch.zeros(1,2),torch.zeros(1,2),torch.zeros(1,2))
