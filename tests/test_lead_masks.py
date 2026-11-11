import pytest,torch
from src.masking.lead_masks import LEAD_CONFIGS,LEAD_ORDER,apply_lead_mask,lead_mask,sample_lead_configurations

def test_official_configs():
    assert LEAD_CONFIGS=={12:LEAD_ORDER,6:("I","II","III","aVR","aVL","aVF"),4:("I","II","III","V2"),3:("I","II","V2"),2:("I","II")}
@pytest.mark.parametrize("n",[12,6,4,3,2])
def test_mask_counts(n): assert int(lead_mask(n).sum())==n
def test_per_example_mask_preserves_shape():
    x=torch.ones(3,12,8); y=apply_lead_mask(x,[12,4,2])
    assert y.shape==x.shape and y[:,:,0].sum(1).tolist()==[12,4,2]
def test_sampling_reproducible():
    a=sample_lead_configurations(100,generator=torch.Generator().manual_seed(9))
    b=sample_lead_configurations(100,generator=torch.Generator().manual_seed(9))
    assert torch.equal(a,b)
