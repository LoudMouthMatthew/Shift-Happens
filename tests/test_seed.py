import random,numpy as np,torch
from src.training.seed import seed_everything
def test_seed_repeats_streams():
    seed_everything(123); a=(random.random(),np.random.rand(),torch.rand(3))
    seed_everything(123); b=(random.random(),np.random.rand(),torch.rand(3))
    assert a[0]==b[0] and a[1]==b[1] and torch.equal(a[2],b[2])
