from src.training.config import deep_merge
def test_deep_merge():
    base={"training":{"monitor":"macro_auroc","epochs":None},"seed":42}
    assert deep_merge(base,{"training":{"epochs":3}})["training"]=={"monitor":"macro_auroc","epochs":3}
