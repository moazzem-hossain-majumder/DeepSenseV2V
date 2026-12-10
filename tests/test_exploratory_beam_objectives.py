import pytest
import torch
from src.exploratory_beam_objectives import objective

@pytest.mark.parametrize("kind", ["ce","soft","neighbor","pair","ce_pair","uniform3"])
def test_ordered_power_response(kind):
    p=torch.tensor([[0.,-2.,-12.]])
    z=torch.tensor([[2.,1.,-2.]],requires_grad=True)
    allowed=torch.eye(3,dtype=torch.bool)
    a=objective(z,p,kind,allowed)
    b=objective(z.flip(1),p,kind,allowed)
    assert a < b
    torch.testing.assert_close(a,objective(z,p+40,kind,allowed))
    a.backward()
    assert torch.isfinite(z.grad).all()

def test_no_unverified_adjacency():
    with pytest.raises(ValueError):
        objective(torch.zeros(1,3),torch.ones(1,3),"neighbor")
