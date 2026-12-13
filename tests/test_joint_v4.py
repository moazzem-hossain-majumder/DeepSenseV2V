"""Exhaustive small-instance checks and replay of published blocks."""
import numpy as np
import pandas as pd
import pytest
from paper.internal_review.frontier import validate,points,OUT,pareto


@pytest.mark.public_evidence
def test_frontier():
    validate()
    expected=pd.read_csv(OUT/'frontier.csv',dtype={'scope':str})
    actual=points()
    pd.testing.assert_frame_equal(actual,expected,check_dtype=False,atol=1e-7)
    example=pd.DataFrame(dict(hit=[1,2,2,3,2],apl=[2,2,3,4,2]))
    assert pareto(example).tolist()==[False,True,False,True,True]


def test_actions_and_joint_oracle():
    import torch
    from src.joint_risk_v4 import actions,estimates,select
    act=actions()
    assert act.shape==(501,5) and len(set(map(tuple,np.sort(act,axis=1))))==501
    costs=np.random.default_rng(71).uniform(0,18,(3,15,128))
    costs[0,:,:]=12
    costs[0,:2,:]=0
    exact,proxy=estimates(torch.tensor(costs),torch.tensor(act))
    direct=costs[:,act].min(2)
    truth=np.stack([direct.mean(2),(direct>3).sum(2),(direct>10).sum(2)],2)
    np.testing.assert_allclose(exact.numpy(),truth)
    assert exact[0,51,1]==128 and proxy[0,51,1]==0
    prev=np.inf
    for k in (0,1,3,6,12):
        ids=select(exact,k).numpy()
        picked=truth[np.arange(3),ids]
        assert (picked[:,0]<=prev+1e-8).all()
        assert (picked[:,1]<=truth[:,0,1]+k).all()
        assert (picked[:,2]<=truth[:,0,2]).all()
        prev=picked[:,0]


def test_menu():
    from src.joint_risk_v4 import menu
    cost=np.zeros((2,128,256))
    base=np.array([[8,4,3,2,0],[255,254,4,8,1]])
    m=menu(cost,base)
    np.testing.assert_array_equal(m[:,:5],base)
    assert all(len(set(row))==15 for row in m)


@pytest.mark.cuda
def test_cuda_parity():
    import torch
    from src.joint_risk_v4 import exchange
    if not torch.cuda.is_available():
        pytest.skip('CUDA required')
    rng=np.random.default_rng(218)
    args=(rng.uniform(0,25,(300,256)).astype('f'),rng.integers(300,size=(10,128)),np.tile(np.arange(5),(10,1)))
    cpu=exchange(*args,device='cpu')
    gpu=exchange(*args)
    for key in cpu:
        np.testing.assert_allclose(cpu[key],gpu[key],atol=1e-7)
