import numpy as np
import pytest
import torch
from src.dhaka_channel import (HISTORY,TARGET,T,ROUTES,track,observations,power,gain)
from src.dhaka_replay import reconstruct
from src.dhaka_score import main

pytestmark = pytest.mark.public_evidence


def test_timeline_motion_and_causality():
    np.testing.assert_allclose(np.diff(T[HISTORY]),.2)
    np.testing.assert_allclose(T[TARGET]-T[HISTORY[:,-1]],.5)
    assert HISTORY.min()==0 and TARGET.max()==199 and HISTORY.shape==(179,9)
    for k in ROUTES:
        for j in range(8):
            a = track(k,j)
            for x in [a['rx'],a['tx']]:
                assert np.linalg.norm(np.diff(x,n=2,axis=0),axis=1).max()*100<5
            assert np.linalg.norm(a['rx']-a['tx'],axis=1).min()>3
            g = observations(a,.25)
            a['rx'][17:] += 200
            np.testing.assert_array_equal(observations(a,.25)[0],g[0])


def test_panels_and_interventions():
    angles = torch.arange(4,dtype=torch.double)*torch.pi/2
    p = gain(angles)
    assert (p.argmax(1)//64).tolist()==[0,1,2,3]
    assert torch.all(p.max(1).values>1000*p.roll(128,1).gather(1,p.argmax(1)[:,None]).flatten())
    scan = (torch.arange(256,dtype=torch.double)-31.5)*torch.pi/128
    assert torch.equal(gain(scan).argmax(1),torch.arange(256))
    a = [track(next(iter(ROUTES)),1)]
    normal = power(a,'reference','cpu')
    blocked = power(a,'blockage','cpu')
    np.testing.assert_array_equal(normal,power(a,'gps2m','cpu'))
    np.testing.assert_allclose(normal.reshape(200,4,64)[:,:,::-1],power(a,'reversed','cpu').reshape(200,4,64))
    np.testing.assert_array_equal(normal[:,60:140].max(2)>blocked[:,60:140].max(2),True)
    np.testing.assert_array_equal(normal[:,:60],blocked[:,:60])
    np.testing.assert_array_equal(normal[:,140:],blocked[:,140:])


def test_cpu_replay():
    from src.dhaka_table import TABLE, render
    assert TABLE.read_text(encoding='utf8') == render()
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(4)
        main(reconstruct(),verify=True)
    finally:
        torch.set_num_threads(previous)
