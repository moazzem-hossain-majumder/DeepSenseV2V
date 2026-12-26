"""Independent checks on aggregate replication, selection and causal controls."""
from itertools import combinations
import numpy as np
import pandas as pd
import pytest

from src.analysis_v11 import aggregate, read, paired, seeds, ROOT, LAGS
from src.gates_v11 import innovation_gate, circular_kalman, mixture
from src.replication_v11 import channel, scores, SEEDS
from src.road_v11 import choose, metric


def test_gate_limit_and_equality():
    width = np.sqrt(4+1.5*(2.4*256/(2*np.pi))**2*.04)
    assert width > 24
    args = np.array([4.,10.,width]), np.full(3,3.), np.full(3,10.)
    active, weight = innovation_gate(*args,"gauss")
    assert active.tolist()==[True,False,False]
    assert (weight[1:]==1).all()
    assert (innovation_gate(*args,"normalized")[1] < 1).all()
    v = read("variants")
    assert (v.effective<=v.eligible).all()
    late = v.query("lag==24 and method=='primary'")
    assert len(late)==8 and late.eligible.eq(0).all()
    a = read("blocks").query("lag==24").pivot(index=["s","block"],columns="method")
    for key in ("coverage","loss","severe"):
        np.testing.assert_array_equal(a[key].primary,a[key].off)


@pytest.mark.parametrize("lag",LAGS)
def test_delayed_controls_cannot_use_future(lag):
    rng = np.random.default_rng(45)
    d = dict(starts=np.array([0]),lengths=np.array([50]),ix=np.arange(27,50),
             p=rng.normal(size=(50,256)))
    gps = rng.random((23,256))
    args = (d,lag,np.arange(5))
    def run():
        return [mixture(*args,gps.argsort(1)[:,:5],3),
                circular_kalman(*args,gps,4,np.full(23,5.))]
    old = run()
    d["p"][36-lag+1:] = rng.normal(0,20,(13+lag,256))
    for x,y in zip(old,run(),strict=True):
        np.testing.assert_array_equal(x[:10],y[:10])
        metric(d["p"][27:],y)


def test_frozen_controls_and_nominal_horizon():
    b = read("blocks")
    for src,method,old in [("phase2","primary","imm_bayes"),("phase1","fixed","menu_fixed_mix"),
                           ("phase1","conditional","menu_conditional")]:
        ref=pd.read_csv(ROOT/f"results/{src}_v9/test_blocks.csv").query("group=='all'")
        for lag in LAGS:
            key = old if method=="conditional" else f"{old}{lag}"
            x=b[(b.method==method)&(b.lag==lag)].merge(ref[ref.method==key],
                on=["s","block","n"],validate="one_to_one",suffixes=("","_ref"))
            assert len(x)==13
            np.testing.assert_allclose(x[["coverage","severe","loss"]],x[["hit","severe_ref","loss_ref"]],atol=1e-5)
    a=read("clocks").query("split=='test' and horizon=='nominal'")
    e=pd.read_csv(ROOT/"results/phase2_v9/external_baselines.csv").query(
        "group=='all' and method=='morais_official_gps'")
    assert a.coverage.mean()==pytest.approx(e.hit.item())


def test_training_selection_and_paired_evidence():
    search=read("tuning")
    assert set(search.split)=={"train"} and len(search)==96
    chosen=choose(search.to_dict("records"))
    assert chosen==read("choices").set_index(["lag","family"]).config.to_dict()
    assert [chosen[l,"mixture"] for l in LAGS]==[3,1,1]
    a,b=aggregate()
    pd.testing.assert_frame_equal(a,read("scenario"))
    pd.testing.assert_frame_equal(b,read("influence"))
    p=paired()
    pd.testing.assert_frame_equal(p,read("paired"),atol=1e-7)
    q=p.merge(b[b.omit==0],on=["lag","method"],validate="one_to_one")
    assert len(q)==6
    np.testing.assert_allclose(q.gain,q.coverage)
    assert b.query("lag==24 and method=='ekf' and omit==39").coverage.item()<0


def test_telescope_and_events():
    a = read("decomposition")
    assert len(a)==24
    np.testing.assert_allclose(a.pred+a.belief+a.mix+a.residual,a.hit,atol=3e-7)
    assert (a.set_abs>=a.residual.abs()-1e-7).all()
    b=read("mechanism")
    assert (b.wins+b.losses+b.both+b.neither==b.n).all()
    assert (b.rescued_panel+b.both_panel_win<=b.wins).all()
    assert (b.lost_panel+b.both_panel_loss<=b.losses).all()
    g=b.query("lag==1 and method=='fixed'").groupby("group").sum(numeric_only=True)
    assert g.loc["all",["n","wins","losses","rescued_panel","both_panel_win"]].tolist()==[16796,452,95,111,328]
    assert g.loc["transition",["n","wins","losses"]].tolist()==[533,20,10]
    for keys in [["slow","mid","moving"],["transition","other"]]:
        for col in ("n","wins","losses"):
            assert g.loc[keys,col].sum()==g.loc["all",col]


def test_marginal_surrogate_sandwich_exhaustive_small_channel():
    # Seven equiprobable hit patterns per winner, including complementary events.
    rng=np.random.default_rng(801)
    hits=rng.random((6,7,6))<.4
    hits[np.arange(6),:,np.arange(6)]=True
    p=np.full(6,1/6)
    b=np.array([.16,.16,.16,.17,.17,.18])
    q=hits.mean(1)
    k=.98*q+.02*np.eye(6)
    m=(k+q)/2
    sets=[s for size in range(1,6) for s in combinations(range(6),size)]
    def g(mat,s):
        return mat[:,s].max(1)
    B=np.abs(p-b).sum()/2 + p@np.abs(q-k).max(1) + max(p@np.abs(g(m,s)-g(k,s)) for s in sets)
    for s in sets:
        c=hits[:,:,s].any(2).mean(1)
        d=p@(c-g(q,s))
        assert d>=-1e-12 and b@g(m,s)-B<=p@c+1e-12<=b@g(m,s)+B+d+2e-12


def test_seed_and_channel_accounting():
    a=read("replication")
    assert len(a)==1280 and set(a.seed)==set(SEEDS)
    assert not a.duplicated(["seed","stress","blockage","drive"]).any()
    np.testing.assert_allclose(a.ac-a.hybrid,a.gain,atol=1e-9)
    assert a.groupby(["seed","blockage","stress","environment"]).gain.mean().min()>2.65
    pd.testing.assert_frame_equal(seeds(),read("seeds"))
    assert round(seeds().gain.mean(),2)==6.07
    p=np.zeros((2,30,256))
    true,obs=channel(p,SEEDS[0],True)
    assert (true[:,0]==true[:,1]).all() and not np.array_equal(true,obs)
    p[:,:,1]=15
    obs[:,:,0]=100
    ids=np.tile(np.arange(5),(2,30,1))
    cov,loss,severe=scores(p,obs,ids)
    assert (cov==0).all() and (loss==15).all() and (severe==100).all()


def test_public_tail_curves_recover_coverage_and_severe_rates():
    a=read("tails")
    assert len(a)==7*4*151 and not a.duplicated(["method","s","tenths"]).any()
    assert (a.groupby(["method","s"]).exceed.diff().dropna()<=0).all()
    rates=(100*a.exceed/a.n).groupby([a.method,a.tenths]).mean().unstack()
    ref=pd.read_csv(ROOT/"results/phase2_v9/test_summary.csv").query("group=='all'").set_index("method")
    np.testing.assert_allclose(rates[30],100-ref.loc[rates.index,"hit"])
    np.testing.assert_allclose(rates[100],ref.loc[rates.index,"severe"])
