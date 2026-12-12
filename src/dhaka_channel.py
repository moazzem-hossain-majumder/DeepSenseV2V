"""Synthetic 60 GHz power sweeps. All bearings clockwise from north."""
import json
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import CubicSpline

ROOT = Path(__file__).resolve().parents[1]
ROUTES = json.loads((ROOT/'paper/dhaka_routes_v2.json').read_text())
OUT = ROOT/'results/dhaka_v2'
T = np.arange(200)/10
END = np.arange(16,195)
HISTORY = END[:,None]-np.arange(16,-1,-2)
TARGET = END+5
# GPS sigma, obstructed, yaw, reverse within each panel, direct only
CASES = dict(direct=(0,False,0,False,True), ideal=(0,False,0,False,False),
             reference=(.25,False,0,False,False), gps2m=(2,False,0,False,False),
             blockage=(.25,True,0,False,False), yaw=(.25,False,7,False,False),
             combined=(2,True,7,False,False), reversed=(.25,False,0,True,False))


def bearing(v):
    return np.arctan2(v[...,1],v[...,0])


def track(route,j):
    rng = np.random.default_rng(72410+8*list(ROUTES).index(route)+j)
    ll = np.array(ROUTES[route])
    scale = 111195*np.array([1,np.cos(np.radians(ll[0,0]))])
    xy = (ll-ll[0])*scale
    distance = np.r_[0,np.linalg.norm(np.diff(xy,axis=0),axis=1).cumsum()]
    grid = np.arange(int(distance[-1]))
    road = gaussian_filter1d(np.stack([np.interp(grid,distance,v) for v in xy.T],1),110,axis=0)
    arc = np.r_[0,np.linalg.norm(np.diff(road,axis=0),axis=1).cumsum()]
    speed = rng.uniform(14,21) if list(ROUTES).index(route)<2 else rng.uniform(6,9)
    start = rng.uniform(150,arc[-1]-650)
    curve = CubicSpline(arc,road)
    def lane(d,offset):
        assert d.min()>0 and d.max()<arc[-1]
        p = curve(d)
        h = bearing(curve(d,1))
        return p+offset*np.stack([-np.sin(h),np.cos(h)],1)
    d = start+T*speed+1.5*np.sin(.35*T)
    rx = lane(d,0)
    gap = (T-10)*rng.uniform(2,5) if j%2 else (-1)**(j//2)*rng.uniform(22,80)+3*np.sin(.3*T)
    tx = lane(d+gap,3.6 if j%2 else 0)
    heading = bearing(np.gradient(rx,axis=0))
    side = np.array([-np.sin(heading[100]),np.cos(heading[100])])
    scatter = rx[100]+np.array([rng.uniform(12,28),-rng.uniform(12,28)])[:,None]*side
    noise = rng.normal(size=(len(T),2,2))
    for i in range(1,len(T)):
        noise[i] = .9*noise[i-1]+np.sqrt(.19)*noise[i]
    return dict(rx=rx,tx=tx,heading=heading,scatter=scatter,noise=noise,scale=scale,origin=ll[0])


def observations(a,sigma):
    xy = np.stack([a['rx'],a['tx']],1)+sigma*a['noise']
    g = np.zeros((len(T),2,3))
    g[:,:,:2] = a['origin']+xy/a['scale']
    return g.reshape(len(T),6)[HISTORY]


def gain(angle):
    """16-element half-wavelength ULA power, directional element attenuation."""
    boresight = torch.arange(4,device=angle.device,dtype=angle.dtype)*torch.pi/2
    local = angle[...,None,None]-boresight[:,None]
    local = torch.atan2(local.sin(),local.cos())
    scan = ((torch.arange(64,device=angle.device,dtype=angle.dtype)+.5)/64-.5)*torch.pi/2
    x = (local.sin()-scan.sin())/2
    array = 16*(torch.sinc(16*x)/torch.sinc(x)).square()
    element = 10**(-torch.clamp(12*(local/np.radians(65))**2,max=35)/10)
    return (array*element).flatten(-2)


def power(tracks,case,device):
    _,blocked,yaw,reverse,direct = CASES[case]
    rx,tx,h,sc = [np.stack([a[k] for a in tracks]) for k in ('rx','tx','heading','scatter')]
    links = np.concatenate([(tx-rx)[:,:,None],sc[:,None]-rx[:,:,None]],2)
    d = np.linalg.norm(links,axis=-1)
    d[:,:,1:] += np.linalg.norm(sc[:,None]-tx[:,:,None],axis=-1)
    assert d.min()>1
    angle = bearing(links)-h[:,:,None]-np.deg2rad(yaw)
    db = 30-20*np.log10(4*np.pi*d/.005)-.015*d-np.array([0,9,13])
    if blocked:
        db[:,60:140,0] -= 25
    if direct:
        db[:,:,1:] = -np.inf
    a = torch.as_tensor(angle,device=device,dtype=torch.float64)
    w = torch.as_tensor(10**(db/10),device=device,dtype=torch.float64)
    p = (gain(a)*w[...,None]).sum(-2)
    if reverse:
        p = p.reshape(*p.shape[:-1],4,64).flip(-1).flatten(-2)
    return (10*p.log10()).cpu().numpy()


def geometry(g):
    # Constant velocity using only the nine observable positions.
    xy = g[:,:,[0,1,3,4]].reshape(len(g),9,2,2)
    scale = np.column_stack([np.ones(len(g)),np.cos(np.deg2rad(g[:,-1,0]))])
    local = (xy-xy[:,-1:,:1])*scale[:,None,None]
    dt = np.arange(-4,5)*.2
    v = (local*dt[None,:,None,None]).sum(1)/(dt@dt)
    forecast = local.mean(1)+1.3*v
    beta = bearing(forecast[:,1]-forecast[:,0])-bearing(v[:,0])
    idx = np.arange(256)
    angles = (idx+.5-32)*np.pi/128
    return np.argsort(-np.cos(angles-beta[:,None]),axis=1,kind='stable')[:,:5]
