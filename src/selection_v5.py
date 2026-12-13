"""Lag-19 source cross-fitting. Generate lists only. Resume by verified fold and seed."""
import json
import time
from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from src.joint_risk_v4 import histories,features,c,tr,ROOT,check,SEEDS
from src.study_v2_families import mine_anchors, scenario_weights, choose_from_scores
from src.study_v3_f11 import f11_targets,f11_build_action_sets,score_action_matrix
from src.study_v3_f14_power import f14_db_targets,features_b64,_fit_one_hgb

OUT=ROOT/'results/selection_v5'
CACHE=ROOT/'data/processed/selection_v5'
WIDTHS=(64,32,128,256)


def read(s,split):
    arms,ix,p,b=histories(s,split)
    x,d,m,margin=arms[19]
    assert margin>=1
    return (x,d,m),p,ix,b,margin


def order_of(d,offset,k):
    return np.argsort(np.minimum(.5*(np.roll(d,offset,axis=1)/.35)**2,20),kind='stable')[:,:k]


def fit_base(parts,k):
    x,d,m=[np.concatenate([v[0][j] for v in parts]) for j in range(3)]
    p=np.concatenate([v[1] for v in parts])
    offset=int(np.take_along_axis(p,(d.argmin(1)[:,None]+np.arange(256))%256,1).mean(0).argmax())
    order=order_of(d,offset,k)
    ranks=c.optimal(np.take_along_axis(p.max(1,keepdims=True)-p,order[:,:20],1)<=3)
    opts=tr.menu(order,ranks,m)
    model=c.model(x,c.outcomes(p,opts),500)
    model.n_jobs=1
    return offset,ranks,model


def start(model,k,data):
    offset,ranks,reg=model
    x,d,m=data
    order=order_of(d,offset,k)
    menu=tr.menu(order,ranks,m)
    j=c.choose(reg.predict(x),0.)
    return order.astype('uint8'),menu[np.arange(len(j)),j]


def train_components(data,seed):
    x,order,base,p,s=data
    anchors=mine_anchors(p,order,s,mode='scenario_balanced')
    sw=scenario_weights(s)
    xf=features_b64(x,order,base)
    targets=[fn(p,order,base,anchors) for fn in (f11_targets,f14_db_targets)]
    jobs=[(y[:,j],seed+shift+j) for family in targets for y,shift in zip(family[:2],(0,10))
          for j in range(y.shape[1])]
    fitted=joblib.Parallel(n_jobs=4,backend='loky',max_nbytes='1M')(
        joblib.delayed(_fit_one_hgb)(xf,y,sw,key) for y,key in jobs)
    families=[]
    for i,values in enumerate(targets):
        trees=[]
        for j,y in enumerate(values[:3 if i==0 else 2]):
            forest=ExtraTreesRegressor(n_estimators=64,min_samples_leaf=300 if j==2 else 400,
                         max_features=.75,random_state=seed+100*j,n_jobs=3).fit(xf,y,sample_weight=sw)
            forest.n_jobs=1
            trees.append(forest)
        families.append((fitted[i*50:(i+1)*50],trees))
    return anchors,families


def predict_parts(model,xf):
    out=[]
    for fitted,trees in model[1]:
        a=np.column_stack([v.predict(xf) for v in fitted]).astype('f')
        b=[v.predict(xf).astype('f') for v in trees]
        out.append(dict(hl=a[:,:5],hr=a[:,5:],el=b[0],er=b[1],ex=b[2] if len(b)>2 else None))
    return out


def decode(parts,anchors,order,base,simple=False):
    opts=f11_build_action_sets(order,base,anchors)
    h,d=[score_action_matrix(v,'hgb' if simple else 'blend',order,base,anchors,1.5) for v in parts]
    result=choose_from_scores(.5*h+.5*(d/15.),opts,base,.005)
    return result if simple else np.where(parts[0]['ex'][:,None]>.15,result,base)


def save(name,values,model,info):
    path=CACHE/f'{name}.npz'
    np.savez(path,**values)
    info.update(source=c.digest(Path(__file__)),sha256=c.digest(path))
    if model is not None:
        file=CACHE/f'{name}.joblib'
        joblib.dump(model,file)
        info.update(weights=c.digest(file))
    dest=OUT/f'{name}.json'
    dest.with_suffix('.tmp').write_text(json.dumps(info,indent=2))
    dest.with_suffix('.tmp').replace(dest)


def exists(name):
    file=OUT/f'{name}.json'
    if not file.exists():
        return False
    rec=json.loads(file.read_text())
    check(Path(__file__),rec['source'])
    check(CACHE/f'{name}.npz',rec['sha256'])
    if 'weights' in rec:
        check(CACHE/f'{name}.joblib',rec['weights'])
    return True


def main():
    CACHE.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    train={s:read(s,'train') for s in c.SCENARIOS}
    val={s:read(s,'val') for s in c.SCENARIOS}
    for k in WIDTHS:
        pairs={}
        for s in c.SCENARIOS:
            prefix=f'k{k}_s{s}'
            todo=[seed for seed in SEEDS if k!=256 and not exists(f'{prefix}_{seed}')]
            if exists(prefix) and not todo:
                continue
            sources=[i for i in c.SCENARIOS if i!=s]
            data=[train[i] for i in sources]
            query=tuple(np.concatenate((a,b)) for a,b in zip(train[s][0],val[s][0]))
            reg=fit_base(data,k)
            order,base=start(reg,k,query)
            if not exists(prefix):
                save(prefix,dict(order=order,gps=base),reg,
                     dict(s=s,k=k,train=sources,split=len(train[s][2]),n=len(base),
                          min_margin=min([v[4] for v in data]+[train[s][4],val[s][4]])))
            if k==256:
                print('trajectory',s,k,flush=True)
                continue
            parts=[]
            for i in sources:
                pair=tuple(j for j in sources if j!=i)
                if pair not in pairs:
                    pairs[pair]=fit_base([train[j] for j in pair],k)
                x=train[i][0]
                o,b=start(pairs[pair],k,x)
                parts.append((x[0],o,b,train[i][1],np.full(len(b),i)))
            cross=[np.concatenate(col) for col in zip(*parts)]
            for seed in todo:
                name=f'{prefix}_{seed}'
                stamp=time.monotonic()
                print('training',name,flush=True)
                model=train_components(cross,seed)
                comp=predict_parts(model,features_b64(query[0],order,base))
                full=decode(comp,model[0],order,base)
                simple=decode(comp,model[0],order,base,True)
                if k==64 and seed==218:
                    with np.load(ROOT/f'data/processed/joint_v4/refit{s}_19.npz') as prior:
                        np.testing.assert_array_equal(full[len(train[s][2]):],prior['refit'])
                save(name,dict(full=full,simple=simple),model,
                     dict(seed=seed,s=s,k=k,anchors=list(map(int,model[0])),sources=sources))
                print('saved',name,round(time.monotonic()-stamp,1),flush=True)
                del model


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
