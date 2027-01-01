"""Trains the model of the Color Split AI Assist (src/threemfusion/geometry/stray.py) and tests it against simple rules.

    python scripts/train_stray.py           needs scikit-learn, which the program itself does not

Only made-up models are used: a bumpy body, a made-up design with fields, stripes, eyes, letters and freckles, and the same
paint after a conversion from a picture spoiled it. So the right color of every face is known."""
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy.sparse import coo_matrix, diags

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from threemfusion.geometry import stray  # noqa: E402
from threemfusion.geometry.surface import face_adjacency, face_areas  # noqa: E402
from threemfusion.model import Paint  # noqa: E402

TRAIN, TEST = range(100, 145), range(500, 520)


def smooth_matrix(n,pairs):
    a=np.concatenate([pairs[:,0],pairs[:,1],np.arange(n)]); b=np.concatenate([pairs[:,1],pairs[:,0],np.arange(n)])
    m=coo_matrix((np.ones(len(a)),(a,b)),shape=(n,n)).tocsr(); return diags(1/np.asarray(m.sum(1)).ravel())@m

def spoil(rng,v,f,lab,pal,strength=None):
    """blur the colors, add texture noise, and take the nearest color of the palette again"""
    pairs,_,_=face_adjacency(f); M=smooth_matrix(len(f),pairs); c=pal[lab].astype(float)
    edge=np.median(np.linalg.norm(v[f[:,0]]-v[f[:,1]],axis=1))
    for _ in range(int(np.clip((rng.uniform(0.1,0.7)/edge)**2*2,1,60))): c=M@c
    s=rng.uniform(0,45) if strength is None else strength
    n=rng.normal(size=(len(f),3))*0.5+rng.normal(size=(len(f),1))
    for _ in range(rng.integers(0,6)): n=M@n
    n/=n.std()+1e-9; c=c+s*n
    shade=rng.uniform(0,0.25)*(v[f].mean(1)@trimesh.unitize(rng.normal(size=3))/np.ptp(v,axis=0).max())*255; c=c+shade[:,None]
    return ((c[:,None]-pal[None].astype(float))**2).sum(2).argmin(1)

def palette(rng):
    k=rng.integers(2,7); P=[rng.integers(0,256,3)]
    if rng.random()<.5: P=[np.array([20,20,20]),np.array([235,235,230])]
    while len(P)<k:
        q=rng.integers(0,256,3)
        if min(np.linalg.norm(q-p) for p in P)>90: P.append(q)
    P=np.array(P); return P[rng.permutation(len(P))]

def design(rng,v,f,k):
    c=v[f].mean(1); n=len(f); size=np.ptp(v,axis=0).max(); lab=np.zeros(n,int)+rng.integers(k)
    for _ in range(rng.integers(1,4)):                      # large fields
        w=trimesh.unitize(rng.normal(size=3)); wob=np.sin(c@rng.normal(size=3)*rng.uniform(.1,.6))*rng.uniform(0,4)
        lab[(c@w+wob)>np.quantile(c@w,rng.uniform(.4,.85))]=rng.integers(k)
    spots=lambda: c[rng.integers(n)]
    for _ in range(rng.integers(0,3)):                      # stripes inside an area
        w=trimesh.unitize(rng.normal(size=3)); p=rng.uniform(.8,6); t=rng.uniform(.25,.6); a=np.linalg.norm(c-spots(),axis=1)<rng.uniform(.1,.4)*size
        x=c@w+np.sin(c@trimesh.unitize(rng.normal(size=3))*rng.uniform(.2,1.5))*rng.uniform(0,.3)*p; lab[a&((x/p)%1<t)]=rng.integers(k)
    for _ in range(rng.integers(0,4)):                      # eyes with pupils and a light spot
        o=spots(); r=rng.uniform(.8,5); d=np.linalg.norm(c-o,axis=1); a,b=rng.integers(k,size=2); lab[d<r]=a; lab[d<r*rng.uniform(.4,.7)]=b
        o2=c[np.argmin(np.linalg.norm(c-(o+rng.normal(size=3)*r*.25),axis=1))]; lab[np.linalg.norm(c-o2,axis=1)<max(r*rng.uniform(.1,.22),.18)]=rng.integers(k)
    for _ in range(rng.integers(0,5)):                      # strokes, as in letters and outlines
        o=spots(); q=[o]; w=trimesh.unitize(rng.normal(size=3))
        for _ in range(rng.integers(2,6)):
            w=trimesh.unitize(w+rng.normal(size=3)*.8); q.append(c[np.argmin(np.linalg.norm(c-(q[-1]+w*rng.uniform(.8,4)),axis=1))])
        r=rng.uniform(.12,.6); col=rng.integers(k)
        for a,b in zip(q,q[1:]):
            e=b-a; t=np.clip((c-a)@e/max(e@e,1e-9),0,1); lab[np.linalg.norm(c-a-t[:,None]*e,axis=1)<r]=col
    if rng.random()<.4:                                     # freckles and dots
        o=spots(); near=np.flatnonzero(np.linalg.norm(c-o,axis=1)<rng.uniform(4,15)); col=rng.integers(k); r=rng.uniform(.18,.9)
        for i in rng.choice(near,min(len(near),rng.integers(3,40))): lab[np.linalg.norm(c-c[i],axis=1)<r*rng.uniform(.8,1.2)]=col
    return lab

def shape(rng):
    m=trimesh.creation.icosphere(subdivisions=7,radius=1); v=np.array(m.vertices)*rng.uniform(10,26)*rng.uniform(.6,1.2,3)
    d=trimesh.unitize(np.array(m.vertices)); b=sum(rng.uniform(.5,1)*np.sin(d@rng.normal(size=3)*rng.uniform(2,7)+rng.uniform(0,6)) for _ in range(5))
    v=v*(1+rng.uniform(0,.06)*b)[:,None]+rng.normal(size=v.shape)*rng.uniform(0,.02); return v,np.array(m.faces,np.int64)

def examples(seeds):
    """(measures, whether the spot is really painted, area) of every spot on the models of these seeds"""
    X, Y, A = [], [], []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        v, f = shape(rng)
        pal = palette(rng)
        clean = design(rng, v, f, len(pal))
        lab = clean if rng.random() < .25 else spoil(rng, v, f, clean, pal)
        if len(np.unique(lab)) < 2:
            continue
        p = Paint(v, f, lab.astype(np.int32), np.arange(len(f)))
        d, x = stray.measures(p, pal)
        right = np.bincount(d.region, face_areas(v, f) * (lab == clean), minlength=len(d.area)) / np.maximum(d.area, 1e-15)
        use = d.area < stray.LARGEST
        X.append(x[use]), Y.append(right[use] > .5), A.append(d.area[use])
    return np.concatenate(X), np.concatenate(Y), np.concatenate(A)


def export(m, path):
    """The trees as plain arrays, so that the program needs no scikit-learn."""
    out, roots, at = {k: [] for k in ("feature", "limit", "left", "right", "value")}, [], 0
    for (tree,) in m._predictors:
        n = tree.nodes
        leaf = n["is_leaf"].astype(bool)
        roots.append(at)
        for k, x in (("feature", n["feature_idx"].astype(np.int16)), ("limit", n["num_threshold"]), ("left", np.where(leaf, 0, n["left"]).astype(np.int32)),
                     ("right", np.where(leaf, 0, n["right"]).astype(np.int32)), ("value", np.where(leaf, n["value"], 0).astype(np.float32))):
            out[k].append(x)
        at += len(n)
    np.savez_compressed(path, start=float(np.ravel(m._baseline_prediction)[0]), roots=np.array(roots, np.int32), **{k: np.concatenate(x) for k, x in out.items()})


def main():
    from sklearn.ensemble import HistGradientBoostingClassifier
    x, y, _ = examples(TRAIN)
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=.06, max_leaf_nodes=31, l2_regularization=1, random_state=0)
    m.fit(x, y, sample_weight=np.where(y, (~y).sum() / y.sum(), 1))
    export(m, stray.MODEL)
    print("trained on %d spots, %d of them real" % (len(y), y.sum()))
    x, y, area = examples(TEST)
    p = stray.chance_real(x)
    assert np.abs(p - m.predict_proba(x)[:, 1]).max() < 1e-5
    print("tested on %d others, %d of them real" % (len(y), y.sum()))

    def tell(name, gone):
        print("%-24s clears %4.1f%% of the stray spots, %4.1f%% of their area; loses %d of %d real ones, %.2f%% of their area" % (
            name, 100 * (gone & ~y).sum() / (~y).sum(), 100 * area[gone & ~y].sum() / area[~y].sum(), (gone & y).sum(), y.sum(), 100 * area[gone & y].sum() / area[y].sum()))
    for limit in (0.02, 0.06, 0.1, 0.2, 0.35, 0.5):
        tell("AI, below %.2f" % limit, p < limit)
    for w in (0.1, 0.2, 0.3, 0.4):
        tell("narrower than %.1f mm" % w, x[:, 0] < w)
    for s in (0.02, 0.05, 0.1, 0.2):
        tell("smaller than %.2f mm2" % s, x[:, 1] < s)


if __name__ == "__main__":
    main()
