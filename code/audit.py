"""Fixed-horizon, non-oracle decision rules and exact conditional scoring."""
import os
for a in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[a]='1'
from pathlib import Path
import numpy as np, pandas as pd
from scipy.special import expit,logit,softmax
from scipy.optimize import brentq
from sklearn import datasets
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parents[1]/'results'
ROOT.mkdir(exist_ok=True)
DATA=['breast_cancer','diabetes','digits','iris','wine']
B=60
def tilt(p,d):return expit(logit(p)+d)
def gain(g,d):return (tilt(g,d)-g)/np.tanh(d/4)
def allocate(g,d,lam=2.,scale=.8,B=60,m=60,r=59,cap=60):
    """Integer optimum for the penalized design objective."""
    g=np.asarray(g); hi=min(B,len(g),m);lo=max(1,B-r,(B+cap-1)//cap)
    if lo>hi or lam<0 or min(scale,d)<=0:raise ValueError('infeasible')
    u=gain(g,scale*d)
    idx=np.argsort(-u,kind='stable')[:hi]
    n=np.zeros(hi,int);n[:lo]=1
    for _ in range(B-lo):
        j=np.argmax(np.where(n<cap,u[idx]-lam*(2*n+1)/B,-np.inf))
        n[j]+=1
    return np.repeat(idx,n)
def base(g,d,m=40):
    idx=np.argsort(-gain(g,d),kind='stable')[:m]
    return np.repeat(idx,B//m+(np.arange(m)<B%m))
def estimate(g,c,s):
    a=.05*np.arange(1,61);ne=c.sum()**2/(c@c)
    score=ne*(np.log1p(np.expm1(a)*g[:,None]).mean(0)-np.log1p(s*np.expm1(a)))-np.log(a)
    return softmax(score)@a
def cutoff(g,d,ii):
    return np.log1p(np.expm1(d)*g[ii]).sum(-1)/d
def plans(g,d):
    return dict(base=base(g,d),pairs=base(g,d,30),single=base(g,d,60),triples=base(g,d,20),
                joint=allocate(g,d),old_rank=allocate(g,d,scale=1),
                rank_only=base(g,.8*d),cap2=allocate(g,d,cap=2),
                fixed40=allocate(g,d,m=40,r=20),pen1=allocate(g,d,lam=1),pen4=allocate(g,d,lam=4))
def decide(g,d,draw):
    ii=allocate(np.asarray(g),d)
    y=[draw(int(i)) for i in ii]
    return int(sum(y)>np.floor(cutoff(np.asarray(g),d,ii)+1e-12))
def pb(p):
    p=np.asarray(p)
    f=np.zeros(p.shape[:-1]+(p.shape[-1]+1,));f[...,0]=1
    for i in range(p.shape[-1]):
        a=p[...,i:i+1]
        f[...,1:i+2]=(1-a)*f[...,1:i+2]+a*f[...,:i+1]
        f[...,0]*=1-a[...,0]
    return f
@lru_cache(None)
def features(name):
    X=getattr(datasets,'load_'+name)().data.astype(float)
    X=StandardScaler().fit_transform(X[:,X.var(0)>1e-12])
    if X.shape[1]>16:X=PCA(16,random_state=0).fit_transform(X)
    return X
def law(X,idx,fam,seed):
    rng=np.random.default_rng([170,idx,fam,seed])
    xx=StandardScaler().fit_transform(X)
    if fam==0:s=xx@rng.normal(size=xx.shape[1])
    else:s=np.tanh(xx@rng.normal(size=(xx.shape[1],32))/np.sqrt(xx.shape[1]))@rng.normal(size=32)
    s=(s-s.mean())/s.std()
    def prob(a):
        b=brentq(lambda b: expit(a*s+b).mean()-.5,-120,120)
        return expit(a*s+b)
    a=brentq(lambda a:np.abs(prob(a)-.5).mean()-.3,.001,25)
    return prob(a)
def run(key):
    idx,k,seed=key;name=DATA[idx];X=features(name);P=law(X,idx,k,seed)
    assert abs(P.mean()-.5)<1e-9 and abs(abs(P-.5).mean()-.3)<1e-9
    A=np.arange(len(X));out=[]
    for j in range(3):
        for h,protocol in enumerate(['shared','split']):
            rng=np.random.default_rng([303,idx,k,seed,j,h])
            if h:
                R=rng.permutation(A);cut=int(len(R)*(.6 if len(R)>=800 else .5))
                src,tar=R[:cut],R[cut:]
            else:src=tar=A
            ss=rng.choice(src,size=1400)
            y=(rng.random(1400)<P[ss]).astype(int)
            scale=StandardScaler().fit(X[ss])
            fit=LogisticRegression(C=1,solver='lbfgs',max_iter=5000,tol=1e-10).fit(scale.transform(X[ss]),y)
            scores=fit.predict_proba(scale.transform(X))[:,1].clip(1e-10,1-1e-10)
            for pi in [.6,.8]:
                D=pi/(1-pi)
                T=1+(D-1)*P[tar];T/=T.sum()
                if not h:
                    q=tilt(P,np.log(D))
                    assert np.allclose(T*q/pi,P*2/len(X)) and np.allclose(T*(1-q)/(1-pi),2*(1-P)/len(X))
                tt=rng.choice(tar,p=T,size=1000)
                _,ii,c=np.unique(X[tt],axis=0,return_index=True,return_counts=True)
                ids=tt[ii];assert len(ids)>=60
                d=estimate(scores[tt],c,y.mean());g=scores[ids]
                # Freeze every action and threshold before conditional evaluation.
                a=plans(g,d);I=np.stack(list(a.values()));K=cutoff(g,d,I)
                assert I.shape==(len(a),60)
                lawpair=np.stack([P[ids],tilt(P[ids],np.log(D))])
                f=pb(lawpair[:,I])
                assert np.max(abs(f.sum(-1)-1))<1e-11
                cdf=f.cumsum(-1)
                e=np.take_along_axis(cdf,np.floor(K+1e-12).astype(int)[None,:,None],-1)[...,0]
                means=lawpair[:,I].sum(-1)
                for l,label in enumerate(a):
                    er0,er1=1-e[0,l],e[1,l]
                    out.append((name,['linear','mlp'][k],seed,j,protocol,pi,d,len(ids),label,len(set(I[l])),
                          er0,er1,.5*(er0+er1),int(means[0,l]>K[l] or means[1,l]<K[l])))
    return out
if __name__=='__main__':
    keys=[(i,k,s) for i in range(5) for k in (0,1) for s in range(301,325)]
    with ProcessPoolExecutor(4) as pool:
        data=[a for batch in pool.map(run,keys) for a in batch]
    f=pd.DataFrame(data,columns='data family seed draw protocol pi d candidates method m err0 err1 risk flip'.split())
    f.to_csv(ROOT/'audit.csv.gz',index=False,compression={'method':'gzip','mtime':0},float_format='%.14g')
    print(f.shape,f.candidates.min())
    print(f.groupby(['protocol','method'])[['risk','m','err0','err1','flip']].mean().round(6).to_string())
