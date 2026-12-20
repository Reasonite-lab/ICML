"""Independent small-instance and regression checks; run after all result tables exist."""
from audit import *
from witness import constraints,template,audit as block_audit
import exact,json
from itertools import combinations,product
from fractions import Fraction as F
from scipy.stats import binom
from functools import lru_cache

def full_history(x,y,D,J,H,B,m,r):
    # All permutations of the population, all legal arm choices. Exact fractions.
    z=[]
    for ids in combinations(range(J),H):
        z.append(tuple(y if i in ids else x for i in range(J)))
    q=[tuple(D*p/(1+(D-1)*p) for p in a) for a in z]
    @lru_cache(None)
    def rec(s):
        v=[a+b for a,b in s];M=sum(t>0 for t in v);t=sum(v)
        if t==B:
            def L(p):
                out=F(1)
                for (f,a),u in zip(s,p):out*=u**a*(1-u)**f
                return out
            return min(sum(map(L,z)),sum(map(L,q)))/(2*len(z))
        values=[]
        for i,n in enumerate(v):
            if n>=2 or M+int(n==0)>m or t-M+int(n>0)>r:continue
            val=0
            for j in [0,1]:
                temp=list(s);a,b=temp[i];temp[i]=(a+1-j,b+j)
                val+=rec(tuple(temp))
            values.append(val)
        return min(values)
    return rec(((0,0),)*J)
rng=np.random.default_rng(881)
for J,H,B in [(4,1,5),(4,2,5),(5,3,6)]:
    x,y,D=F(1,20),F(11,20),F(3,2)
    game=exact.prepare(x,y,D,J,H,B)
    for m,r in [(3,B-3),(4,B-4),(J,B//2)]:
        risk,_,book=exact.solve(game,B,m,r,True)
        assert risk==full_history(x,y,D,J,H,B,m,r)
        for _ in range(12):
            _,a,b=exact.play(book,B,J,lambda i:int(rng.integers(2)),rng)
            assert a<=m and b<=r and a+b==B
print('9 exact rational comparisons with enumerated assignment and arm histories passed')
raw=pd.read_csv(ROOT/'exact.csv')
v=.5*np.minimum(binom.pmf(np.arange(61),60,.4),binom.pmf(np.arange(61),60,.5)).sum()
assert np.allclose(raw.query('x==.4').adaptive,v,atol=1e-13,rtol=0)
for _ in range(50):
    g=rng.uniform(.02,.98,4);d=rng.uniform(.15,2)
    m=int(rng.integers(2,5));r=int(rng.integers(7-m,7));cap=int(rng.integers((7+m-1)//m,8))
    I=allocate(g,d,B=7,m=m,r=r,cap=cap)
    u=gain(g,.8*d)
    def f(v):return v@u-2/7*(v@v)
    assert abs(f(np.bincount(I,minlength=4))-max(f(np.asarray(z)) for z in product(range(cap+1),repeat=4) if sum(z)==7 and 7-r<=np.count_nonzero(z)<=m))<1e-10
print('50 exhaustive integer design checks passed')
g=[F(1,4),F(1,2),F(3,4)];w=[.25,.5,.25]
for key,row in json.loads((ROOT/'witness.json').read_text()).items():
    R=F(key);k=row['k'];c=[[F(z) for z in line] for line in row['coefficients']]
    for y,v in zip(g,c):
        assert all(sum(s*b for s,b in zip(a,v+[max(map(abs,v))]))<=b0 for a,b0 in constraints(y,R,k))
        for x0 in np.linspace(0,1,10001):
            b=float(R)*float(y)/(1+(float(R)-1)*float(y));a=float(y)-float(y)/(float(R)-(float(R)-1)*float(y))
            from math import comb
            z=sum(float(cj)*comb(k,j)*x0**j*(1-x0)**(k-j) for j,cj in enumerate(v))
            assert z<=abs(x0-float(y))+1e-8 and z>=b-float(y)-(b-float(y))/a*max(0,float(y)-x0/(float(R)-(float(R)-1)*x0))-1e-8
    for m,r in [(40,20),(60,0),(1,59),(20,40),(60,59)]:
        calls=[]
        block_audit(np.repeat(np.arange(3),[25,50,25]),w,g,R,.03,c,60,m,r,lambda i:calls.append(i) or 1,rng)
        assert len(calls)==60 and len(set(calls))<=m and 60-len(set(calls))<=r
print('6 heterogeneous rational certificates, dense pointwise checks, and hard budgets passed')
for n in [3,5,8]:
    p=rng.random(n);z=np.zeros(n+1)
    for y in product([0,1],repeat=n):z[sum(y)]+=np.prod(np.where(y,p,1-p))
    assert np.allclose(pb(p),z,atol=1e-13,rtol=0)
print('count convolution independently verified')
f=pd.read_csv(ROOT/'audit.csv.gz')
assert len(f)==31680 and f.candidates.min()>=60
assert f.risk.between(0,.500001).all()
for k in [(0,0,301),(3,1,324)]:
    vals=run(k);t=f[(f.data==DATA[k[0]])&(f.family==['linear','mlp'][k[1]])&(f.seed==k[2])]
    assert np.max(abs(t.risk.values-np.array([v[-2] for v in vals])))<1e-10
print('two complete conditional-seed batches reproduced')
