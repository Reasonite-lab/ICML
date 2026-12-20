"""Bernstein certificates. A floating LP finds candidate vertices. Rational arithmetic certifies feasibility."""
from fractions import Fraction as F
from math import comb
from pathlib import Path
import numpy as np, sympy as sp
from scipy.optimize import linprog
import json
ROOT=Path(__file__).resolve().parents[1]/'results'
def restrict(n,l,r):
    A=[]
    for i in range(n+1):
        p=[F(1)]
        for a in [l]*(n-i)+[r]*i:
            p=[a*u+(1-a)*v for u,v in zip([0]+p,p+[0])]
        A.append(p)
    return A
def constraints(g,R,k):
    b=R*g/(1+(R-1)*g);a=g-g/(R-(R-1)*g);beta=b-g
    D=lambda y:R-(R-1)*y
    # Rows L f <= rhs, f contains Bernstein coefficients.
    rows=[]
    for l,r in [(F(0),g),(g,b),(b,F(1))]:
        A=restrict(k,l,r)
        for j,row in enumerate(A):
            y=l+(r-l)*F(j,k)
            rows.append((row,abs(y-g)))
            if l==b:rows.append(([-x for x in row],-beta))
        if r<=b:
            # (f-beta)*D(y) + beta/a*(g*D(y)-y) >= 0 at Bernstein degree k+1
            for j in range(k+2):
                s=F(j,k+1);y=l+(r-l)*s
                row=[-(1-s)*D(l)*u-s*D(r)*v for u,v in zip(A[min(k,j)],A[max(0,j-1)])]
                rows.append((row,-beta*D(y)+beta/a*(g*D(y)-y)))
    return [ (list(u)+[0],v) for u,v in rows]+[([w*int(i==j) for i in range(k+1)]+[-1],0)
                       for w in [1,-1] for j in range(k+1)]
def solve(g,R,k):
    rows=constraints(g,R,k)
    A=np.array([u for u,v in rows],float);b=np.array([v for u,v in rows],float)
    res=linprog([0]*(k+1)+[1],A_ub=A,b_ub=b,bounds=(None,None),method='highs')
    if not res.success:return None
    ix=[]
    for i in np.argsort(abs(res.slack)):
        if abs(res.slack[i])>1e-6:break
        if np.linalg.matrix_rank(A[ix+[i]],tol=1e-9)>len(ix):ix.append(i)
        if len(ix)==k+2:break
    if len(ix)<k+2:return None
    x=sp.Matrix([rows[i][0] for i in ix]).inv()*sp.Matrix([rows[i][1] for i in ix])
    c=[F(int(v.p),int(v.q)) for v in x]
    if any(sum(s*t for s,t in zip(u,c))>v for u,v in rows):return None
    return c[:-1]
def template(G,w,R):
    g=np.array(G,float);w=np.array(w,float);R=float(R)
    a=g-g/(R-(R-1)*g);beta=R*g/(1+(R-1)*g)-g
    L=a/(a+beta)
    alpha=np.zeros(len(g));need=w@a
    for j in np.argsort(-L):
        alpha[j]=min(1.,need/(w[j]*(a[j]+beta[j])))
        need-=w[j]*alpha[j]*(a[j]+beta[j])
        if need<1e-13:break
    lam=L[j];rho=w@(alpha*beta)
    scale=np.minimum(lam,(1-lam)*a/beta)
    assert abs(w@(scale*beta)-rho)<1e-9 and abs(w@((1-alpha)*a)-rho)<1e-9
    return rho,lam,scale,alpha
def audit(group,w,G,R,epsilon,coef,B,m,r,draw,rng):
    # group[i] is the public score type of row i. Weights are its actual fractions.
    rho,lam,scale,_=template(G,w,R)
    k=len(coef[0])-1;n=min(m,r//(k-1),B//k)
    if not (0<=epsilon<rho and B<=len(group) and m+r>=B and m>=1 and r>=0):raise ValueError
    used=min(m,n+B-k*n)
    ids=rng.choice(len(group),used,replace=False)
    z=[]
    for i in ids[:n]:
        count=sum(int(draw(i)) for _ in range(k))
        z.append(scale[group[i]]*float(coef[group[i]][count]))
    for i in ids[n:]:draw(i)
    for _ in range(B-n*k-used+n):draw(ids[0])
    return int(np.mean(z)>lam*epsilon+(rho-epsilon)/2) if n else int(rng.integers(2))
if __name__=='__main__':
    G=[F(1,4),F(1,2),F(3,4)];w=[.25,.5,.25];data={}
    for R in [F(3,2),F(4)]:
        rho,lam,scale,alpha=template(G,w,R)
        for k in range(1,13):
            tables=[solve(g,R,k) for g in G]
            if None not in tables:break
        assert None not in tables
        M=max(float(max(map(abs,c)))*v for c,v in zip(tables,scale))
        print(str(R),rho,lam,scale,alpha,k,M)
        data[str(R)]=dict(rho=rho,lam=lam,k=k,scaled_bound=M,coefficients=[[str(x) for x in c] for c in tables])
    (ROOT/'witness.json').write_text(json.dumps(data,indent=2))
