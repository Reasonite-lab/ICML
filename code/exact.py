"""All arithmetic in the minimax recursion is integer, with one denominator per game."""
from fractions import Fraction as F
from math import comb,lcm
from pathlib import Path
import csv
import numpy as np
ROOT=Path(__file__).resolve().parents[1]/'results'
def mul(arr,l,h):
    z=arr*l
    z[...,1:]+=arr[...,:-1]*h
    return z
def likelihood(x,y,J,H,B):
    den=lcm(x.denominator,y.denominator)
    x,y=int(x*den),int(y*den)
    s=[np.eye(1,H+1,dtype=object)]
    d=[s[0][None]]
    for i in range(1,B+1):
        z=np.zeros((i+1,H+1),object);w=s[-1]
        z[:-1]=mul(w,den-x,den-y)
        z[-1]=mul(w[-1],x,y)
        s.append(z)
    for i in range(1,B//2+1):
        z=np.zeros((i+1,i+1,H+1),object);w=d[-1]
        z[:i,:i]=mul(w,(den-x)**2,(den-y)**2)
        z[1:,:i]=mul(w,x*(den-x),y*(den-y))
        z[:i,1:]=mul(w,x**2,y**2)
        d.append(z)
    out={}
    for r in range(max(0,B-J),B//2+1):
        z=s[B-2*r]
        for j in range(J-B+r):z=mul(z,1,1)
        out[r]=(z@d[r].reshape(-1,H+1)[:,::-1].T).reshape(B-2*r+1,r+1,r+1)
    return out,comb(J,H)*den**B
def multiplicity(u,r):
    a=np.array([comb(u,i) for i in range(u+1)],object)
    b=np.zeros((r+1,r+1),object)
    for i in range(r+1):
        for j in range(r-i+1):b[i,j]=comb(r,i)*comb(r-i,j)*2**i
    return a[:,None,None]*b[None]
def prepare(x,y,D,J=60,H=30,B=60):
    x,y,D=[F(str(z)) for z in (x,y,D)]
    q=lambda p:D*p/(1+(D-1)*p)
    p,d0=likelihood(x,y,J,H,B);a,d1=likelihood(q(x),q(y),J,H,B)
    d=lcm(d0,d1)
    leaves={};decisions={};fixed={}
    for r in p:
        mult=multiplicity(B-2*r,r)
        assert (mult*p[r]).sum()==d0 and (mult*a[r]).sum()==d1
        v0=p[r]*(d//d0);v1=a[r]*(d//d1)
        decisions[B,r]=(v1>v0).astype(np.int8)
        leaves[r]=np.minimum(v0,v1)
        fixed[B-r]=F((mult*leaves[r]).sum(),2*d)
    return leaves,decisions,fixed,2*d
def solve(game,B,mc,rc,policy=False):
    leaves,terms,fixed,den=game
    book=dict(terms) if policy else {}
    old={r:v for r,v in leaves.items() if r<=rc and B-r<=mc}
    if not old:raise ValueError('infeasible')
    best=min(fixed[B-r] for r in old)
    for t in reversed(range(B)):
        temp={}
        for r in range(max(0,t-mc),min(rc,t//2)+1):
            u=t-2*r
            if r not in old and not (u and r+1 in old):continue
            if r in old:
                z=old[r];cur=z[1:]+z[:-1]
            else:cur=np.full((u+1,r+1,r+1),den*2**(B+1),object)
            if policy:act=np.zeros(cur.shape,np.int8)
            if u and r+1 in old:
                z=old[r+1];w=z[:,1:,:-1]
                f=z[:,:-1,:-1]+w;g=w+z[:,:-1,1:]
                if policy:act[:-1][f<cur[:-1]]=1
                np.minimum(cur[:-1],f,out=cur[:-1])
                if policy:act[1:][g<cur[1:]]=2
                np.minimum(cur[1:],g,out=cur[1:])
            if policy:book[t,r]=act
            temp[r]=cur
        old=temp
    v=F(old[0].item(),den)
    assert 0<=v<=best
    return v,best,book
def play(book,B,J,draw,rng):
    unused=list(rng.permutation(J));sing=[[],[]];d1=d2=r=0
    for t in range(B):
        h=int(book[t,r][len(sing[1]),d1,d2])
        if h==0:
            i=unused.pop();sing[int(draw(i))].append(i)
        else:
            i=sing[h-1].pop();k=h-1+int(draw(i))
            d1+=int(k==1);d2+=int(k==2);r+=1
    return int(book[B,r][len(sing[1]),d1,d2]),B-r,r
if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    with open(ROOT/'exact.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow('x y D m fixed adaptive gain exact_fixed exact_adaptive'.split())
        for x,y,D in [(.05,.55,1.5),(.05,.55,4),(.05,.90,4),(.3,.5,4),(.4,.4,1.5)]:
            game=prepare(x,y,D)
            for m in ([30,35,40,45,50,55,60,-1] if y==.55 else [40,-1]):
                v,b,book=solve(game,60,60 if m==-1 else m,30 if m==-1 else 60-m)
                w.writerow([x,y,D,m,float(b),float(v),float(b-v),str(b),str(v)])
                print(x,y,D,m,float(b),float(v),flush=True)
