"""Exact finite-sample convolution, identical designs, informative failures included."""
from audit import *
from scipy.stats import hypergeom,binom
from witness import constraints
from fractions import Fraction as F
co=[46,-21,-31,46,40]
cert=[F(w,100) for w in co]+[F(46,100)]
assert all(sum(x*y for x,y in zip(u,cert))<=b for u,b in constraints(F(1,2),F(4),4))
def errors(J,N,B,p,world):
    n=B//4
    prob=hypergeom.pmf(np.arange(n+1),J,N,n)
    # A is the number of selected active rows. The others always yield four zeros.
    u=binom.pmf(np.arange(5),4,p)
    assert abs(prob.sum()-1)<1e-10
    f=np.array([1.]);vs=[]
    for a in range(n+1):
        assert abs(f.sum()-1)<1e-10
        threshold=15*n-46*(n-a)+31*a
        split=max(threshold+1,0)
        vs.append(f[:split].sum() if world else f[split:].sum())
        z=np.zeros(len(f)+77)
        for j in range(5):z[co[j]+31:co[j]+31+len(f)]+=u[j]*f
        f=z
    c=int(B*np.log(2.5)/np.log(4))
    plugin=prob@(binom.cdf if world else binom.sf)(c,4*np.arange(n+1),p)
    block=prob@np.array(vs)
    return plugin,block
if __name__=='__main__':
    rec=[]
    for N in [1200,900]:
        for B in [60,120,240,600,1200]:
            e0=errors(1200,N,B,.5,0);e1=errors(1200,N,B,.8,1)
            for j,label in enumerate(['plugin','witness']):
                rec.append([N,B,label,e0[j],e1[j],(e0[j]+e1[j])/2])
    f=pd.DataFrame(rec,columns='active B rule err0 err1 risk'.split())
    f.to_csv(ROOT/'reversal.csv',index=False)
    print(f.round(6).to_string(index=False))
