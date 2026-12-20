from audit import *
from scipy.stats import binom
from scipy.signal import fftconvolve
from fractions import Fraction as F
def counts(n,a,b,c):
    return fftconvolve(binom.pmf(np.arange(a+1),a,b),binom.pmf(np.arange(n-a+1),n-a,c)).clip(min=0)
def stress(n,h):
    R=4.;w=.5;g=.5;b=.8;A=.3;beta=.3;c=1.2;alpha=.5
    e0=alpha*beta-h/w;e1=(1-alpha)*A-h/w
    l=int(n*(F(1,2)-F(str(h))*20/3));u=l/n
    d0=((1-u)*A/e1-1)/c
    H=int(np.ceil(n*(u*beta+d0)/(beta+d0)-1e-10));v=H/n
    assert 0<l<H<n
    d=beta*(v-u)/(1-v)
    assert 0<d<.5 and u*beta<=e0+1e-12 and (1-v)*(.5-(.5-d)/(4-3*(.5-d)))<=e1+1e-12
    assert abs((1-u)*g+u*b-(1-v)*(g-d)-v*b)<1e-12
    risks=[]
    for k in [1,2]:
        x=counts(n,l,b**k,g**k);y=counts(n,H,b**k,(g-d)**k)
        assert abs(x.sum()-1)+abs(y.sum()-1)<1e-7
        risks.append(.5*np.minimum(x,y).sum())
    return [n,h,l,H,d,*risks]
def summaries():
    f=pd.read_csv(ROOT/'audit.csv.gz')
    assert len(f)==31680 and abs(f.risk-(f.err0+f.err1)/2).max()<1e-11
    for name,extra in [('main',[]),('by_data',['data']),('by_pi',['pi']),('by_family',['family'])]:
        s=f.groupby(['protocol']+extra+['method'])[['risk','m','err0','err1','flip']].mean()
        s.to_csv(ROOT/(name+'.csv'))
        if extra:print(s.loc[s.index.get_level_values(-1).isin(['base','joint']),['risk','m','flip']].round(6).to_string())
    out=[]
    for tag,sub in f.groupby('protocol'):
        for scope in ['all',.60,.80]:
            data=sub if scope=='all' else sub[sub.pi==scope]
            for metric in ['risk','flip']:
                a=data.groupby(['data','family','seed','method'])[metric].mean().unstack()
                rng=np.random.default_rng(8642)
                W=rng.multinomial(24,[1/24]*24,size=(10000,10))/240
                for lhs,rhs in [('joint','base'),('joint','pairs'),('joint','single'),('joint','rank_only'),('old_rank','base'),('fixed40','base'),('cap2','base')]:
                    x=(a[lhs]-a[rhs]).to_numpy().reshape(10,24)
                    q=np.quantile(np.einsum('ijk,jk->i',W,x),[.025,.975])
                    out.append((tag,scope,metric,lhs,rhs,x.mean(),*q))
    tab=pd.DataFrame(out,columns='protocol scope metric lhs rhs mean low high'.split())
    tab.to_csv(ROOT/'paired.csv',index=False)
    print(tab.query('scope=="all" and (metric=="risk" or (lhs=="joint" and rhs=="base"))').round(7).to_string(index=False))
    stressdf=pd.DataFrame([stress(n,h) for h in [.005,.010] for n in [150,300,600,1200,2400,4800]],columns='n h l H d first double'.split())
    print(stressdf.round(7).to_string(index=False))
    stressdf.to_csv(ROOT/'stress.csv',index=False)
if __name__=='__main__':summaries()
