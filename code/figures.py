from audit import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
out=ROOT.parent/'figs';out.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':8.7,'axes.spines.top':False,'axes.spines.right':False,
 'font.family':'DejaVu Sans','axes.labelcolor':'#172936','text.color':'#172936','axes.edgecolor':'#8599a5','xtick.color':'#425562','ytick.color':'#425562','legend.frameon':False})
teal='#03746e';rust='#b44316';blue='#243e6a'
def start(width=3.25,height=2.05):
    fig,ax=plt.subplots(figsize=(width,height),layout='constrained')
    ax.set_axisbelow(True);ax.grid(axis='y',color='#dbe2e6',lw=.55)
    return fig,ax
def finish(f,name):
    f.savefig(out/(name+'.png'),dpi=520,facecolor='white');plt.close(f)
f,a=start()
df=pd.read_csv(ROOT/'reversal.csv').query('active==900')
for method,col,lab,sym in [('plugin',rust,'Fitted likelihood ratio','o'),('witness',teal,'Four-label test','s')]:
    v=df[df.rule==method]
    a.plot(range(len(v)),100*v.risk,marker=sym,c=col,ms=4,lw=1.7,label=lab)
a.set_xticks(range(5),df.B.unique());a.set_ylim(0,55);a.set_yticks([0,10,20,30,40,50])
a.set_xlabel('Total labels');a.set_ylabel('Balanced error (%)')
a.legend(loc='center right',fontsize=7.6)
finish(f,'reversal')
f,a=start()
df=pd.read_csv(ROOT/'stress.csv')
for h,ls,m in [(.005,'-','o'),(.01,'--','s')]:
    z=df[df.h==h]
    for what,col in [('first',blue),('double',teal)]:
        a.plot(range(len(z)),100*z[what],color=col,lw=1.4,ls=ls,marker=m,ms=3.3)
a.set_xticks(range(6),[150,300,600,1200,2400,4800],fontsize=7.6)
a.set_xlabel('Inputs in the mixed stratum');a.set_ylabel('Bayes error (%)')
a.set_ylim(-2,55);a.text(2.42,40.5,'One response',color=blue,fontsize=8)
a.text(2.23,24.8,'Two responses',color=teal,fontsize=8)
finish(f,'overlap')
f,a=start()
df=pd.read_csv(ROOT/'exact.csv').query('x==0.05 and y==0.55 and D==1.5 and m>0')
for k,c,m in [('fixed',blue,'o'),('adaptive',teal,'s')]:
    a.plot(df.m,100*df[k],color=c,label=k.capitalize(),lw=1.7,marker=m,ms=3.5)
a.set_xticks(df.m);a.legend(loc='upper right',fontsize=8)
a.set_ylabel('Minimax error (%)');a.set_xlabel('Distinct inputs out of 60 queries')
a.vlines(40,28.445,29.620,color=rust,lw=1.3)
finish(f,'orbit')
