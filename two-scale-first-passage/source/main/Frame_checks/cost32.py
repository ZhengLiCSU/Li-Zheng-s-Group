"""Cost sensitivity. The projected development charge is not historical timing."""
from pathlib import Path
import json,numpy as np,csv
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import ScalarFormatter
c=json.loads(Path('cal/times1.json').read_text());t=json.loads(Path('measured.json').read_text())
s=np.loadtxt('precision.csv',delimiter=',')[[1,2,3],-1]
T=np.array([t[q]['total']for q in ('harmonic','split','nested')])
# Price the same complete shared bank for all methods. This is not a minimum required bank.
D=20*(c['screen']+c['angular']*8+c['nn']*4+c['hf']*64)
print('Scenario: recreating the shared full response bank, seconds and hours',D,D/3600)
mpl.rcParams.update({'font.family':'DejaVu Serif','font.size':8.5,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'pdf.fonttype':42})
fig,axes=plt.subplots(1,2,figsize=(8,3.35),layout='constrained')
with open('amortization.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow('arm groups online_s bank_s cumulative_s effective_s scaled_sd_percent'.split())
 for i,(name,col,style)in enumerate(zip(['Harmonic','Two scales','Stratified MFMC'],['black','#E00000','#002EC3'],['--','-',':'])):
  n=2**np.arange(0,9)
  for u in n:w.writerow([name,u,T[i],D,D+u*T[i],T[i]+D/u,s[i]/np.sqrt(u)])
  for j,ax in enumerate(axes):
   x=(T[i]*n+D*j)/3600
   y=s[i]/np.sqrt(n)
   ax.plot(x,y,style,c=col,lw=1.3,label=name)
   ax.scatter(x[[0,4,8]],y[[0,4,8]],s=11,c=col,zorder=4)
for j,ax in enumerate(axes):
 ax.set_xscale('log');ax.set_yscale('log')
 ax.set_yticks([.01,.03,.1,.3,1.]);ax.set_yticklabels(['0.01','0.03','0.1','0.3','1'])
 ax.set_xlabel('Cumulative time (h)');ax.set_ylabel('Projected scaled standard deviation (%)')
 ax.set_title(['(a) Existing models and bank','(b) Shared bank rebuilt once'][j],fontsize=9)
 ax.grid(visible=True,alpha=.24)
 ax.set_xticks([[.05,.2,1,5,15],[12,14,16,20,25]][j])
 ax.set_xticklabels([['0.05','0.2','1','5','15'],['12','14','16','20','25']][j])
 ax.minorticks_off()
 ax.legend(loc='upper right',frameon=False,fontsize=7.5)
fig.savefig('cost.pdf',bbox_inches='tight')
