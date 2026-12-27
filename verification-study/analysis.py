import numpy as np
import matplotlib.pyplot as plt
fig,ax=plt.subplots(1,2,figsize=(11,4.8),layout='constrained')
for policy,color in [('local','#c34a26'),('external','#2464a1'),('influence','#007b68')]:
 z=np.load('shared_'+policy+'12.npz')
 ax[0].plot(np.arange(1,101),z['accuracy'].mean(1)/72*100,label=policy,color=color)
ax[0].axhline(70,ls=':',color='k');ax[0].axvline(50.5,ls='--',color='#888')
ax[0].set(title='Shared errors • 12 inspections per round',xlabel='Generation',ylabel='Mean rare-answer accuracy (%)')
ax[0].legend()
for group in ['hidden','stress']:
 for policy in ['equal','hub','late','adaptive']+(['simple'] if group=='stress' else []):
    a=np.load(group+'_'+policy+'.npz')
    assert np.all(a['checks'].sum(0)==1200)
    bad=a['correct']<51; f=bad.mean(0)
    print(group,policy,'overall %',100*f.mean(),'halfwidth',196*f.std(ddof=1)/20,'ever %',100*bad.any(0).mean())
    if group=='stress':
        shock=a['shock'];times=np.arange(-5,26)
        traj=[]
        for h in times:
            t=shock+h;valid=(t>=0)&(t<100)
            traj.append(bad[t[valid],np.arange(len(t))[valid]].mean()*100)
        ax[1].plot(times,traj,label=policy)
ax[1].set(title='Unannounced shock • 1,200 checks per run',xlabel='Rounds relative to onset',ylabel='Runs below 70% (%)')
ax[1].legend(ncol=2,fontsize=8)
for p in ax:p.spines[['right','top']].set_visible(False);p.grid(alpha=.18)
fig.savefig('Verification.png',dpi=160)
