"""Validation of recursively copied answers. Single rare category. No network access."""
import numpy as np, csv
from experiment import W
R=1200;T=100
def params(t,case):
    u=np.clip((t-49)/30,0,1)
    e=.004 if t<50 else .06
    b=0 if case=='independent' else .65
    s=.9-.55*u*(case=='decay')
    f=.02+.08*u*(case=='decay')
    return e,b,np.array([f,s,.02]),np.array([.03,.8,.8])
def run(case,policy,seed,budget=12):
    rng=np.random.default_rng(seed)
    # Initial 18 of 24 correct per node. Initial errors are visible.
    p=np.broadcast_to([.75,.25,0.],(R,3,3))
    a=[];flags=[];switch=[];risk=[]; est=np.full(R,.75)
    for t in range(T):
        e,b,local,external=params(t,case)
        x=W(t)@p
        v=.98*((1-e)*x[:,:,1]+e*(1-b)*x[:,:,0])
        z=.98*((1-e)*x[:,:,2]+e*b*x[:,:,0])
        q=np.stack([1-v-z,v,z],-1)
        # Column sums measure influence of a node on the next graph mean.
        n=np.full(3,budget//3)
        if policy=='influence':
            n=np.full(3,2);n[W(t+1).sum(0).argmax()]+=6
        # 3 sentinels for adaptive policy. Pre-decision uses previous audits only.
        if policy=='adaptive':
            high=est<.82
            ext=np.where(high[:,None],n,1)
        elif policy in ['external','influence']:ext=np.broadcast_to(n,(R,3))
        elif policy=='half':ext=np.broadcast_to(n//2,(R,3))
        else:ext=np.zeros((R,3),int)
        assert n.sum()==budget and (ext<=n).all()
        # Disjoint audited and unaudited items drawn from identical node laws.
        # Audit sets answer to opposite bit on flag (perfect fix for real error,
        # introduces visible error on false positive).
        y=rng.multinomial(24-n,q)
        reports=[];sizes=[]
        for cnt,rates in [(ext,external),(n-ext,local)]:
            counts=rng.multinomial(cnt,q)
            flagged=rng.binomial(counts,rates)
            y+=counts-flagged
            y[:,:,0]+=flagged[:,:,1:].sum(-1)
            y[:,:,1]+=flagged[:,:,0]
            reports.append(flagged.sum((1,2)));sizes.append(cnt.sum(1))
        assert (y.sum(2)==24).all() and (y>=0).all()
        p=y/24
        # Calibrated estimate of pre-audit accuracy from external checks.
        obs=reports[0]/np.maximum(1,sizes[0])
        est=.7*est+.3*(.80-obs)/.77
        # Monitor only: crude no-further-audit risk under high noise scenario.
        projection=est.copy()
        for _ in range(3):projection=.02+.98*(.06+.88*projection)
        risk.append(projection<.70)
        flags.append((reports[0]+reports[1])/budget)
        switch.append(sizes[0]/budget);a.append(p.mean(1))
    A=np.array(a);C=A[:,:,0];bad=C<.70;post=bad[50:];F=np.array(flags)
    # Use integer counts for certification. 50/72 < .70 < 51/72.
    tag=case+'_'+policy+str(budget)
    np.savez_compressed(tag,accuracy=np.rint(72*C).astype('u1'),blind=np.rint(72*A[:,:,2]).astype('u1'),flags=np.rint(F*budget).astype('u1'),external=np.rint(np.array(switch)*budget).astype('u1'),risk=risk)
    return [case,policy,budget,C[50:].mean(),post.mean(),1.96*post.mean(0).std(ddof=1)/np.sqrt(R),post.any(0).mean(),F[50:].mean(),A[50:,:,2].mean(),np.mean(switch),C[-1].mean()]
if __name__=='__main__':
 with open('verifier.csv','w') as f:
    w=csv.writer(f);w.writerow('case policy budget post_accuracy below halfwidth ever_below flag_rate blind_share external_share_all final'.split())
    for i,case in enumerate(['independent','shared','decay']):
        for j,policy in enumerate(['local','external','influence','half','adaptive']):
            row=run(case,policy,203000+i*100+j)
            w.writerow(row);f.flush();print(case,policy,*np.round(row[3:],4),flush=True)
    for j,k in enumerate([6,18,24,30,36,48,60,72]):
        row=run('shared','external',203900+j,k)
        w.writerow(row);print(k,*np.round(row[3:],5),flush=True)
