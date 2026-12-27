"""Hidden change experiment. All policies have 1,200 external checks per run.
Bayesian filter observes flag counts only. It knows possible channel rates, not shock time.
The aggregate number correct is sufficient per node for this verifier."""
from experiment import W
import numpy as np
from scipy.special import softmax
import csv
R=400;P=128;T=100
def allocate(b,t,influence):
    n=np.repeat((b//3)[:,None],3,axis=1)
    if influence:
        # Half of checks distributed equally, remaining half at next hub.
        n[:]=b[:,None]//6
        n[:,W(t+1).sum(0).argmax()]+=b//2
    assert (n.sum(1)==b).all() and (n<=24).all()
    return n
def transit(x,e,t):return .02+.98*(e+(1-2*e)*(x@W(t).T))
def audit(q):return .03*q+.80*(1-q)
def corrected(q):return .97*q+.8*(1-q)
def step(q,n,rng):
    flags=rng.binomial(n,audit(q))
    return condition(q,n,flags,rng),flags
def condition(q,n,f,rng):
    # Positive and negative flag groups have different posterior correctness.
    g=audit(q)
    return (rng.binomial(24-n,q)+rng.binomial(f,.8*(1-q)/g)+rng.binomial(n-f,.97*q/(1-g)))/24
def run(mode,seed):
    world=np.random.default_rng(seed)
    rng=np.random.default_rng(seed+1)
    shock=np.random.default_rng(576).integers(5,96,R)
    x=np.full((R,3),.75);a=np.full((R,P,3),.75)
    state=np.zeros((R,P,1),bool)
    left=np.full(R,1200);scores=[];probs=[];spent=[];flags=[]
    for t in range(T):
        b=np.full(R,12)
        if mode=='late':b[:]=6 if t<50 else 18
        if mode=='simple' and t:
            # Recent flag frequency computed using the same audit budget.
            rate=np.sum(flags[-3:],axis=(0,2))/np.sum(spent[-3:],axis=0)
            b=np.where(rate>.15,18,6)
            b=np.clip(b,np.maximum(6,left-18*(99-t)),np.minimum(18,left-6*(99-t)))
        if mode=='adaptive' and t:
            b=np.where(probs[-1]>.15,18,6)
            b=np.clip(b,np.maximum(6,left-18*(99-t)),np.minimum(18,left-6*(99-t)))
        left-=b;spent.append(b)
        n=allocate(b,t,mode!='equal')
        x,f=step(transit(x,np.where(t>=shock[:,None],.06,.004),t),n,world)
        flags.append(f)
        scores.append(np.rint(x.sum(1)*24).astype(int))
        if mode not in ('adaptive','hub'):continue
        # Generic 2% hazard per step; exact experiment's timing law withheld.
        state|=rng.random(state.shape)<.02
        q=transit(a,np.where(state,.06,.004),t)
        g=audit(q)
        ll=(f[:,None]*np.log(g)+(n-f)[:,None]*np.log1p(-g)).sum(2)
        cdf=softmax(ll,axis=1).cumsum(1)
        # independent categorical resampling via sorted CDF with row offsets
        offset=np.arange(R)[:,None]*2
        ix=np.searchsorted((cdf+offset).ravel(),(np.arange(P)+rng.random((R,1)))/P+offset)
        state=state.reshape(-1,1)[ix]
        a=condition(q.reshape(-1,3)[ix],n[:,None],f[:,None],rng)
        y=a;event=np.zeros((R,P),bool);st=state.copy()
        for h in (1,2,3):
            st|=rng.random(st.shape)<.02
            mu=transit(y,np.where(st,.06,.004),t+h)
            # Baseline hub schedule with 12 checks in future generations.
            k=allocate(np.full(1,12),t+h,True)
            y=(rng.binomial(24-k,mu)+rng.binomial(k,corrected(mu)))/24
            event|=y.mean(-1)<.7
        probs.append(event.mean(1))
    assert (left==0).all()
    c=np.array(scores);bad=c<51;post=np.arange(T)[:,None]>=shock
    r=(post&bad).sum(0)/post.sum(0)
    print(mode,'post',r.mean(),'halfwidth',1.96*r.std(ddof=1)/np.sqrt(R),'ever',(post&bad).any(0).mean(),'all',bad.mean(),'pre',bad[~post].mean(),'post checks',np.array(spent)[post].mean(),flush=True)
    np.savez_compressed('stress_'+mode,correct=c,checks=spent,shock=shock,forecast=probs,flags=flags)
    if mode=='hub':
        y=bad[1:-2]|bad[2:-1]|bad[3:]
        p=np.array(probs)[:-3];ok=~bad[:-3]
        print('healthy origins prevalence',y[ok].mean(),'Brier',np.mean((p[ok]-y[ok])**2),'constant',y[ok].var(),flush=True)
        for th in [.15,.3,.5]:
            warn=(p>=th)&ok
            print(th,'precision',y[warn].mean(),'recall',warn[y&ok].mean(),flush=True)
if __name__=='__main__':
 for j,mode in enumerate(['equal','late','simple','hub','adaptive']):run(mode,41000+100*j)
