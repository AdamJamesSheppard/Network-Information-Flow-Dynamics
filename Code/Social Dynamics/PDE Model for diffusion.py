"""Diffusion and logistic reaction on an undirected weighted graph."""
import numpy as np
def simulate(adjacency, initial, steps=100, dt=.05, diffusion=.2, reaction_rate=.1):
    A=np.asarray(adjacency,dtype=float)
    u=np.asarray(initial,dtype=float).copy()
    if u.ndim!=1 or A.shape!=(u.size,u.size) or not u.size:
        raise ValueError("State and square adjacency must align")
    if not np.isfinite(A).all() or np.any(A<0) or not np.allclose(A,A.T,rtol=0,atol=1e-12) or np.any(np.diag(A)!=0):
        raise ValueError("Require finite, symmetric, nonnegative weights and zero diagonal")
    if not np.isfinite(u).all() or np.any((u<0)|(u>1)):
        raise ValueError("Initial state must lie in [0,1]")
    if isinstance(steps,bool) or not isinstance(steps,int) or steps<0:
        raise ValueError("steps must be a nonnegative integer")
    if not np.isfinite([dt,diffusion,reaction_rate]).all() or dt<=0 or diffusion<0 or reaction_rate<0:
        raise ValueError("Invalid timestep or rate")
    A=(A+A.T)/2
    degree=A.sum(axis=1)
    if dt*(diffusion*degree.max()+reaction_rate)>1:
        raise ValueError("Reduce dt: sufficient bound for a state in [0,1] would be violated")
    history=[u.copy()]
    for _ in range(steps):
        u=u+dt*(diffusion*(A@u-degree*u)+reaction_rate*u*(1-u))
        history.append(u.copy())
    return np.asarray(history)
def main():
    import matplotlib.pyplot as plt
    # Two rings joined by a bridge, with fixed node ordering.
    n=16;A=np.zeros((n,n))
    for start in (0,8):
        for i in range(8):
            a=start+i;b=start+(i+1)%8;A[a,b]=A[b,a]=1
    A[7,8]=A[8,7]=1
    u=np.zeros(n);u[0]=1
    pure=simulate(A,u,steps=300,dt=.1,diffusion=.8,reaction_rate=0)
    reactive=simulate(A,u,steps=300,dt=.1,diffusion=.8,reaction_rate=.15)
    fig,axs=plt.subplots(1,2,figsize=(9,4),layout="constrained")
    for ax,h,title in zip(axs,(pure,reactive),("Diffusion only","Diffusion + logistic reaction")):
        im=ax.imshow(h.T,origin="lower",aspect="auto",vmin=0,vmax=1,extent=(0,30,-.5,n-.5))
        ax.set(title=title,xlabel="Time",ylabel="Node index")
    fig.colorbar(im,ax=axs,label="Node state")
    fig.savefig("diffusion_example.svg");plt.close(fig)
if __name__=="__main__":main()
