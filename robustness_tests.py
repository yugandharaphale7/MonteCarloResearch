"""Seed robustness tests for the GBM study (needs numpy only)."""
import numpy as np
def ui(s,n):
    x=np.full(n,100.)
    for t in range(252):x*=np.exp((.08-.5*s*s)/252+s*np.sqrt(1/252)*np.random.standard_normal(n))
    return x.std(ddof=1)/x.mean()
sig=np.linspace(.02,.6,30)
def run(seed,f):
    np.random.seed(seed);return f()
m=[run(i,lambda:np.polyfit(sig,[ui(s,500) for s in sig],1)[0]) for i in range(100)]
print("slope mean %.4f sd %.4f"%(np.mean(m),np.std(m,ddof=1)),"95%%: [%.4f, %.4f]"%tuple(np.percentile(m,[2.5,97.5])))
u=[run(i,lambda:ui(.2,5000)) for i in range(50)]
print("n=5000, 50 seeds, sigma=.2: mean UI %.4f sd %.4f"%(np.mean(u),np.std(u,ddof=1)))
v=[run(i,lambda:ui(.2,200)) for i in range(50)]
print("n=200, 50 seeds, sigma=.2: mean UI %.4f"%np.mean(v))