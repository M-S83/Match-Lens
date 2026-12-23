# optimal split of a ball stretch into free-motion pieces: dynamic programming over physics fits
import json,sys,numpy as np
from physics import *
P=json.load(open('ball_0.json')); D={p['k']:p for p in P}
def quick(K,U):
    # rolling fit only on the ground plane, robust; cost in px^2
    from scipy.optimize import least_squares
    t=tsec(K)-tsec(K[0]);Gd=np.array([ground(u,k,R)[0] for u,k in zip(U,K)]);v0=(Gd[-1]-Gd[0])/max(t[-1],1e-3)
    f=lambda q:np.r_[(np.array([px(x,k)[0] for x,k in zip(roll(q,t),K)])-U).ravel()/1.2,(q[4]-1)/1.5]
    s=least_squares(f,np.r_[Gd[0],v0,1.],loss='soft_l1',bounds=([-60,-20,-45,-45,0],[60,120,45,45,8]),max_nfev=15)
    return 2*s.cost,s.x
def split(a,b,pen=22,minn=4):
    K=np.array([k for k in range(a,b+1) if k in D and not isdup(k) and D[k]['s']>.3]);U=np.array([D[k]['u'] for k in K]);n=len(K)
    best=[0]+[1e9]*n;prev=[0]*(n+1);Q={}
    for j in range(minn,n+1):
        for i in range(max(0,j-34),j-minn+1):
            if best[i]>=1e9: continue
            c,q=quick(K[i:j],U[i:j]);Q[i,j]=(c,q)
            if best[i]+c+pen<best[j]: best[j]=best[i]+c+pen;prev[j]=i
    o=[];j=n
    while j>0: i=prev[j];c,q=Q[i,j];o.append((int(K[i]),int(K[j-1]),round(float(c),1),round(float(np.hypot(q[2],q[3])),1)));j=i
    return o[::-1]
if __name__=='__main__':
    for r in sys.argv[1:]: a,b=map(int,r.split('-'));print(r,split(a,b))
