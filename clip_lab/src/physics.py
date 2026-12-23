import json,numpy as np
from scipy.optimize import least_squares
from geom import *
R=.11; KD=.5*1.2*.25*np.pi*R*R/.43   # drag 1/m (Cd .25, size-5 ball)
def roll(q,t):  # x0,y0,vx,vy,decel
    v=np.hypot(q[2],q[3])+1e-9; tt=np.minimum(t,v/max(q[4],1e-6)); s=(tt-.5*q[4]*tt**2/v)[:,None]
    return np.c_[q[:2]+s*q[2:4],np.full(len(t),R)]
def fly(q,t,n=8):
    p=np.array(q[:3],float);v=np.array(q[3:6],float);o=[];tc=0
    for T in t:
        h=(T-tc)/n
        if h>0:
            for _ in range(n):
                a=np.array([0,0,-9.81])-KD*np.linalg.norm(v)*v; p=p+v*h+.5*a*h*h; v=v+a*h
                if p[2]<R and v[2]<0: p[2]=R; v=np.array([v[0]*.8,v[1]*.8,-v[2]*.6])
        o.append(p.copy());tc=T
    return np.array(o)
def fit(K,U,sig=1.0,z0=None):
    """K frames, U pixels. returns both hypotheses with speed at start, 95% interval, rms px"""
    K=np.asarray(K);U=np.asarray(U,float);m=~isdup(K);K=K[m];U=U[m];t=tsec(K)-tsec(K[0]); Gd=np.array([ground(u,k,R)[0] for u,k in zip(U,K)])
    P=lambda X:np.array([px(x,k)[0] for x,k in zip(X,K)])
    v0=(Gd[-1]-Gd[0])/max(t[-1],1e-3); out={}
    pr=lambda q:(P(roll(q,t))-U).ravel()/sig
    s=least_squares(lambda q:np.r_[pr(q),(q[4]-1.)/1.5],np.r_[Gd[0],v0,1.],loss='soft_l1',bounds=([-60,-20,-45,-45,0],[60,120,45,45,8]))
    out['roll']=(s,lambda q:np.hypot(q[2],q[3]),pr)
    best=None
    for vz in(1,4,8):
        for z in ([z0] if z0 is not None else [.11,1.]):
            pf=lambda q:(P(fly(q,t))-U).ravel()/sig
            zc,zs=(z0,.12) if z0 is not None else (.4,.5)
            try:s=least_squares(lambda q:np.r_[pf(q),(q[2]-zc)/zs,(np.linalg.norm(q[3:6])-15)/20],np.r_[Gd[0],z,v0*.8,vz],loss='soft_l1',bounds=([-60,-20,.1,-45,-45,-15],[60,120,2.6,45,45,25]),max_nfev=60)
            except Exception: continue
            if best is None or s.cost<best.cost: best=s
    out['fly']=(best,lambda q:np.linalg.norm(q[3:6]),pf); r={}
    for n,(s,f,g) in out.items():
        J=s.jac; cov=np.linalg.pinv(J.T@J); e=g(s.x); rms=float(np.sqrt(np.mean((e*sig)**2))); infl=max(1,rms/sig)
        S=[f(np.random.default_rng(i).multivariate_normal(s.x,cov*infl**2)) for i in range(200)]
        r[n]=dict(q=s.x.tolist(),v=float(f(s.x)),lo=float(np.percentile(S,2.5)),hi=float(np.percentile(S,97.5)),rms=rms,bic=2*s.cost+len(s.x)*np.log(2*len(K)))
    r['pick']=min(('roll','fly'),key=lambda n:r[n]['bic']); return r
if __name__=='__main__':
    # synthetic check: known truth through the real camera, 1 px noise
    TT=lambda r:tsec(np.array(r))-tsec(r[0])
    rg=np.random.default_rng(0)
    for name,K,X,true in(('ground pass 14 m/s',range(180,200),roll([-28,24,-8,11.5,1.5],TT(range(180,200))),14.),
      ('ground 25 m/s',range(385,397),roll([-2,16,3,-24.8,1.5],TT(range(385,397))),25.),
      ('chip',range(300,327),fly([-14,20,.11,12,3,5],TT(range(300,327))),np.sqrt(178)),('driven shot',range(385,400),fly([-2,16,.2,4,-24,3],TT(range(385,400))),np.sqrt(601))):
        U=np.array([px(x,k)[0] for x,k in zip(X,K)])+rg.normal(0,1,(len(X),2)); r=fit(list(K),U); 
        print(name,'true %.1f'%true,'pick',r['pick'],{n:(round(r[n]['v'],1),round(r[n]['lo'],1),round(r[n]['hi'],1),round(r[n]['rms'],2),round(r[n]['bic'],1)) for n in('roll','fly')})
