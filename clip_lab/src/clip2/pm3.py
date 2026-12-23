"""pass model 3. new: balls into space all round each team-mate and chips from 8 m. the target is picked once, then that same
target is tested against position error and 32 sets of assumptions, so extra targets cannot turn a pass green by luck."""
import numpy as np,itertools
G=9.81;SPD=np.array([8,11,14,17,20.]);DEC=1.2;LUNGE=5.
BASE=(.25,7.5,6.,.8,1.);ALT=list(itertools.product((.15,.35),(6.5,8.5),(5,7),(.6,1.),(1.,0.)))   # last: opponents keep running, or have already checked their run
def rt(d,vm,ac):return np.where(d<vm*vm/2/ac,np.sqrt(2*d/ac),vm/ac+(d-vm*vm/2/ac)/vm)
def arr(X,p,v,A):                                                   # X (...,2), players (n,2) -> (...,n)
    r,vm,ac,re,dr=A;q=p+v*(r+.25)*dr;d=np.linalg.norm(X[...,None,:]-q,axis=-1);d0=np.linalg.norm(X[...,None,:]-p,axis=-1)
    t=r+rt(np.maximum(d-re,0),vm,ac)
    t=np.where(d0<=re+1,np.minimum(t,r+np.maximum(d0-re,0)/LUNGE),t)     # a leg stuck out from where the player is now
    return np.where(d0<=re,0,t)
def ev(b,T,E,Ev,rp,rv,A=BASE):
    """best margin (s) for each target, and how it is played"""
    r,vm,ac,re,_=A;L=np.linalg.norm(T-b,axis=1);tr=arr(T,rp[None],rv[None],(.15,vm,ac,.8,1.))[:,0];u=np.linspace(0,1,40);best=np.full(len(T),-9.);kind=np.array(['ground']*len(T),object)
    X=b+(T-b)[:,None]*u[None,:,None];to=arr(X,E,Ev,A).min(-1);s=L[:,None]*u;use=s>=.8
    for v0 in SPD:
        disc=v0*v0-2*DEC*s;ok=(L>=2.5)&(disc[:,-1]>=9)&(disc[:,-1]<=289);tb=(v0-np.sqrt(np.maximum(disc,0)))/DEC
        m=np.where(use,to-tb,99).min(1);m=np.minimum(m,to[:,-1]-np.maximum(tr,tb[:,-1]));late=tr-tb[:,-1];m=np.where(late>.25,np.minimum(m,.25-late),m);best=np.where(ok&(m>best),m,best)
    if np.linalg.norm(E-b,axis=1).min()>=1.5:
        for a in np.radians([25,35,45,55]):
            v0=np.sqrt(np.maximum(L,.1)*1.12*G/np.sin(2*a));t1=2*v0*np.sin(a)/G;t=t1[:,None]*u;z=v0[:,None]*np.sin(a)*t-G*t*t/2
            ok=(L>=8)&(L<=(20 if a>.9 else 50))&(v0<=27);low=(z<2.3)&(t>.05)
            m=np.where(low,to-t,99).min(1);m=np.minimum(m,to[:,-1]-np.maximum(tr,t1)-.25);late=tr-t1;m=np.where(late>.25,np.minimum(m,.25-late),m)
            w=ok&(m>best)&(best<.1);best=np.where(w,m,best);kind[w]='loft'
    return best,kind
RING=np.array([[0,0]]+[[q*np.cos(a),q*np.sin(a)] for q in(2,4) for a in np.arange(0,2*np.pi,np.pi/8)])
def options(F,i,b,lo,hi,n=24,seed=0,sd=.45,vis=None,need=.3):
    """F: players dict(id,team,p,v). returns per team-mate: s = share of tests passed, m, kind, target, into ('feet','run','space')"""
    R=np.random.default_rng(seed);me=next(q for q in F if q['id']==i);b=np.asarray(b,float);O=[q for q in F if q['team']!=me['team']];out={}
    if not O:return out
    E=np.array([q['p'] for q in O]);Ev=np.array([q['v'] for q in O])
    for q in F:
        if q['team']!=me['team'] or q['id']==i:continue
        p,v=q['p'],q['v'];T=np.clip(np.r_[[p,p+v*.5,p+v*1.,p+v*1.5],p+v*.5+RING[1:]],lo,hi);m,kd=ev(b,T,E,Ev,p,v);m=np.where(vis(T),m,-9.) if vis else m;into=['feet','run','run','run']+['space']*(len(T)-4)
        # feet if that is safe; otherwise the safest spot close by, less a small charge for distance from the player and for space over feet
        c=0 if m[0]>=need else int((m-.05*np.minimum(np.linalg.norm(T-p,axis=1),np.linalg.norm(T-p-v*.5,axis=1))-.1*(np.arange(len(T))>3)).argmax())
        t=T[c:c+1];g=.1 if c>3 else 0;er=.03*np.linalg.norm(t[0]-b)   # aiming error, 3% of the length
        J=[ev(b+R.normal(0,.15,2),t+R.normal(0,er,2),E+R.normal(0,sd,E.shape),Ev,p+R.normal(0,sd,2),v)[0][0]>g for _ in range(n)];A=[ev(b,t,E,Ev,p,v,a)[0][0]>g for a in ALT]
        out[q['id']]=dict(s=float(min(np.mean(J),np.mean(A))),m=float(m[c]),kind=str(kd[c]),into=into[c],target=t[0].tolist(),L=float(np.linalg.norm(p-b)),p=p.tolist())
    return out
