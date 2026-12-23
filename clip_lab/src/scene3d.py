"""export the key moment to a neutral 3D scene: joints lifted on to a vertical plane facing the camera, true 25 fps clock.
depth inside each body is NOT measured; joints predicted below ground are put on the ground"""
import json,sys
from physics import *
from stitch import smooth,dom
from poseuse import poses,T
from scipy.signal import savgol_filter
A,Z=int(sys.argv[1]),int(sys.argv[2]); KS=[k for k in range(A,Z) if not isdup(k)]; tt=tsec(np.array(KS))
D={p['k']:p for p in json.load(open('ball_0.json'))}
def lift(xy,g,k):
    n=C[:2]-g; n/=np.linalg.norm(n); d=rays(xy,k); s=((g-C[:2])@n)/(d[:,:2]@n); X=C+d*s[:,None]; low=X[:,2]<.06; X[low]=C+d[low]*((.06-C[2])/d[low,2])[:,None]; return X
PS={k:poses(k) for k in KS}; out=[]
for t in T:
    F,P,S=smooth(t); d=dom(t); 
    if d in(None,'yellow') or abs(np.median(P[:,0]))>34.6: continue
    pos=dict(zip(F.tolist(),P)); J=np.full((len(KS),17,3),np.nan); G=np.full((len(KS),2),np.nan)
    for i,k in enumerate(KS):
        if k not in pos: continue
        G[i]=pos[k]; q=PS[k].get(t['id'])
        if q is None: continue
        xy,c=q; g=pos[k].copy(); hip=xy[11:13].mean(0); b=t['b'][t['f'].index(k)] if k in t['f'] else None
        stand=np.linalg.norm(px([[*g,1.75]],k)[0]-px([[*g,0]],k)[0]); 
        if d=='red' and (xy[:,1].max()-xy[:,1].min())<.8*stand: g=ground(hip,k,.35)[0]
        X=lift(xy,g,k); lo=np.nanmin(X[15:17,2]); X[:,2]-=np.clip(lo-.08,0,.35) if d!='red' or lo>.1 else 0; X[c<.2]=np.nan; J[i]=X
    ok=np.isfinite(J[:,:,0]).mean(1)>.6; m=None
    if ok.sum()>=5:
        # keep joints relative to ground point; interpolate short gaps, smooth 5 real frames
        rel=J-np.c_[G,np.zeros(len(G))][:,None]; m=np.zeros_like(rel); have=np.zeros(len(KS),bool); idx=np.flatnonzero(ok)
        for i in range(len(KS)): have[i]=np.abs(idx-i).min()<=3
        for j in range(17):
            for a in range(3):
                v=rel[:,j,a]; f=np.isfinite(v)&ok
                if f.sum()<4: f=None; m[:,j,a]=np.nan; continue
                m[:,j,a]=savgol_filter(np.interp(tt,tt[f],v[f]),5,1)
        hd=np.nanmean(m[:,:5],1); sh=m[:,5:7].mean(1); hd=np.where(np.isfinite(hd),hd,sh+(sh-m[:,11:13].mean(1))*.45); m[:,0]=hd; m[:,1:5]=hd[:,None]
        m=m+np.c_[G,np.zeros(len(G))][:,None]
    out.append(dict(id=t['id'],kit=d,g=[None if np.isnan(g[0]) else g.round(3).tolist() for g in G],j=[None if m is None or not have[i] or np.isnan(m[i]).any() else m[i].round(3).tolist() for i in range(len(KS))]))
# ball: rolling until the block, rebound flight, second shot flight
rb=json.load(open('rebound.json'))['q']; s2=np.array([-4.49,8.14,.28,-.83,-17.89,1.72]); ball=[]
gb={k:ground(D[k]['u'],k,R)[0] for k in D}; kk=np.array(sorted(gb)); tk=tsec(kk); gx=np.array([gb[k] for k in kk]); w=kk<392
for k in KS:
    t=tsec(k)
    if k<=392: b=[np.interp(t,tk[w],gx[w,0]),np.interp(t,tk[w],gx[w,1]),R]
    elif k<394: w0=np.array([np.interp(tsec(390),tk,gx[:,0]),np.interp(tsec(390),tk,gx[:,1]),R]);f=(t-tsec(390))/(tsec(394)-tsec(390)); b=w0*(1-f)+np.array(rb[:3])*f
    elif k<412: b=fly(rb,[t-tsec(394)])[0]
    else: b=fly(s2,[t-tsec(412)])[0]
    ball.append(np.round(b,3).tolist())
json.dump(dict(k=KS,t=tt.tolist(),players=out,ball=ball,cam=[CAM[k] for k in KS],C=C.tolist()),open('r3d/scene.json','w')); print(len(KS),'frames',len(out),'players;',{p['id']:(p['kit'],sum(x is not None for x in p['j'])) for p in out})
