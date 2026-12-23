import numpy as np,cv2,json,time,sys
from scipy.optimize import least_squares
from concurrent.futures import ProcessPoolExecutor
from cam0 import proj
from lines import *
B=(__import__('os').environ.get('CLIP_LAB_DIR','.')+'/')
S=pitch_lines(); X=np.vstack([s for _,s in S]); LB=np.concatenate([[i]*len(s) for i,(_,s) in enumerate(S)])
cb=np.linspace(-3.66,3.66,30); BAR=np.c_[cb,0*cb,0*cb+2.44]
X=np.vstack([X,BAR]); LB=np.r_[LB,[len(S)]*30]
def dt(k):
    im=cv2.imread(B+f'frames/{k:05d}.jpg'); m=line_mask(im); return cv2.distanceTransform(1-m,cv2.DIST_L2,5),m
def samp(D,P):
    return cv2.remap(D,P[:,0].astype(np.float32)[None],P[:,1].astype(np.float32)[None],cv2.INTER_LINEAR,borderValue=0)[0]
def vis(P,z):
    ok=(z>1)&(P[:,0]>3)&(P[:,0]<1276)&(P[:,1]>3)&(P[:,1]<716)
    ok[ok]=OV[P[ok,1].astype(int),P[ok,0].astype(int)]>0
    return ok
def weights(P):
    # equalise by image length rather than world length
    d=np.r_[np.hypot(*(P[1:]-P[:-1]).T),1]; return np.sqrt(np.clip(d,.05,12))
def fit(D,v,C,kk,caps=(40,12,5)):
    v=np.array(v,float)
    for cap in caps:
        P,z=proj(X,C,*v[:3],v[3]*1000,kk); ok=vis(P,z); idx=np.where(ok)[0]; w=weights(P)[idx]
        f=lambda q:(np.minimum(samp(D,proj(X[idx],C,*q[:3],q[3]*1000,kk)[0]),cap)*w)
        s=least_squares(f,v,x_scale=[.01,.01,.01,.05],loss='soft_l1',f_scale=2,diff_step=1e-5,max_nfev=40); v=s.x
    P,z=proj(X,C,*v[:3],v[3]*1000,kk); ok=vis(P,z); d=samp(D,P[ok])
    return v,float(np.median(d[d<8])) if (d<8).any() else 99,float((d<3).mean())
def flow(a,b):
    p=cv2.goodFeaturesToTrack(a,600,.005,9)
    q,st,_=cv2.calcOpticalFlowPyrLK(a,b,p,None,winSize=(31,31),maxLevel=5)
    ok=st[:,0]>0; H,inl=cv2.findHomography(p[ok],q[ok],cv2.RANSAC,3); return H
def predict(H,v,C,kk):
    g=np.array([(x,y) for x in(150,500,800,1130) for y in(180,360,560)],float)
    # rays from old camera -> moved pixels -> new angles
    from cam0 import rot
    R=rot(*v[:3]); ray=np.c_[(g-[640,360])/(v[3]*1000),np.ones(len(g))]; # undistort
    for _ in range(4):
        u=(g-[640,360])/(v[3]*1000); xy=ray[:,:2]; ray[:,:2]=u/(1+kk*(xy**2).sum(1,keepdims=True))
    W=C+(ray@R)*60; t=cv2.perspectiveTransform(g[None],H)[0]
    s=least_squares(lambda q:np.clip(proj(W,C,*q[:3],q[3]*1000,kk)[0]-t,-60,60).ravel(),v,x_scale=[.01,.01,.01,.05],loss='soft_l1'); return s.x
