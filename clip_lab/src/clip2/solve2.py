import numpy as np,json,sys,cv2
sys.path.insert(0,(__import__('os').environ.get('CLIP_LAB_DIR','.')+'/work'))
from cam0 import rot,proj
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
V=np.array(json.load(open('calib2_v2.json'))['v']);C=V[:3];kk,Lh,W=V[3:6]
R=json.load(open('g1/pairs.json'));KF=sorted({r[0] for r in R}|{r[1] for r in R});ix={k:i for i,k in enumerate(KF)};n=len(KF)
a=cv2.imread('cal/332.jpg').astype(int);d={k:np.abs(cv2.imread(f'g1/frames/{k:05d}.jpg').astype(int)-a).mean() for k in range(655,666)};K0=min(d,key=d.get);print('calibration frame =',K0,round(d[K0],2))
I=np.concatenate([[ix[r[0]]]*len(r[2]) for r in R]);J=np.concatenate([[ix[r[1]]]*len(r[2]) for r in R]);M=np.vstack([r[2] for r in R]);print(len(M),'matches')
def rots(q):
    p,t,r=q[:,0],q[:,1],q[:,2];O=np.zeros_like(p);o=O+1
    def m(*e):return np.stack(e,-1).reshape(-1,3,3)
    Z=lambda x:m(np.cos(x),-np.sin(x),O,np.sin(x),np.cos(x),O,O,O,o)
    X=m(o,O,O,O,np.cos(t),-np.sin(t),O,np.sin(t),np.cos(t));B=np.array([[1,0,0],[0,0,-1],[0,1,0]],float)
    return Z(r)@X@B@Z(p)
assert np.allclose(rots(V[6:9][None])[0],rot(*V[6:9]))
def und(u,f,k):
    u=(u-[640,360])/f[:,None];x=u.copy()
    for _ in range(4):x=u/(1+k*(x**2).sum(1,keepdims=True))
    return np.c_[x,np.ones(len(x))]
def warp(q,i,j,u):
    Q=rots(q);f=q[:,3]*1000;d=np.einsum('nij,nj->ni',Q[j],np.einsum('nji,nj->ni',Q[i],und(u,f[i],kk)));x=d[:,:2]/np.maximum(d[:,2:],.05)
    return x*(1+kk*(x**2).sum(1,keepdims=True))*f[j][:,None]+[640,360]
i0=min(KF,key=lambda k:abs(k-K0));A=V[18:22]
T=np.array([[-Lh,W/2-3.72,0],[-Lh,W/2-3.72,2.5],[-Lh,W/2+3.72,2.5],[-Lh,W/2+3.72,0]])
def res(x):
    q=x.reshape(n,4);e=(warp(q,I,J,M[:,:2])-M[:,2:]);e=np.clip(e,-200,200).ravel();return np.r_[e,(q[ix[i0]]-A0)*[3000,3000,3000,300]]
# anchor: carry calibration frame to nearest key frame by a direct match
from match2 import feat,pair
r=pair((feat(K0),feat(i0)));m=np.array(r[2]);Q0=np.array([A,A])
s=least_squares(lambda v:(warp(np.array([A,v]),np.zeros(len(m),int),np.ones(len(m),int),m[:,:2])-m[:,2:]).ravel(),A,loss='soft_l1',x_scale=[.01,.01,.01,.1]);A0=s.x
# initial: chain outward
q=np.zeros((n,4));q[ix[i0]]=A0
adj={(r[0],r[1]):np.array(r[2]) for r in R if r[1]-r[0]==6}
def step(v,m,inv):
    m=m[:,[2,3,0,1]] if inv else m;z=np.zeros(len(m),int)
    return least_squares(lambda w:np.clip(warp(np.array([v,w]),z,z+1,m[:,:2])-m[:,2:],-300,300).ravel(),v,loss='soft_l1',x_scale=[.01,.01,.01,.1],max_nfev=60).x
for i in range(ix[i0],0,-1):q[i-1]=step(q[i],adj[KF[i-1],KF[i]],True)
for i in range(ix[i0],n-1):q[i+1]=step(q[i],adj[KF[i],KF[i+1]],False)
S=lil_matrix((2*len(M)+4,4*n),dtype=int);r_=np.arange(len(M))
for c in range(4):
    for o in(0,1):S[2*r_+o,4*I+c]=1;S[2*r_+o,4*J+c]=1
S[2*len(M):,4*ix[i0]:4*ix[i0]+4]=1
s=least_squares(res,q.ravel(),jac_sparsity=S,loss='soft_l1',f_scale=1.5,x_scale=np.tile([.01,.01,.01,.1],n),max_nfev=40);q=s.x.reshape(n,4)
e=np.hypot(*(warp(q,I,J,M[:,:2])-M[:,2:]).T);print('median match error %.2f px, 90%% %.2f'%(np.median(e),np.percentile(e,90)))
json.dump(dict(C=C.tolist(),k=kk,Lh=Lh,W=W,cam={k:q[i].tolist() for i,k in enumerate(KF)}),open('g1/cam_kf.json','w'))
def draw(k):
    im=cv2.imread(f'g1/frames/{k:05d}.jpg');v=q[ix[k]]
    def pl(X,c):
        P,z=proj(np.array(X,float),C,*v[:3],v[3]*1000,kk)
        for a,b,z1,z2 in zip(P[:-1],P[1:],z[:-1],z[1:]):
            if min(z1,z2)>2 and np.abs(np.r_[a,b]).max()<4000:cv2.line(im,tuple(int(t) for t in a),tuple(int(t) for t in b),c,1,cv2.LINE_AA)
    t=np.linspace(0,1,60);seg=lambda a,b:[np.array(a)+(np.array(b)-a)*u for u in t]
    pl(seg([0,0,0],[0,W,0]),(0,0,255));pl(seg([-Lh,0,0],[Lh,0,0]),(0,0,255));pl(seg([-Lh,0,0],[-Lh,W,0]),(0,0,255));pl(seg([-Lh,W,0],[Lh,W,0]),(0,0,255))
    g=np.linspace(0,2*np.pi,90);pl(np.c_[9.15*np.cos(g),W/2+9.15*np.sin(g),0*g],(0,0,255));pl(T,(255,0,255))
    b=-Lh+16.5;pl([[-Lh,W/2-20.16,0],[b,W/2-20.16,0],[b,W/2+20.16,0],[-Lh,W/2+20.16,0]],(255,0,0))
    cv2.putText(im,str(k),(10,45),0,1.4,(0,255,255),4);return im
f=[draw(k) for k in(300,396,432,456,504,546,576,618)];cv2.imwrite('g1/camcheck.jpg',np.vstack([np.hstack(f[i:i+2]) for i in(0,2,4,6)]))
