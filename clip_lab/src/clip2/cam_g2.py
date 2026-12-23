"""camera for every 2nd frame of goal 2: fixed camera centre, match each frame to already solved ones, solve pan/tilt/roll/zoom only"""
import cv2,json,numpy as np,sys
from scipy.optimize import least_squares
sys.path.insert(0,(__import__('os').environ.get('CLIP_LAB_DIR','.')+'/work'));from cam0 import rot
cv2.setNumThreads(1);G=(__import__('os').environ.get('CLIP_LAB_DIR','.')+'/clip2/g2/');J=json.load(open('g2_cal.json'));kk=J['k']
sf=cv2.SIFT_create(1500,contrastThreshold=.015);bf=cv2.BFMatcher();KP={}
def kp(k):
    if k not in KP:
        g=cv2.imread(G+f'frames/{k:05d}.jpg',0);m=np.full(g.shape,255,np.uint8);m[655:,40:210]=0;a,d=sf.detectAndCompute(g,m);KP[k]=np.float32([q.pt for q in a]),d
    return KP[k]
def rays(u,v):
    u=(u-[640,360])/(v[3]*1000);x=u.copy()
    for _ in range(8):x=u/(1+kk*(x**2).sum(1,keepdims=True))
    return np.c_[x,np.ones(len(x))]@rot(*v[:3])
def pr(d,v):
    q=d@rot(*v[:3]).T;x=q[:,:2]/q[:,2:];return x*(1+kk*(x**2).sum(1,keepdims=True))*v[3]*1000+[640,360]
def pairs(k,r):
    (P,D),(p,d)=kp(k),kp(r);M=[a for a,b in bf.knnMatch(D,d,k=2) if a.distance<.72*b.distance]
    if len(M)<12:return None
    A,B=P[[a.queryIdx for a in M]],p[[a.trainIdx for a in M]];H,i=cv2.findHomography(B,A,cv2.RANSAC,3);i=i.ravel()>0 if H is not None else np.zeros(len(A),bool)
    return (A[i],B[i]) if i.sum()>=12 else None
def solve(k,refs,V,v0):
    U,R=[],[]
    for r in refs:
        z=pairs(k,r)
        if z:U.append(z[0]);R.append(rays(z[1].astype(float),V[r]))
    if not U:return None
    U,R=np.vstack(U),np.vstack(R);s=least_squares(lambda v:(pr(R,v)-U).ravel(),v0,loss='soft_l1',f_scale=1.5,x_scale=[.05,.05,.02,.2]);e=np.hypot(*(pr(R,s.x)-U).T);return s.x,len(U),float(np.median(e))
if __name__=='__main__':
    V={130:np.array(J['cam']['g130']),256:np.array(J['cam']['g256'])};out={}
    # does carrying from one solved frame to the other agree?
    for seq in(range(132,258,2),):
        T={130:V[130]};L=[130]
        for k in seq:
            z=solve(k,L[-1:]+([L[-6]] if len(L)>6 else []),T,T[L[-1]])
            if z is None:print('lost',k);continue
            T[k]=z[0];L.append(k)
        d=T[256]-V[256];print('carry 130->256: pan %.4f tilt %.4f roll %.4f rad, zoom %.1f%%'%(*d[:3],100*d[3]/V[256][3]));n=len(L)
        for i,k in enumerate(L):V[k]=T[k]-d*i/(n-1)
    L=[130]
    for k in range(128,60,-2):
        z=solve(k,L[-1:]+([L[-6]] if len(L)>6 else []),V,V[L[-1]])
        if z is None:print('lost',k);continue
        V[k]=z[0];L.append(k)
    L=[256]
    for k in range(258,440,2):
        z=solve(k,L[-1:]+([L[-6]] if len(L)>6 else [])+([256] if k<330 else []),V,V[L[-1]])
        if z is None:print('lost',k);continue
        V[k]=z[0];L.append(k);out[k]=z[2]
    print('match error median',np.median(list(out.values())),'max',max(out.values()))
    json.dump(dict(C=J['C'],k=kk,Lh=J['Lh'],W=J['W'],cam={int(k):v.tolist() for k,v in sorted(V.items())}),open(G+'cam.json','w'));print(len(V),'frames')
