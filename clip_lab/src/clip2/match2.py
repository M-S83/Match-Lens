import cv2,numpy as np,json,sys
from concurrent.futures import ProcessPoolExecutor
G='g1/frames/%05d.jpg';KF=list(range(270,700,6))
def feat(k):
    cv2.setNumThreads(1);im=cv2.imread(G%k);g=cv2.cvtColor(im,6);h=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
    m=np.full(g.shape,255,np.uint8);m[655:705,45:210]=0
    y=((h[...,0]>20)&(h[...,0]<33)&(h[...,1]>170)&(h[...,2]>150)).astype(np.uint8) # yellow shirts out
    m[cv2.dilate(y,np.ones((41,25)))>0]=0
    s=cv2.SIFT_create(2500,contrastThreshold=.015);p,d=s.detectAndCompute(g,m)
    return k,np.float32([a.pt for a in p]),(d/ (np.linalg.norm(d,axis=1,keepdims=True)+1e-9)).astype(np.float32)
def pair(a):
    (i,p,d),(j,q,e)=a;cv2.setNumThreads(1)
    M=d@e.T;o=np.argsort(-M,1)[:,:2];r=np.arange(len(p));ok=(np.arccos(np.clip(M[r,o[:,0]],-1,1))<.8*np.arccos(np.clip(M[r,o[:,1]],-1,1)))&(np.argmax(M,0)[o[:,0]]==r)
    A,B=p[ok],q[o[ok,0]]
    if len(A)<15:return i,j,[],0
    H,s=cv2.findHomography(A,B,cv2.USAC_MAGSAC,3.5);s=s[:,0]>0
    n=int(s.sum());A,B=A[s],B[s]
    # spread: at most 3 per 160px cell
    c={};keep=[]
    for t in range(len(A)):
        z=tuple((A[t]//160).astype(int));c[z]=c.get(z,0)+1
        if c[z]<=3:keep.append(t)
    return i,j,np.c_[A[keep],B[keep]].round(2).tolist(),n
if __name__=='__main__':
    with ProcessPoolExecutor(2) as ex:
        F=list(ex.map(feat,KF));P=[(F[i],F[i+s]) for s in(1,2,4,8,16) for i in range(len(F)-s)]
        R=list(ex.map(pair,P,chunksize=8))
    R=[r for r in R if r[3]>=25];json.dump(R,open('g1/pairs.json','w'))
    for s in(1,2,4,8,16):
        n=[r[3] for r in R if r[1]-r[0]==6*s];print('gap',6*s,'pairs',len(n),'min/med inliers',min(n,default=0),np.median(n) if n else 0)
    have={r[0] for r in R if r[1]-r[0]==6};print('missing links',[k for k in KF[:-1] if k not in have])
