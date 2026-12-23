import re
s=open('solve2.py').read();exec(s[:s.index('# anchor: carry')])   # loads data + rots/warp helpers
import calibdata as cd
from match2 import KF as _
q0=np.array([json.load(open('g1/cam_kf.json'))['cam'][str(k)] for k in KF]);nC=len(cd.K)
def ridge(k,a,b,n=14,w=9):
    im=cv2.GaussianBlur(cv2.cvtColor(cv2.imread(f'g1/frames/{k:05d}.jpg'),6),(0,0),1.2).astype(np.float32);a,b=np.array(a,float),np.array(b,float)
    d=(b-a)/np.linalg.norm(b-a);N=np.array([-d[1],d[0]]);o=np.arange(-w,w+.1,.5);P=[]
    for t in np.linspace(.03,.97,n):
        # average along the line for grass noise
        pr=np.mean([cv2.remap(im,*(np.float32((a+(b-a)*t+d*g)[None]+o[:,None]*N).T[:,None]),cv2.INTER_LINEAR)[0] for g in range(-12,13,3)],0)
        pr=pr-np.median(pr);j=int(pr.argmax())
        if pr[j]>7 and 1<j<len(o)-2:P.append(a+(b-a)*t+o[j]*N)
    P=np.array(P)
    if len(P)<4:return P
    r=(P-a)@N;c=np.polyfit((P-a)@d,r,1);e=abs(r-np.polyval(c,(P-a)@d));return P[e<2.5]
LN={300:((0,655),(400,370)),396:((73,673),(560,300)),432:((847,620),(1275,407)),456:((340,710),(1000,330)),504:((134,716),(824,244)),546:((270,716),(970,265)),576:((1155,672),(1275,609))}
GO={432:[(201,172),(331,176)],618:[None,(185,62)]}
HP={k:ridge(k,*v) for k,v in LN.items()};print({k:len(v) for k,v in HP.items()})
def P1(X,C,q,k):return proj(np.atleast_2d(np.array(X,float)),C,*q[:3],q[3]*1000,k)[0]
def grd(u,C,q,k):
    d=und(np.atleast_2d(u).astype(float),np.full(len(np.atleast_2d(u)),q[3]*1000),k)@rot(*q[:3]);return C+d*(-C[2]/d[:,2:])
test=[int(a) for a in sys.argv[1:]]            # halfway-line frames held out of the fit
def lres(k,C,q,kk):
    g=grd(HP[k],C,q[ix[k]],kk);g=g*[0,1,0];return P1(g,C,q[ix[k]],kk)-HP[k]
def unpack(x):return x[:3],x[3],x[4],x[5],x[6:6+4*nC].reshape(nC,4),x[6+4*nC:].reshape(n,4)
def res(x):
    global kk
    C,kk,Lh,W,c4,q=unpack(x);out=[np.clip(warp(q,I,J,M[:,:2])-M[:,2:],-200,200).ravel()*.35]
    v=np.r_[C,kk,Lh,W,c4.ravel()];out.append(cd.res(v)*1.0)
    for k in HP:
        if k not in test:out.append(lres(k,C,q,kk).ravel())
    T=np.array([[-Lh,W/2-3.72,2.5],[-Lh,W/2+3.72,2.5]])
    for k,g in GO.items():
        p=P1(T,C,q[ix[k]],kk)
        for a,b in zip(p,g):
            if b is not None:out.append((a-b))
    out.append((c4[-1]-q[ix[i0]]-off)*[3000,3000,3000,300])
    return np.concatenate(out)
c0=V[6:].reshape(nC,4);off=c0[-1]-q0[ix[i0]]
x0=np.r_[V[:6],c0.ravel(),q0.ravel()]
# sparsity
base=res(x0);m=len(base);nM=2*len(M);S=lil_matrix((m,len(x0)),dtype=int);S[nM:,:]=1;S[:nM,3]=1;r_=np.arange(len(M));b=6+4*nC
for c in range(4):
    for o in(0,1):S[2*r_+o,b+4*I+c]=1;S[2*r_+o,b+4*J+c]=1
S[nM:,b:]=0;row=nM+len(cd.res(V))
for k in HP:
    if k not in test:S[row:row+2*len(HP[k]),b+4*ix[k]:b+4*ix[k]+4]=1;row+=2*len(HP[k])
for k,g in GO.items():
    z=2*sum(a is not None for a in g);S[row:row+z,b+4*ix[k]:b+4*ix[k]+4]=1;row+=z
S[row:,b+4*ix[i0]:b+4*ix[i0]+4]=1
s=least_squares(res,x0,jac_sparsity=S,loss='soft_l1',f_scale=1.5,x_scale=np.r_[1,1,1,.05,1,1,np.tile([.01,.01,.01,.1],nC+n)],max_nfev=60)
C,kk,Lh,W,c4,q=unpack(s.x);e=np.hypot(*(warp(q,I,J,M[:,:2])-M[:,2:]).T)
print('C',C.round(2),'k %.3f pitch %.1f x %.1f'%(kk,2*Lh,W),'| match median %.2f px 90%% %.2f'%(np.median(e),np.percentile(e,90)),'nfev',s.nfev)
o=cd.res(np.r_[C,kk,Lh,W,c4.ravel()],True);print('stills rms',{k:round(float(np.sqrt((v**2).sum(1).mean())),1) for k,v in o.items()})
for k in HP:
    g=grd(HP[k],C,q[ix[k]],kk);print(('HELD OUT ' if k in test else '')+f'{k}: halfway line off by {np.sqrt((lres(k,C,q,kk)**2).sum(1)).mean():.1f} px, {np.abs(g[:,0]).mean():.2f} m (max {np.abs(g[:,0]).max():.2f})')
if not test:json.dump(dict(C=C.tolist(),k=float(kk),Lh=float(Lh),W=float(W),cam={k:q[i].tolist() for i,k in enumerate(KF)}),open('g1/cam_kf2.json','w'))
