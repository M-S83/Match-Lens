from camtrack import *
from cam0 import rot
import camtrack as ct
J=json.load(open('cam0.json'));C=np.array(J['C']);kk=J['k'];cam={int(k):v for k,v in json.load(open('cam.json')).items()}
names=[n for n,_ in S]+['bar']
def ground(uv,v,z=0):
    u=(np.atleast_2d(uv)-[640,360])/(v[3]*1000); xy=u.copy()
    for _ in range(8): xy=u/(1+kk*(xy**2).sum(1,keepdims=True))
    d=np.c_[xy,np.ones(len(xy))]@rot(*v[:3]); return C+d*((z-C[2])/d[:,2:3])
FX,FL=ct.X.copy(),ct.LB.copy()
for hide,frames in((['six_near','sixL_near','sixR_near'],[385,390,400,500,900]),(['circle'],[60,120,200,300]),(['arc_near'],[60,200,330,390,900]),(['box_near','boxL_near'],[60,200,300])):
    ids=[i for i,n in enumerate(names) if n in hide]
    keep=~np.isin(FL,ids); em=[];wm=[]
    for k in frames:
        D,_=dt(k); ct.X=FX[keep]; v,_,_=fit(D,cam[k][:4],C,kk,(25,6)); ct.X=FX
        H=FX[~keep]; P,z=proj(H,C,*v[:3],v[3]*1000,kk); ok=vis(P,z); d=samp(D,P[ok]); near=d<12
        em+=list(d[near]); mpp=np.linalg.norm(ground(P[ok][near]+[0,1],v)-ground(P[ok][near],v),axis=1); wm+=list(d[near]*mpp)
    print(hide,frames,'px median/90%%: %.2f/%.2f  metres (worst direction) median/90%%: %.2f/%.2f n=%d'%(np.median(em),np.percentile(em,90),np.median(wm),np.percentile(wm,90),len(em)))
v=np.array([cam[k][:4] for k in range(1399)]); a=v[600:1200]; j=np.diff(a,n=2,axis=0); print('jitter px (std 2nd diff): pan %.2f tilt %.2f'%(np.std(j[:,0])*2250/2.45,np.std(j[:,1])*2250/2.45))
out=[]
for k in(50,303,390,1348):
    im=cv2.imread(B+f'frames/{k:05d}.jpg'); P,z=proj(X,C,*cam[k][:3],cam[k][3]*1000,kk)
    for (x,y),zz in zip(P,z):
        if zz>1 and 0<x<1280 and 0<y<720: cv2.circle(im,(int(x),int(y)),1,(0,0,255),-1)
    out.append(cv2.putText(im,str(k),(20,700),0,1,(0,255,255),2))
cv2.imwrite('overlay.jpg',np.vstack([np.hstack(out[:2]),np.hstack(out[2:])]))
