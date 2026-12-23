from geo2 import *
import cv2
from scipy.optimize import least_squares
def ball(k,g,r=30):
    D=[d for d in dets(k) or [] if d[1]!=1 and d[2]>.25];D=[((d[3]+d[5])/2,(d[4]+d[6])/2,d[2]) for d in D]
    D=[d for d in D if np.hypot(d[0]-g[0],d[1]-g[1])<r];return max(D,key=lambda d:d[2])[:2] if D else None
seed={640:(951,380),642:(956,378),650:(807,322),652:(774,307),654:(747,303),656:(715,297),658:(696,292),660:(675,289),662:(654,290),664:(635,288),666:(622,291),668:(610,295)}
ks=sorted(seed);U={}
for k in range(638,670):
    if dets(k) is None:continue
    g=[np.interp(k,ks,[seed[a][i] for a in ks]) for i in(0,1)];b=ball(k,g,45)
    if b:U[k]=b
print({k:tuple(np.round(v,1)) for k,v in U.items()})
fl=[k for k in U if 642<=k<=667];T0=641.0;FPS=30.
def path(v,t,cd):
    p=v[:3].copy();u=v[3:6].copy();o=[];last=0;dt=.004
    for x in t:
        while last<x-1e-9:
            h=min(dt,x-last);a=-cd*np.linalg.norm(u)*u-[0,0,9.81];p=p+u*h+.5*a*h*h;u=u+a*h;last+=h
        o.append(p.copy())
    return np.array(o)
def fit(cd,use):
    t=[(k-T0)/FPS for k in use]
    r=lambda v:np.r_[(np.array([px(p,k)[0] for p,k in zip(path(v,t,cd),use)])-[U[k] for k in use]).ravel(),(v[2]-.3)*8]
    s=least_squares(r,[-29,27.7,.2,-22,9,4],loss='soft_l1',f_scale=2,x_scale=[1,1,.3,5,5,2]);return s
for cd in(.005,.012,.02):
    s=fit(cd,fl);v=s.x;e=s.fun[:-1].reshape(-1,2);q=path(v,np.arange(0,1.2,1/300),cd);b=np.where(q[5:,2]<.11)[0]
    i=b[0]+5 if len(b) else -1
    print('drag',cd,'start',v[:3].round(2),'speed %.1f km/h'%(3.6*np.linalg.norm(v[3:])),'px err %.1f'%np.sqrt((e**2).sum(1).mean()),'peak %.2f m'%q[:i,2].max(),'lands frame %.1f at'%(T0+i/10),q[i].round(2),'goal line x',round(-LH,2),'posts y',round(W/2-3.72,2),round(W/2+3.72,2))
# plain estimate: struck position -> bounce position, no physics
a=ground(U.get(640,seed[640]),640,.11)[0];b=ground(seed[668],668,.11)[0];print('strike',a.round(2),'bounce',b.round(2),'dist %.1f m'%np.linalg.norm(a-b),'avg %.0f km/h'%(np.linalg.norm(a-b)/(27/30)*3.6),'strike to goal centre %.1f'%np.hypot(a[0]+LH,a[1]-W/2))
r=[]
for k in range(640,670,2):
    x,y=[np.interp(k,ks,[seed[a][i] for a in ks]) for i in(0,1)];x0,y0=int(x)-90,int(y)-40;im=cv2.resize(cv2.imread(f'g1/frames/{k:05d}.jpg')[y0:y0+140,x0:x0+180],None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC)
    for g in range(0,180,20):cv2.line(im,(g*4,0),(g*4,560),(200,0,200),1);cv2.putText(im,str(x0+g),(g*4+1,554),0,.4,(255,255,255),1)
    for g in range(0,140,20):cv2.line(im,(0,g*4),(720,g*4),(200,0,200),1);cv2.putText(im,str(y0+g),(1,g*4+12),0,.4,(255,255,255),1)
    cv2.putText(im,str(k),(300,30),0,1,(0,255,255),2);r.append(im)
cv2.imwrite('g1/shadow.jpg',np.vstack([np.hstack(r[i:i+3]) for i in range(0,15,3)]))
