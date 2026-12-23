"""find the ball around #9's high ball by hand-seeded local search; save zoom sheet for checking"""
import cv2,numpy as np,json
A={146:(1060,333),150:(1003,194),154:(957,80),156:(935,35),222:(805,-40),226:(775,30),230:(727,125),234:(676,230),238:(598,353),240:(565,410)}
def seed(k):a=sorted(A);return [np.interp(k,a,[A[q][i] for q in a]) for i in(0,1)]
o={};r=[]
for k in [*range(145,158),*range(224,243)]:
    x,y=[int(v) for v in seed(k)];im=cv2.imread(f'g2/frames/{k:05d}.jpg');R=34;x0,y0=max(0,x-R),max(0,y-R);c=im[y0:max(1,y+R),x0:x+R]
    if c.size<900:continue
    g=cv2.GaussianBlur(c,(0,0),1).astype(float);lab=cv2.cvtColor(g.astype(np.uint8),cv2.COLOR_BGR2LAB).astype(float)
    b=lab[...,2]-np.median(lab[...,2]);m=b*(b>5);n,L,S,Z=cv2.connectedComponentsWithStats((b>6).astype(np.uint8))
    best=None
    for i in range(1,n):
        w,h,a=S[i,2],S[i,3],S[i,4]
        if 8<=a<=260 and max(w,h)<22 and .5<w/h<2:
            sc=b[L==i].sum()
            if best is None or sc>best[0]:best=(sc,Z[i])
    z=cv2.resize(c,(204,204) if c.shape[:2]==(68,68) else (204,int(204*c.shape[0]/c.shape[1])),interpolation=cv2.INTER_CUBIC);z=cv2.copyMakeBorder(z[:204],0,204-min(204,z.shape[0]),0,0,cv2.BORDER_CONSTANT)
    if best:
        s=204/c.shape[1];o[k]=[float(best[1][0]+x0),float(best[1][1]+y0)];cv2.circle(z,(int(best[1][0]*s),int(best[1][1]*s)),24,(255,0,255),1)
    cv2.putText(z,str(k),(4,20),0,.6,(0,0,255),2);r.append(z)
r+=[r[0]*0]*(-len(r)%11);cv2.imwrite('g2/bz.jpg',np.vstack([np.hstack(r[i:i+11]) for i in range(0,len(r),11)]));json.dump(o,open('g2/ball9.json','w'));print({k:[round(a) for a in v] for k,v in o.items()})
