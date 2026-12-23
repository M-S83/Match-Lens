from geo_g2 import *
import cv2
from scipy.optimize import linear_sum_assignment as LSA
def team(im,b):
    x0,y0,x1,y1=[int(v) for v in b];h=y1-y0;w=x1-x0;c=im[max(0,y0+int(.18*h)):y0+int(.48*h),max(0,x0+int(.25*w)):x1-int(.25*w)]
    if c.size<30:return '?'
    H=cv2.cvtColor(c,cv2.COLOR_BGR2HSV).reshape(-1,3).astype(int);h_,s,v=H.T
    y=((h_>19)&(h_<32)&(s>150)&(v>120)).mean();wh=((s<75)&(v>140)).mean();dk=(v<65).mean();r=((h_>95)&(h_<116)&(s>75)&(v>110)).mean()
    return max((('Y',y*1.1),('W',wh*1.3),('R',dk),('K',r*1.2)),key=lambda t:t[1])[0]
KS=[k for k in range(96,420) if dets(k) is not None and k%2==0];T=[];nid=0
for k in KS:
    im=cv2.imread(f'g2/frames/{k:05d}.jpg');D=sorted([d for d in dets(k) if d[1]==1 and d[2]>.4 and (d[6]-d[4])/(d[5]-d[3])>1.2],key=lambda d:-d[2]);keep=[]
    for d in D: # merge full-frame and tile boxes
        b=np.array(d[3:7]);ok=1
        for e in keep:
            x=np.minimum(b[2:],e[2:4])-np.maximum(b[:2],e[:2]);ia=x.clip(0).prod();a1,a2=(b[2]-b[0])*(b[3]-b[1]),(e[2]-e[0])*(e[3]-e[1])
            if ia/min(a1,a2)>.65:ok=0;break
        if ok:keep.append([*b])
    P=[]
    for b in keep:
        g=ground(((b[0]+b[2])/2,b[3]-1),k)[0]
        if -LH-1<g[0]<LH+1 and -1<g[1]<W+1.5:P.append((g,b,team(im,b)))
    act=[t for t in T if k-t['k'][-1]<=16];M=np.full((len(act),len(P)),99.)
    for i,t in enumerate(act):
        dt=(k-t['k'][-1])/30;v=(t['p'][-1]-t['p'][-4])/((t['k'][-1]-t['k'][-4])/30) if len(t['k'])>4 else np.zeros(2);v=v*min(1,8/(np.linalg.norm(v)+1e-6));q=t['p'][-1]+v*dt
        tt=max(set(t['t']),key=t['t'].count)
        for j,(g,b,c) in enumerate(P):
            u=C[:2]-q;u=u/np.linalg.norm(u);e=g-q;al=abs(e@u);ac=abs(e@[-u[1],u[0]]);M[i,j]=np.hypot(al*.5,ac)+(1.5 if c!=tt else 0)
    used=set()
    if len(act) and len(P):
        for i,j in zip(*LSA(M)):
            if M[i,j]<1.2+.08*(k-act[i]['k'][-1])+(.6 if P[j][2]!=max(set(act[i]['t']),key=act[i]['t'].count) else 0):
                t=act[i];t['k'].append(k);t['p'].append(P[j][0]);t['b'].append(P[j][1]);t['t'].append(P[j][2]);used.add(j)
    for j,(g,b,c) in enumerate(P):
        if j not in used:T.append(dict(id=nid,k=[k],p=[g],b=[b],t=[c]));nid+=1
O=[]
for t in T:
    if len(t['k'])<8:continue
    k=np.array(t['k']);p=np.array(t['p']);b=np.array(t['b'],float);w=np.array([np.average(p[abs(k-a)<=6],axis=0,weights=np.exp(-(k[abs(k-a)<=6]-a)**2/18.)) for a in k])
    O.append(dict(id=t['id'],team=max(set(t['t']),key=t['t'].count),k=k.tolist(),p=w.round(2).tolist(),b=b.round(1).tolist()))
json.dump(O,open('g2/T.json','w'));print(len(O),'tracks from',len(KS),'frames')
for k in(100,130,146,200,300,400):
    n=[t for t in O if k in t['k']];print(k,{c:sum(t['team']==c for t in n) for c in 'YWRK'})
im=[]
for k in(132,144,242,346):
    a=cv2.imread(f'g2/frames/{k:05d}.jpg')
    for t in O:
        if k in t['k']:
            i=t['k'].index(k);b=[int(v) for v in t['b'][i]];c={'Y':(0,255,255),'W':(255,255,255),'R':(0,0,0),'K':(200,0,200)}.get(t['team'],(0,0,255));cv2.rectangle(a,b[:2],b[2:],c,1);cv2.putText(a,f"{t['id']} {t['p'][i][0]:.0f},{t['p'][i][1]:.0f}",(b[0]-14,b[1]-4),0,.45,(255,0,0),1,cv2.LINE_AA)
    cv2.putText(a,str(k),(10,40),0,1.2,(0,255,255),3);im.append(a)
cv2.imwrite('g2/tr.jpg',np.vstack([np.hstack(im[:2]),np.hstack(im[2:])]))
