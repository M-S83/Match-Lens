"""clip 1: passes that turned green, drawn on the picture. solid = new, label = shirtless track number"""
import os,sys,json,numpy as np,cv2
os.chdir((__import__('os').environ.get('CLIP_LAB_DIR','.')+'/work'));sys.path.insert(0,'.')
from tactics import PL
import geom as g
N=json.load(open('../clip2/g2/v3_c1.json'));r=[]
import glob
fn=lambda k:next(f for f in(f'../frames/{k:05d}.jpg',f'../frames/f{k:05d}.jpg',f'../frames/{k:05d}.png',*glob.glob(f'../frames/*{k:05d}*')) if os.path.exists(f))
P=getattr(g,'px',None) or g.project
for k,js in((62,[0,6]),(74,[0,6]),(130,[9,0]),(222,[0]),(328,[3,30]),(258,[0])):
    k=min((int(q) for q in N),key=lambda q:abs(q-k));im=cv2.imread(fn(k));H=im.shape[0]/720;e=N[str(k)];pt=lambda x,z=0:tuple(int(v) for v in np.ravel(P(np.array([[x[0],x[1],z]]),k))[:2])
    for q in PL[k]:cv2.circle(im,pt(q['p']),int(5*H),(0,255,255) if q['team']=='CHE' else (255,160,0),-1);cv2.putText(im,str(q['id']),pt(q['p']),0,.7*H,(255,255,255),2)
    for j in js:
        o=e['opt'][str(j)];a,t=np.array(e['ball']),np.array(o['target']);L=np.linalg.norm(t-a);u=np.linspace(0,1,30);h=4*min(6,.16*L)*u*(1-u)*(o['kind']=='loft');q=[pt(a+(t-a)*x,z) for x,z in zip(u,h)]
        for x,y in zip(q,q[1:]):cv2.line(im,x,y,(60,230,60),int(3*H))
        cv2.circle(im,q[-1],int(9*H),(60,230,60),2);cv2.line(im,q[-1],pt(o['p']),(255,0,255),2);print(k,'holder',e['holder'],'to',j,o['lab'],o['kind'],'target is %.1f m from the player, pass %.0f m'%(np.linalg.norm(t-o['p']),L),'margin %.2f'%o['m'])
    im=cv2.resize(im,(1120,630));cv2.putText(im,str(k),(8,30),0,1,(0,0,255),2);r.append(im)
cv2.imwrite('../clip2/g2/look3.jpg',np.vstack([np.hstack(r[i:i+2]) for i in(0,2,4)]))
