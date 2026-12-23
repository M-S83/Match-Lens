"""which players are detected in the picture but missing from the pass model? goal 1 k506-638 and goal 2 k134-146"""
import sys,json,numpy as np,cv2
from importlib import import_module
def run(mod,ks,mine,g):
    p=import_module(mod);tot=mis=0;L={}
    tm=__import__('re').search(r"def team\(im,b\):.*?\nKS=",open('track2.py' if g=='g1' else 'track_g2.py').read(),16).group(0)[:-3];ns=dict(np=np,cv2=cv2);exec(tm,ns)
    for k in ks:
        d=p.dets(k)
        if d is None:continue
        im=cv2.imread(f'{g}/frames/{k:05d}.jpg');F=p.frame(k);keep=[]
        for e in sorted([e for e in d if e[1]==1 and e[2]>.4 and (e[6]-e[4])/(e[5]-e[3])>1.2],key=lambda e:-e[2]):
            b=np.array(e[3:7]);ov=0
            for q in keep:
                x=np.minimum(b[2:],q[2:])-np.maximum(b[:2],q[:2]);ia=x.clip(0).prod();ov|=ia/min((b[2]-b[0])*(b[3]-b[1]),(q[2]-q[0])*(q[3]-q[1]))>.65
            if not ov:keep.append(b)
        for b in keep:
            if ns['team'](im,b)!=mine:continue
            q=p.ground(((b[0]+b[2])/2,b[3]-1),k)[0]
            if not(-p.LH<q[0]<p.LH and 0<q[1]<p.W-1.5):continue
            tot+=1;n=min([np.linalg.norm(q-f['p']) for f in F if f['team']==mine]+[99])
            if n>1.5:mis+=1;L.setdefault(k,[]).append([round(float(v),1) for v in q]+[round(float(n),1)])
    print(g,'team-mates seen',tot,'missing from the model',mis);print({k:v for k,v in list(L.items())[::max(1,len(L)//14)]})
run(*(('passes2',range(506,640,4),'Y','g1') if sys.argv[1]=='1' else ('passes_g2',range(134,148,2),'W','g2')))
