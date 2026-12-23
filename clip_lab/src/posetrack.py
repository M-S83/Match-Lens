# pose per tracked player: crop follows the player box, not the ball. ids x frames, duplicates skipped, resumable
import cv2,torch,json,os,numpy as np,sys
torch.set_num_threads(4)
from rfdetr import RFDETRKeypointPreview
from geom import *
from stitch import smooth
m=RFDETRKeypointPreview(pretrain_weights=B+'models/kp.pth');os.makedirs(B+'posep',exist_ok=True)
T={t['id']:t for t in json.load(open('T0.json'))}
for spec in sys.argv[1:]:
    ids,r=spec.split(':');a,b=map(int,r.split('-'))
    for i in map(int,ids.split(',')):
        t=T[i];bx=dict(zip(t['f'],t['b']));ks=[k for k in range(a,b) if k in bx and not isdup(k) and not os.path.exists(B+f'posep/{k:05d}_{i}.json')]
        for n in range(0,len(ks),4):
            K=ks[n:n+4];cr=[];M_=[]
            for k in K:
                x0,y0,x1,y1=bx[k];w=max(x1-x0,y1-y0)*1.5;cx,cy=(x0+x1)/2,(y0+y1)/2;s=512/w
                cr.append(cv2.warpAffine(cv2.imread(B+f'frames/{k:05d}.jpg'),np.float32([[s,0,256-cx*s],[0,s,256-cy*s]]),(512,512),flags=cv2.INTER_CUBIC)[:,:,::-1].copy());M_.append((s,256-cx*s,256-cy*s))
            for k,(s,tx,ty),d in zip(K,M_,m.predict(cr,threshold=.35)):
                json.dump([dict(p=float(p),s=round(s,2),xy=np.round((xy-[tx,ty])/s,2).tolist(),c=np.round(kc,2).tolist()) for xy,kc,p in zip(d.xy,d.keypoint_confidence,d.detection_confidence)],open(B+f'posep/{k:05d}_{i}.json','w'))
