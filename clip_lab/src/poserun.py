# pose on zoomed windows around the ball; run after detection
import cv2,torch,json,os,numpy as np,sys
torch.set_num_threads(4)
from rfdetr import RFDETRKeypointPreview
from geom import *
m=RFDETRKeypointPreview(pretrain_weights=B+'models/kp.pth'); os.makedirs(B+'pose',exist_ok=True)
ball={n['k']:n['u'] for f in sys.argv[2:] for n in json.load(open(f))}; ks=np.array(sorted(ball)); U=np.array([ball[k] for k in ks])
rng=[range(*map(int,r.split('-'))) for r in sys.argv[1].split(',')]
for r in rng:
    for k in r:
        o=B+f'pose/{k:05d}.json'
        if os.path.exists(o): continue
        c=np.array([np.interp(k,ks,U[:,0]),np.interp(k,ks,U[:,1])]); im=cv2.imread(B+f'frames/{k:05d}.jpg'); S=[(1.0,260),(1,150)]
        cr=[];M_=[]
        for _,w in S:
            M=np.float32([[640/w,0,320-c[0]*640/w],[0,640/w,320-c[1]*640/w]]); cr.append(cv2.warpAffine(im,M,(640,640),flags=cv2.INTER_CUBIC)[:,:,::-1].copy());M_.append((640/w,320-c[0]*640/w,320-c[1]*640/w))
        out=[]
        for (s,tx,ty),d in zip(M_,m.predict(cr,threshold=.45)):
            for xy,kc,p in zip(d.xy,d.keypoint_confidence,d.detection_confidence): out.append(dict(p=float(p),s=round(s,2),xy=np.round((xy-[tx,ty])/s,2).tolist(),c=np.round(kc,2).tolist()))
        json.dump(out,open(o,'w'))
