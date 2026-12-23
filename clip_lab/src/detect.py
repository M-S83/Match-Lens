import cv2,torch,os,json,sys,numpy as np,time
torch.set_num_threads(3)
from rfdetr import RFDETRMedium
B=(__import__('os').environ.get('CLIP_LAB_DIR','.')+'/')
m=RFDETRMedium(pretrain_weights=B+'models/medium.pth')
key=list(range(0,455))+list(range(1190,1399)); rest=[k for k in range(455,1190,3)]
T=[(x,y) for y in(0,320) for x in(0,400,800)]
for k in key+rest:
    o=B+f'det/{k:05d}.json'
    if os.path.exists(o): continue
    im=cv2.imread(B+f'frames/{k:05d}.jpg')[:,:,::-1].copy()
    r=m.predict([im]+[im[y:y+400,x:x+480].copy() for x,y in T],threshold=.08)
    out=[]
    for (x,y),d,s in zip([(0,0)]+T,r,['f']+['t']*6):
        for c,p,b in zip(d.class_id,d.confidence,d.xyxy):
            w,h=b[2]-b[0],b[3]-b[1]
            if c==1 and p<.3: continue
            if c!=1 and (w>26 or h>26): continue
            if s=='t' and c==1: # drop boxes cut by an inner tile edge
                if (b[0]<2 and x>0) or (b[2]>478 and x<800) or (b[1]<2 and y>0) or (b[3]>398 and y<320): continue
            out.append([s,int(c),round(float(p),3)]+[round(float(v),1) for v in (b[0]+x,b[1]+y,b[2]+x,b[3]+y)])
    json.dump(out,open(o,'w'))
