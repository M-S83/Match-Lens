import cv2,torch,os,json,sys
torch.set_num_threads(2)
from rfdetr import RFDETRMedium
S=(__import__('os').environ.get('CLIP_LAB_DIR','.')+'/');w,n=int(sys.argv[1]),int(sys.argv[2])
m=RFDETRMedium(pretrain_weights=S+'models/medium.pth'); T=[(x,y) for y in(0,320) for x in(0,400,800)]
F=[k for s in(4,2,1) for k in range(270,700) if k%s==0]; F=list(dict.fromkeys(F))[w::n]
for k in F:
    o=S+f'clip2/g1/det/{k:05d}.json'
    if os.path.exists(o): continue
    im=cv2.imread(S+f'clip2/g1/frames/{k:05d}.jpg')[:,:,::-1].copy()
    r=m.predict([im]+[im[y:y+400,x:x+480].copy() for x,y in T],threshold=.08); out=[]
    for (x,y),d,s in zip([(0,0)]+T,r,['f']+['t']*6):
        for c,p,b in zip(d.class_id,d.confidence,d.xyxy):
            a,h=b[2]-b[0],b[3]-b[1]
            if (c==1 and p<.3) or (c!=1 and (a>30 or h>30)): continue
            if s=='t' and c==1 and ((b[0]<2 and x>0) or (b[2]>478 and x<800) or (b[1]<2 and y>0) or (b[3]>398 and y<320)): continue
            out.append([s,int(c),round(float(p),3)]+[round(float(v),1) for v in(b[0]+x,b[1]+y,b[2]+x,b[3]+y)])
    json.dump(out,open(o,'w'))
