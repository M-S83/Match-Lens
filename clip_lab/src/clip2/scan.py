import cv2,torch,os,json,sys,time
torch.set_num_threads(1)
from rfdetr import RFDETRMedium
S=(__import__('os').environ.get('CLIP_LAB_DIR','.')+'/');w,n=int(sys.argv[1]),int(sys.argv[2])
m=RFDETRMedium(pretrain_weights=S+'models/medium.pth')
F=sorted(os.listdir(S+'clip2/full/f'));F=F[::2]+F[1::2]          # every other frame first, then fill in
for f in F[w::n]:
    o=S+'clip2/full/d/'+f[:-4]+'.json'
    if os.path.exists(o):continue
    im=cv2.imread(S+'clip2/full/f/'+f)[:,:,::-1].copy();d=m.predict(im,threshold=.25)
    json.dump([[int(c),round(float(p),3)]+[round(float(v),1) for v in b] for c,p,b in zip(d.class_id,d.confidence,d.xyxy)],open(o,'w'))
