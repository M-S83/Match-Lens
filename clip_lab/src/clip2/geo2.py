import json,numpy as np,sys,glob,os
sys.path.insert(0,(__import__('os').environ.get('CLIP_LAB_DIR','.')+'/work'))
from cam0 import rot,proj
B=(__import__('os').environ.get('CLIP_LAB_DIR','.')+'/clip2/g1/')
J=json.load(open(B+'cam_kf2.json'));C=np.array(J['C']);KK=J['k'];LH=J['Lh'];W=J['W'];CAM={int(k):v for k,v in J['cam'].items()}
for f in glob.glob(B+'ev?.json'):CAM.update({int(k):v[:4] for k,v in json.load(open(f)).items()})
def rays(uv,k):
    v=CAM[k];u=(np.atleast_2d(np.asarray(uv,float))-[640,360])/(v[3]*1000);x=u.copy()
    for _ in range(8):x=u/(1+KK*(x**2).sum(1,keepdims=True))
    return np.c_[x,np.ones(len(x))]@rot(*v[:3])
def ground(uv,k,z=0.):d=rays(uv,k);return (C+d*((z-C[2])/d[:,2:3]))[:,:2]
def px(X,k):v=CAM[k];return proj(np.atleast_2d(np.asarray(X,float)),C,*v[:3],v[3]*1000,KK)[0]
def dets(k):
    p=B+f'det/{k:05d}.json';return json.load(open(p)) if os.path.exists(p) else None
