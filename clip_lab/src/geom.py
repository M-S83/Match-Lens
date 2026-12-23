import json,numpy as np
from cam0 import proj,rot
B=(__import__('os').environ.get('CLIP_LAB_DIR','.')+'/')
_J=json.load(open(B+'work/cam0.json'));C=np.array(_J['C']);KK=_J['k'];CAM={int(k):v for k,v in json.load(open(B+'work/cam.json')).items()}
def rays(uv,k):
    v=CAM[k];u=(np.atleast_2d(np.asarray(uv,float))-[640,360])/(v[3]*1000);xy=u.copy()
    for _ in range(10): xy=u/(1+KK*(xy**2).sum(1,keepdims=True))
    d=np.c_[xy,np.ones(len(xy))]@rot(*v[:3]); return d/np.linalg.norm(d,axis=1,keepdims=True)
def ground(uv,k,z=0.): d=rays(uv,k); return (C+d*((z-C[2])/d[:,2:3]))[:,:2]
def px(X,k): v=CAM[k]; return proj(np.atleast_2d(X),C,*v[:3],v[3]*1000,KK)[0]
# the file is 25 fps footage padded to 30 fps: frames 5,11,17.. repeat the frame before
def isdup(k): return np.asarray(k)%6==5
def tsec(k): k=np.asarray(k); return (k-(k+1)//6)/25.
