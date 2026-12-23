"""goal 2: add the yellow player beside #14 that tracking missed (placed from the head, feet hidden), then redo the passes"""
import json,numpy as np,pm3
from passes_g2 import *
H={134:(243,281),140:(250,268),146:(266,268)};a=sorted(H);Q=np.array([ground(H[k],k,1.72)[0] for k in a]);print('missing yellow at',Q.round(1).tolist())
f=lambda k:np.array([np.interp(k,a,Q[:,i]) for i in(0,1)]);v=(Q[-1]-Q[0])/(12/30);BASE_=(__import__('os').environ.get('CLIP_LAB_DIR','.')+'/clip2/')
d=json.load(open(BASE_+'brain/g2.json'));NV={int(k):x for k,x in json.load(open('g2/v3_g2.json')).items()}
def vis(k):
    def g(T):q=px(np.c_[T,np.zeros(len(T))],k);return (q[:,0]>15)&(q[:,0]<1265)&(q[:,1]>0)&(q[:,1]<715)
    return g
R={}
for k in NV:
    F=[q for q in frame(k) if q['id']!=900]+[dict(id=900,team='Y',p=f(k),v=v,gk=False)];p.PL[k]=F;R[k]=(F,pm3.options(F,NV[k]['holder'],np.array(NV[k]['ball']),p.LO,p.HI,seed=k,vis=vis(k)))
for k in NV:
    F,o=R[k];out={}
    for j,x in o.items():
        s=float(np.mean([R[q][1][j]['s'] for q in R if abs(q-k)<=4 and j in R[q][1]]));l='offside' if off(k,NV[k]['holder'],j,np.array(NV[k]['ball'])) else 'on' if s>=.8 else 'tight' if s>=.25 else 'covered';out[str(j)]=dict(s=round(s,2),kind=x['kind'],into=x['into'],target=[float(z) for z in x['target']],L=float(x['L']),p=[float(z) for z in x['p']],lab=l)
    d['frames'][str(k)]['opt']=out
    if not any(q['id']==900 for q in d['frames'][str(k)]['pl']):d['frames'][str(k)]['pl'].append(dict(id=900,team='Y',gk=False,p=f(k).round(2).tolist(),v=v.round(2).tolist()))
    print(k,'#14 to missing player',round(float(np.linalg.norm(f(k)-np.array(next(q['p'] for q in F if q['id']==5)))),1),{j:(x['lab'],x['s'],x['into']) for j,x in out.items()})
json.dump(d,open(BASE_+'brain/g2.json','w'))
