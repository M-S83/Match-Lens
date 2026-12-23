"""joint second-half solve: camera position + key frames of goal 2 tied together by background matches, plus the painted lines and the goal"""
import json,numpy as np
from scipy.optimize import least_squares
import calib3 as c3, cam_g2 as cg
from cam_g2 import pairs,rays,pr,solve
J=json.load(open('g2_cal.json'));KF=[96,112,130,146,162,178,194,210,226,242,256,272,288,304,320,340,360,380,400]
Z=json.load(open('../g2/cam.json'))['cam'];n=len(KF);V0=np.array([Z[str(k)] for k in KF]);PP=[]
for i in range(n):
    for j in range(i+1,min(n,i+4)):
        z=pairs(KF[i],KF[j])
        if z:
            m=np.random.default_rng(0).permutation(len(z[0]))[:60];PP.append((i,j,z[0][m].astype(float),z[1][m].astype(float)))
print(len(PP),'linked pairs',[len(p[2]) for p in PP][:12])
i1,i2=KF.index(130),KF.index(256)
def un(x):return x[:3],x[3:7],x[7:].reshape(n,4)
def lines(x):C,h,V=un(x);return c3.res(np.r_[C,h,V[i1],V[i2]],True)
def res(x):
    C,h,V=un(x);o=[(pr(rays(b,V[j]),V[i])-a).ravel()*.4 for i,j,a,b in PP];L=lines(x);return np.nan_to_num(np.r_[tuple(o)+tuple(np.clip(v,-300,300).ravel()*1.5 for v in L.values())],nan=300)
from scipy.sparse import lil_matrix
x0=np.r_[J['C'],J['cam']['half'],V0.ravel()];m=len(res(x0));S=lil_matrix((m,len(x0)),dtype=int);r=0
for i,j,a,b in PP:
    w=2*len(a);S[r:r+w,7+4*i:11+4*i]=1;S[r:r+w,7+4*j:11+4*j]=1;r+=w
S[r:,:7]=1;S[r:,7+4*i1:11+4*i1]=1;S[r:,7+4*i2:11+4*i2]=1
s=least_squares(res,x0,loss='soft_l1',f_scale=2,x_scale=np.r_[1,1,1,.05,.05,.02,.2,np.tile([.05,.05,.02,.2],n)],max_nfev=40)
C,h,V=un(s.x);e=np.hstack([np.hypot(*(pr(rays(b,V[j]),V[i])-a).T) for i,j,a,b in PP]);print('camera',C.round(2),'match median %.2f px, 90%% %.2f'%(np.median(e),np.percentile(e,90)))
for f,v in lines(s.x).items():print(f,[(q[0],*[round(float(a),1) for a in w]) for q,w in zip(c3.D[f],v)])
json.dump(dict(C=C.tolist(),k=J['k'],Lh=J['Lh'],W=J['W'],cam={'half':h.tolist(),**{str(k):V[i].tolist() for i,k in enumerate(KF)}}),open('g2_joint.json','w'))
