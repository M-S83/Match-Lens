# solve one fixed camera + pitch size. World: x along near touchline (goal A at -L/2), y across pitch, z up
import numpy as np,json,sys
sys.path.insert(0,(__import__('os').environ.get('CLIP_LAB_DIR','.')+'/work'))
from cam0 import rot,proj
from scipy.optimize import least_squares
# P: ('c'orner/'h'/'t'/'o' circle / 'n' near circle-halfway / 'f' far end of halfway / goal corners 'LB','LT','RB','RT' / 'k' corner flag)
D={2444:[('c',206,496),('h',400,383),('h',600,274),('h',800,160),('n',904,104),('h',1095,4),('t',0,386),('t',500,650),('t',640,718),('o',726,42),('o',1258,111),('o',1100,128),('o',1000,122)],
2454:[('c',160,636),('h',300,555),('h',720,305),('n',857,219),('f',1030,121),('o',677,164),('o',1193,216),('o',1050,237),('t',0,553),('t',300,712),('LB',23,81),('LT',15,40),('RT',133,35),('RB',135,75)],
3202:[('k',277,212),('t',403,393),('t',500,507),('t',663,719),('LB',1054,282),('LT',1059,217),('RT',1223,234),('RB',1220,289)],
332:[('LB',286,281),('LT',289,157),('RT',590,168),('RB',590,285)]}
K=list(D)
def back(u,C,p,t,r,f,k):
    u=(np.array(u,float)-[640,360])/f; q=u.copy()
    for _ in range(8): q=u/(1+k*(q@q))
    d=np.array([*q,1])@rot(p,t,r); return C+d*(-C[2]/d[2])
def res(v,full=False):
    C=v[:3];k,Lh,W=v[3:6];o={}
    for i,fr in enumerate(K):
        p,t,r,f=v[6+4*i:10+4*i];f=f*1000;e=[]
        P=lambda X:proj(np.array([X],float),C,p,t,r,f,k)[0][0]
        for n,a,b in D[fr]:
            u=np.array([a,b],float)
            if n in 'hto' :
                g=back(u,C,p,t,r,f,k)
                if n=='h': g2=[0,g[1],0]
                elif n=='t': g2=[g[0],0,0]
                else:
                    c=np.array([0,W/2]);w=g[:2]-c;g2=[*(c+w/np.linalg.norm(w)*9.15),0]
            else: g2={'c':[0,0,0],'n':[0,W/2-9.15,0],'f':[0,W,0],'k':[-Lh,0,0],'LB':[-Lh,W/2-3.72,0],'LT':[-Lh,W/2-3.72,2.5],'RT':[-Lh,W/2+3.72,2.5],'RB':[-Lh,W/2+3.72,0]}[n]
            e.append(P(g2)-u)
        o[fr]=np.array(e)
    return o if full else np.nan_to_num(np.concatenate(list(o.values())).ravel(),nan=1e3)
best=None
i=int(sys.argv[1]);cx,cy,ch=[(3,-10,6),(10,-6,8)][i]
for w in (.5,.8):
    v0=[cx,cy,ch,0,50,64]+[-w,.3,0,1.0]+[-w,.2,0,1.0]+[-1.4,.15,0,1.3]+[-1.1,.12,0,2.2]
    s=least_squares(res,v0,loss='soft_l1',f_scale=3,x_scale=[5,5,3,.1,5,5]+[.1,.1,.05,.3]*4,max_nfev=120,bounds=([-60,-60,2,-.6,42,45]+[-3,-.3,-.4,.4]*4,[60,0,30,.6,62,85]+[1,1.4,.4,8]*4))
    print(w,round(s.cost,1),s.x[:6].round(2))
    if best is None or s.cost<best.cost:best=s
v=best.x;R=res(v,True)
for i,f in enumerate(K):print(f,v[6+4*i:10+4*i].round(3),'rms %.1f px max %.1f'%(np.sqrt((R[f]**2).sum(1).mean()),np.abs(R[f]).max()))
J=best.jac;cov=np.linalg.pinv(J.T@J)*max(1,2*best.cost/(J.shape[0]-J.shape[1]));print('uncertainty C,k,L/2,W',np.sqrt(np.diag(cov))[:6].round(2))
json.dump(dict(v=v.tolist(),K=K),open(f'calib2_{i}.json','w'))
