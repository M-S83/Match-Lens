"""second-half camera: pitch size and lens fixed from the first half, solve where the camera stood"""
import numpy as np,json,sys
sys.path.insert(0,(__import__('os').environ.get('CLIP_LAB_DIR','.')+'/work'))
from cam0 import rot,proj
from scipy.optimize import least_squares
J=json.load(open('g1/cam_kf2.json'));Lh,W,k=J['Lh'],J['W'],J['k'];C1=J['C']
D={'half':[('h',50,718),('h',200,617),('h',400,479),('n',518,404),('N',683,302),('f',753,254),('o',246,343),('o',976,368),('o',667,412),('o',444,398),('o',333,380),('o',889,398)],
'g130':[('k',712,324),('b',0,428),('b',533,406),('b',747,403),('B',947,395),('A',533,406),('d',389,447),('d',489,434),('w',1008,358),('w',1189,380),('g',411,329)],
'g256':[('LT',160,300),('RT',506.5,310),('LB',156,441),('b',100,571),('b',306,567),('b',760,553.5),('s',129,475.6)]}
K=list(D)
def back(u,C,p,t,r,f):
    u=(np.array(u,float)-[640,360])/f;q=u.copy()
    for _ in range(8):q=u/(1+k*(q@q))
    d=np.array([*q,1])@rot(p,t,r);return C+d*(-C[2]/d[2])
def circ(g,c):w=g[:2]-c;return [*(c+w/np.linalg.norm(w)*9.15),0]
def res(v,full=False):
    C=v[:3];o={}
    for i,fr in enumerate(K):
        p,t,r,f=v[3+4*i:7+4*i];f=f*1000;e=[]
        for n,a,b in D[fr]:
            u=np.array([a,b],float);g=back(u,C,p,t,r,f) if n in 'hobdwsg' else None
            X={'h':lambda:[0,g[1],0],'o':lambda:circ(g,np.array([0,W/2])),'d':lambda:circ(g,np.array([-Lh+11,W/2])),'b':lambda:[-Lh+16.5,g[1],0],'s':lambda:[-Lh+5.5,g[1],0],'w':lambda:[g[0],W,0],'g':lambda:[-Lh,g[1],0],
               'n':lambda:[0,W/2-9.15,0],'N':lambda:[0,W/2+9.15,0],'f':lambda:[0,W,0],'k':lambda:[-Lh,W,0],'B':lambda:[-Lh+16.5,W/2+20.16,0],'A':lambda:[-Lh+16.5,W/2+7.31,0],'LB':lambda:[-Lh,W/2-3.72,0],'LT':lambda:[-Lh,W/2-3.72,2.5],'RT':lambda:[-Lh,W/2+3.72,2.5]}[n]()
            e.append(proj(np.array([X],float),C,p,t,r,f,k)[0][0]-u)
        o[fr]=np.array(e)
    return o if full else np.nan_to_num(np.concatenate(list(o.values())).ravel(),nan=1e3)
if __name__=='__main__':
    print('first half camera',np.round(C1,1),'pitch',round(2*Lh,1),round(W,1));best=None
    for a,b in((-.1,-.9),(0,-1.1)):
        s=least_squares(res,[*C1,a,.15,0,1.1,b,.15,0,1.5,b-.2,.12,0,2.2],loss='soft_l1',f_scale=3,x_scale=[3,3,2]+[.1,.1,.05,.3]*3,max_nfev=150);print(round(s.cost,1),s.x[:3].round(2))
        if best is None or s.cost<best.cost:best=s
    R=res(best.x,True)
    for i,f in enumerate(K):print(f,best.x[3+4*i:7+4*i].round(3),[(n[0],*np.round(e,1)) for n,e in zip(D[f],R[f])])
    json.dump(dict(C=best.x[:3].tolist(),k=k,Lh=Lh,W=W,cam={f:best.x[3+4*i:7+4*i].tolist() for i,f in enumerate(K)}),open('g2_cal.json','w'))
