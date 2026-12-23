# solve one fixed camera + pitch size. World: x along near touchline (goal A at -L/2), y across pitch, z up
import numpy as np,json,sys
sys.path.insert(0,(__import__('os').environ.get('CLIP_LAB_DIR','.')+'/work'))
from cam0 import rot,proj
from scipy.optimize import least_squares
# P: ('c'orner/'h'/'t'/'o' circle / 'n' near circle-halfway / 'f' far end of halfway / goal corners 'LB','LT','RB','RT' / 'k' corner flag)
D={2444:[('c',206,496),('h',400,383),('h',600,274),('h',800,160),('n',904,104),('h',1095,4),('t',0,386),('t',500,650),('t',640,718),('o',726,42),('o',1258,111),('o',1100,128),('o',1000,122)],
2454:[('c',160,636),('h',300,555),('h',720,305),('n',857,219),('f',1030,121),('o',677,164),('o',1193,216),('o',1050,237),('t',0,553),('t',300,712),('LB',23,81),('LT',15,40),('RT',133,35),('RB',135,75)],
121:[('LT',509,200.5),('RT',600,203),('LB',509,237),('RB',600,238.5),('t',50,290),('t',100,345),('t',250,497),('t',400,636),('t',450,678),('h',700,705),('h',800,669),('h',950,611),('h',1150,535)],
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
