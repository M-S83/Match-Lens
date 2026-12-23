"""possession, passes/turnovers, pressure, offside geometry, space control from tracks + ball. chelsea=navy/red (defend y=0), city=sky"""
import json,numpy as np
from geom import *
from stitch import smooth,dom
T=json.load(open('T0.json')); B0=[p for p in json.load(open('ball_0.json')) if not isdup(p['k'])]
PL={}
for t in T:
    F,P,S=smooth(t);d=dom(t)
    if d is None or abs(np.median(P[:,0]))>34.6 or np.median(P[:,1])>75: continue
    if d in('black','yellow'): continue
    F_=np.array(F);hi=np.minimum(np.arange(len(P))+6,len(P)-1);lo=np.maximum(np.arange(len(P))-6,0);V=(P[hi]-P[lo])/np.maximum((F_[hi]-F_[lo])/30.,.03)[:,None]   # speed over 0.4 s, not frame to frame
    bx=dict(zip(t['f'],t['b']))
    for i,k in enumerate(F): PL.setdefault(int(k),[]).append(dict(id=t['id'],team='CHE' if d in('navy','red') else 'MCI',gk=d=='red',p=P[i],v=V[i],s=S[i],b=bx.get(int(k))))
def nearest(p):
    k,u=p['k'],np.array(p['u']);c=[]
    for q in PL.get(k,[]):
        if q['b'] is None: continue
        b=q['b'];h=b[3]-b[1]; foot=[b[0]-.1*h,b[1]+.55*h,b[2]+.1*h,b[3]+.12*h]
        d=np.hypot(max(foot[0]-u[0],0,u[0]-foot[2]),max(foot[1]-u[1],0,u[1]-foot[3]))*1.8/h; c.append((d,q))
    return sorted(c,key=lambda x:x[0])
def possession(hold=3):
    raw=[]
    for p in B0:
        c=nearest(p)
        if not c or c[0][0]>.35: raw.append((p['k'],None,None)); continue
        amb=len(c)>1 and c[1][0]<.15 and c[1][1]['team']!=c[0][1]['team']
        raw.append((p['k'],c[0][1]['id'],'contest' if amb else c[0][1]['team']))
    sp=[]
    for k,i,t in raw:
        if i is None: continue
        if sp and sp[-1]['id']==i and k-sp[-1]['b']<=14: sp[-1]['b']=k;sp[-1]['n']+=1;sp[-1]['c']+=t=='contest'
        else: sp.append(dict(id=i,a=k,b=k,n=1,c=int(t=='contest'),team=next(q['team'] for q in PL[k] if q['id']==i)))
    return [s for s in sp if s['n']>=hold]
def control(k,ball=None,res=1.,xl=(-34,34),yl=(0,60),tau=.45):
    """share of space by time-to-arrive with current velocity (0.7 s reaction, 7.5 m/s); logistic blend"""
    X,Y=np.meshgrid(np.arange(xl[0]+res/2,xl[1],res),np.arange(yl[0]+res/2,yl[1],res));g=np.stack([X,Y],-1);tt={'CHE':[],'MCI':[]}
    for q in PL[k]: r=q['p']+q['v']*.7; tt[q['team']].append(.7+np.linalg.norm(g-r,axis=-1)/7.5)
    a,b=np.min(tt['CHE'],0),np.min(tt['MCI'],0); return X,Y,1/(1+np.exp((b-a)/tau))  # P(MCI)
import os
BG_={int(k):np.array(v[:2]) for k,v in json.load(open('ballground.json')).items()} if os.path.exists('ballground.json') else {}
def ballpos(k): 
    if k in BG_: return BG_[k]
    j=min(B0,key=lambda p:abs(p['k']-k)); return ground(j['u'],j['k'],.11)[0]
def press(k,i):
    me=next(q for q in PL[k] if q['id']==i); d=sorted((float(np.linalg.norm(q['p']-me['p'])),q['id']) for q in PL[k] if q['team']!=me['team']); return d
def offside(k):
    """2nd-last Chelsea player vs City players nearer goal than ball. + = beyond"""
    y=sorted((q['p'][1],q['id']) for q in PL[k] if q['team']=='CHE'); line=min(y[1][0],ballpos(k)[1]); return y[:3],line,sorted([(round(line-q['p'][1],2),q['id']) for q in PL[k] if q['team']=='MCI'],reverse=True)[:3]
if __name__=='__main__':
    ps=possession(); 
    for s in ps:
        km=(s['a']+s['b'])//2; pr=press(s['a'],s['id'])
        print('%5.2f-%5.2f'%(s['a']/30,s['b']/30),s['team'],s['id'],'frames',s['n'],'contested',s['c'],'| nearest opp at start',[(round(d,1),i) for d,i in pr[:2]],'within 5m',sum(d<5 for d,_ in pr))
    for k in (302,328,352,354,356):
        y,l,o=offside(k); print('k',k,'ball',ballpos(k).round(1),'last defenders',[(round(a,1),i) for a,i in y],'line %.1f'%l,'city beyond line',o)
    for k in (0,180,300,330,355,388):
        X,Y,Z=control(k); box=(abs(X)<20.16)&(Y<16.5); print('k',k,'n',len(PL[k]),'City space own-half %.0f%%'%(100*Z.mean()),'in box %.0f%%'%(100*Z[box].mean()))
