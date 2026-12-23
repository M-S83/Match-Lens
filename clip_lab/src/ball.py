import json,os,sys,numpy as np
from geom import *
def cands(k):
    p=B+f'det/{k:05d}.json'
    if not os.path.exists(p): return None
    d=[x for x in json.load(open(p)) if x[1]!=1]; o=[]
    ppl=[x for x in json.load(open(p)) if x[1]==1 and x[2]>.5]
    for a in sorted(d,key=lambda x:-(x[2]*(1 if x[1]==37 else .4))):
        u=np.array([(a[3]+a[5])/2,(a[4]+a[6])/2]); s=a[2]*(1 if a[1]==37 else .4)
        if 128<u[0]<356 and 20<u[1]<140: continue
        if 1080<u[0]<1148 and 600<u[1]<692: continue
        if any(np.hypot(*(u-q[0]))<4 for q in o): continue
        g=ground(u,k)[0]
        if abs(g[0])>45 or not -12<g[1]<110: continue
        size=max(a[5]-a[3],a[6]-a[4]); exp=.22*CAM[k][3]*1000/np.linalg.norm(np.r_[g,0]-C)
        if not .5<size/exp<2.6: continue
        o.append((u,s,size/exp))
    return o[:12]
def statics(fr):
    from collections import defaultdict
    H=defaultdict(set)
    for k in fr:
        for u,s,_ in cands(k) or []:
            g=ground(u,k)[0]; H[tuple(np.round(g/.8).astype(int))].add(k//10)
    return {c for c,v in H.items() if len(v)>=9}
def viterbi(fr,skip=1.1,maxgap=40):
    fr=[k for k in fr if os.path.exists(B+f'det/{k:05d}.json')]; CD={k:cands(k) for k in fr}
    ST=set()
    from collections import defaultdict
    H=defaultdict(set); G={}
    for k in fr:
        for i,(u,s,_) in enumerate(CD[k]):
            g=ground(u,k)[0]; G[k,i]=np.round(g/.8).astype(int); H[tuple(G[k,i])].add(k//10)
    ST={c for c,v in H.items() if len(v)>=9}; print('static spots',[tuple(round(float(v)*.8,1) for v in c) for c in ST])
    still=lambda g:any((g[0]+i,g[1]+j) in ST for i in(-1,0,1) for j in(-1,0,1))
    N=[];best=None
    for k in fr:
        A=[n for n in N if n['k']>=k-maxgap]
        if A:
            W=np.array([n['w'] for n in A]);p=px(W,k);dt=k-np.array([n['k'] for n in A]);V=np.array([n['v'] for n in A]);c0=np.array([n['c'] for n in A]);Gd=np.array([n['g'] for n in A])
        for i,(u,s,_) in enumerate(CD[k]):
            if s<.7 and still(G[k,i]): continue
            e=-np.log(max(s,.02))-2.2; n=dict(k=k,u=u,s=s,w=C+rays(u,k)[0]*60,g=ground(u,k,.11)[0],c=e+3,p=None,v=np.zeros(2))
            if A:
                d=np.hypot(*(u-p).T)/dt; pr=p+V*np.minimum(dt,4)[:,None]
                t=c0+e+skip*(dt-1)+np.minimum(np.hypot(*(u-pr).T)/14/dt**.5,2.5); t[(d>42)|(np.hypot(*(n['g']-Gd).T)>1.2+42*dt/30)]=1e9; j=int(np.argmin(t))
                if t[j]<n['c']: n.update(c=float(t[j]),p=A[j],v=(u-p[j])/dt[j])
            N.append(n)
    end=min(N,key=lambda n:n['c']); path=[]
    while end: path.append(end); end=end['p']
    return path[::-1]
if __name__=='__main__':
    a,b=int(sys.argv[1]),int(sys.argv[2]); P=viterbi(range(a,b))
    json.dump([dict(k=n['k'],u=n['u'].tolist(),s=n['s']) for n in P],open(f'ball_{a}.json','w'))
    ks=[n['k'] for n in P]; print(len(P),'of',ks[0],ks[-1],'mean conf',np.mean([n['s'] for n in P]).round(2)); print('gaps',[(x,y) for x,y in zip(ks,ks[1:]) if y-x>2])
    for n in P[::5]: print(n['k'],n['u'].round().tolist(),round(n['s'],2),ground(n['u'],n['k'],.11)[0].round(1).tolist())
