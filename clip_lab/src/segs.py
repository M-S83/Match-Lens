import json,numpy as np,sys
from geom import *
# automatic touches: penalised split of the ball track into roll/fly pieces using fast local kink score, then nearest foot
def kinks(P):
    K=np.array([p['k'] for p in P]);W=np.array([ground(p['u'],p['k'],.11)[0] for p in P]);s=np.array([p['s'] for p in P]);out=[]
    for i in range(2,len(K)-2):
        a=[j for j in range(max(0,i-6),i+1) if K[i]-K[j]<=7];b=[j for j in range(i,min(len(K),i+7)) if K[j]-K[i]<=7]
        if len(a)<3 or len(b)<3: continue
        fa=np.polyfit((K[a]-K[i])/30,W[a],1);fb=np.polyfit((K[b]-K[i])/30,W[b],1); dv=np.hypot(*(fb[0]-fa[0])); out.append((int(K[i]),float(dv),fa[0].round(1).tolist(),fb[0].round(1).tolist()))
    pk=[]
    for q in sorted(out,key=lambda q:-q[1]):
        if q[1]>4.5 and all(abs(q[0]-r[0])>4 for r in pk): pk.append(q)
    return sorted(pk)
if __name__=='__main__':
    P=json.load(open(sys.argv[1])); T=json.load(open(sys.argv[2]))
    for k,dv,va,vb in kinks(P):
        u=np.array(min(P,key=lambda p:abs(p['k']-k))['u']); c=[]
        for t in T:
            if k in t['f']:
                b=t['b'][t['f'].index(k)]; d=np.hypot(max(b[0]-u[0],0,u[0]-b[2]),max(b[1]-u[1],0,u[1]-b[3])); s=max(t['kit'],key=t['kit'].get) if t['kit'] else '?'; c.append((round(float(d*1.8/(b[3]-b[1])),2),t['id'],s))
        print(k,'%.2fs'%(k/30),'dv %.1f'%dv,va,vb,sorted(c)[:3])
