import json,cv2,numpy as np
from geom import *
from track import run
from stitch import stitch,smooth,dom
T=run(range(440,1399)); T=[dict(id=t['id'],f=t['f'],g=t['g'],b=t['b'],kit=dict(t['kit'])) for t in T if len(t['f'])>=8]; T=stitch(T)
# merge same-kit tracks that are close when both alive but almost never detected in the same frame
ch=True;nm=0
while ch:
    ch=False
    for a in T:
        for b in T:
            if a is b or dom(a)!=dom(b) or len(a['f'])<len(b['f']): continue
            lo,hi=max(a['f'][0],b['f'][0]),min(a['f'][-1],b['f'][-1])
            if hi-lo<6: continue
            Fa,Pa,_=smooth(a);Fb,Pb,_=smooth(b); d=np.linalg.norm(Pa[lo-Fa[0]:hi-Fa[0]+1]-Pb[lo-Fb[0]:hi-Fb[0]+1],axis=1)
            sa={f for f in a['f'] if lo<=f<=hi};sb={f for f in b['f'] if lo<=f<=hi};co=len(sa&sb)/max(1,min(len(sa),len(sb)))
            if np.median(d)<1.2 and co<.25:
                m={f:(g,x) for f,g,x in zip(b['f'],b['g'],b['b'])};m.update({f:(g,x) for f,g,x in zip(a['f'],a['g'],a['b'])});a['f']=sorted(m);a['g']=[m[f][0] for f in a['f']];a['b']=[m[f][1] for f in a['f']]
                T.remove(b);ch=True;nm+=1;break
        if ch:break
print('merged',nm,'tracks',len(T)); T=[t for t in T if len(t['f'])>60 or len(t['f'])>=.6*(t['f'][-1]-t['f'][0]+1)]
json.dump(T,open('T_all.json','w'))
for k in (639,1017,1143,1200,1260,1302,1320):
    n={'navy':0,'sky':0}
    for t in T:
        d=dom(t)
        if d in n and t['f'][0]<=k<=t['f'][-1]:
            F,P,_=smooth(t);p=P[k-F[0]]; n[d]+=abs(p[0])<20.2 and p[1]<16.5
    print(k,n)
