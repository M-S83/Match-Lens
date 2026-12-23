# scale check: height in metres of each tracked person from box top, using ground point + camera; upright boxes only
import json;from geom import *;from stitch import dom
T=json.load(open('T0.json'));R_=[]
for t in T:
    if dom(t) in(None,): continue
    h=[]
    for k,b,g in list(zip(t['f'],t['b'],t['g']))[::3]:
        if isdup(k) or b[1]<3 or b[3]>716 or not 2.2<(b[3]-b[1])/(b[2]-b[0])<4.2: continue
        g=ground([(b[0]+b[2])/2,b[3]-1],k)[0];d=rays([(b[0]+b[2])/2,b[1]+1],k)[0];s=np.linalg.norm(g-C[:2])/np.linalg.norm(d[:2]);h.append(C[2]+d[2]*s)
    if len(h)>=12: R_.append((t['id'],dom(t),np.mean([g[1] for g in t['g']]),np.percentile(h,75),len(h)))
for r in sorted(R_,key=lambda r:r[2]): print(r[0],r[1],'%.0f m from goal line'%r[2],'height %.2f'%r[3],r[4])
H=np.array([(r[2],r[3]) for r in R_ if r[1]!='yellow']);print('median %.2f sd %.2f'%(np.median(H[:,1]),H[:,1].std()),'trend per 10 m %.3f'%(np.polyfit(H[:,0],H[:,1],1)[0]*10))
