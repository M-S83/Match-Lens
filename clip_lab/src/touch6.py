import json
from physics import *
from stitch import smooth
D={p['k']:p for p in json.load(open('ballc_0.json'))};K=np.array([k for k in sorted(D) if 394<=k<=410 and D[k]['s']>.3]);U=np.array([D[k]['u'] for k in K]);t=tsec(K)-tsec(K[0])
T={t_['id']:t_ for t_ in json.load(open('T0.json'))};F,G,_=smooth(T[13]);end=dict(zip(F.tolist(),G))[411]; gk=smooth(T[1]);g0=dict(zip(gk[0].tolist(),gk[1]))[394]
P=lambda X,K:np.array([px(x,k)[0] for x,k in zip(X,K)])
def one(q): 
    X=fly(q,np.r_[t,tsec(411)-tsec(K[0])]); return np.r_[(P(X[:-1],K)-U).ravel()/1.2,(X[-1][:2]-end)/.6,(X[-1][2]-.4)/.3,(q[2]-.4)/.4]
b=min((least_squares(one,np.r_[-2.6,10.5,.3,-3,-3,vz],loss='soft_l1',max_nfev=60) for vz in(2,4,6)),key=lambda s:s.cost)
e=one(b.x)[:2*len(K)].reshape(-1,2)*1.2; print('single flight: rms %.2f px'%np.sqrt((e**2).mean()),'max %.1f'%np.abs(e).max(),'q',b.x.round(2),'speed %.1f'%np.linalg.norm(b.x[3:]),'peak %.2f'%fly(b.x,t)[:,2].max(),'cost',round(2*b.cost,1))
print('per frame',[(int(k),x.round(1).tolist()) for k,x in zip(K,e)])
best=None
for c in range(3,len(K)-3):  # velocity change allowed at frame K[c]
    def two(q):
        X=fly(q[:6],t[:c+1]);Y=fly(np.r_[X[-1],q[6:9]],np.r_[t[c:]-t[c],tsec(411)-tsec(K[c])]); A=np.vstack([X,Y[1:-1]]); return np.r_[(P(A,K)-U).ravel()/1.2,(Y[-1][:2]-end)/.6,(Y[-1][2]-.4)/.3,(q[2]-.4)/.4,(q[6:9]-q[3:6])/15]
    s=least_squares(two,np.r_[b.x,b.x[3:]-[0,0,3]],loss='soft_l1',max_nfev=30); 
    if best is None or s.cost<best[0]: best=(s.cost,K[c],s.x)
print('with a touch: best at frame',best[1],'cost',round(2*best[0],1),'BIC gain',round(2*b.cost-2*best[0]-4*np.log(2*len(K)),1),'velocity change',(best[2][6:9]-best[2][3:6]).round(1))
json.dump(dict(K0=394,q=b.x.tolist()),open('rebound.json','w'))
