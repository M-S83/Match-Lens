import json
from physics import *
from stitch import smooth
D={p['k']:p for p in json.load(open('ball_0.json'))}
T=[t for t in json.load(open('T0.json')) if t['id']==40][0]; F,G,S=smooth(T); pl=dict(zip(F.tolist(),G))
rg=np.random.default_rng(1)
for a in (411,412,414):
    K=np.array([k for k in range(a,427) if k in D and not isdup(k)]);U=np.array([D[k]['u'] for k in K]);t=tsec(K)-tsec(K[0]);p0=pl[a]
    print('start',a,'player ground',p0.round(2),'player speed %.1f'%S[F.tolist().index(a)])
    def solve(U,p0,h0):
        f=lambda q:np.r_[(np.array([px(x,k)[0] for x,k in zip(fly(q,t),K)])-U).ravel()/1.2,(q[:2]-p0)/.5,(q[2]-h0)/.25]
        best=None
        for vz in(0,3): 
            s=least_squares(f,np.r_[p0,h0,-2,-15,vz],loss='soft_l1',max_nfev=40); best=s if best is None or s.cost<best.cost else best
        return best
    s=solve(U,p0,.4);q=s.x;e=np.array([px(x,k)[0] for x,k in zip(fly(q,t),K)])-U
    R_=[]
    for i in range(24):
        b=solve(U+rg.normal(0,1.2,U.shape),p0+rg.normal(0,.5,2),rg.uniform(.15,.8)).x; tt=np.arange(0,1.2,.005); P=fly(b,tt); j=np.argmax(P[:,1]<0); R_.append((np.linalg.norm(b[3:]),P[j,0],P[j,2],tt[j]))
    R_=np.array(R_); lo,md,hi=np.percentile(R_,[2.5,50,97.5],axis=0)
    print(' rms px %.2f'%np.sqrt((e**2).mean()),'q',q.round(2),'\n speed m/s %.1f [%.1f-%.1f] = %.0f km/h'%(md[0],lo[0],hi[0],md[0]*3.6),'| crosses goal line x %.2f [%.2f,%.2f] -> outside post by %.2f [%.2f-%.2f] m'%(md[1],lo[1],hi[1],-3.66-md[1],-3.66-hi[1],-3.66-lo[1]),'height %.2f [%.2f-%.2f]'%(md[2],lo[2],hi[2]),'after %.2fs'%md[3])
