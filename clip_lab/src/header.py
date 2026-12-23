import json
from physics import *
T={t['id']:t for t in json.load(open('T1190.json'))}[20]; f=T['f']
for k in (1300,1302,1303,1304,1306,1309,1312,1318,1322): 
    if k in f: print(k,np.round(T['g'][f.index(k)],2),end=' ')
g0=np.mean([T['g'][f.index(k)] for k in (1302,1303,1304) if k in f],0); print('\ntake-off',g0.round(2))
# head contact point: ray through ball at contact, on the plane y = take-off depth moved on slightly
def H(y,uv=(150,387),k=1312): d=rays(uv,k)[0]; s=(y-C[1])/d[1]; return C+d*s
for y in (5,5.5,6,6.5): print('contact if depth y=%.1f:'%y,H(y).round(2))
P=lambda X,K:np.array([px(x,k)[0] for x,k in zip(X,K)])
OUT=[(1314,125,374),(1315,82,358),(1316,37,342),(1365,306,300),(1368,317,285),(1371,320,268),(1374,317,258)]
IN=[(1310,46,369),(1311,97,377),(1312,147,387)]
rg=np.random.default_rng(0)
def fout(O,yc,z=None):
    K=[o[0] for o in O];U=np.array([o[1:] for o in O],float);t=tsec(np.array(K))-tsec(1312)-.02;h=H(yc)
    r=lambda q:np.r_[(P(fly(np.r_[h,q],t),K)-U).ravel()/2]
    b=min((least_squares(r,q0,loss='soft_l1',max_nfev=60) for q0 in([-12,10,6],[-18,20,9],[-10,5,3])),key=lambda s:s.cost); return b,P(fly(np.r_[h,b.x],t),K)-U,h
y0=g0[1]
b,e,h=fout(OUT,y0+.3); tt=np.arange(0,4,.02);X=fly(np.r_[h,b.x],tt)
print('OUT v',b.x.round(1),'speed %.1f m/s'%np.linalg.norm(b.x),'rms %.1f px'%np.sqrt((e**2).mean()),e.round(1).tolist()); j=np.argmax(X[:,0]<-34); print('peak %.1f m'%X[:,2].max(),'crosses touchline t=%.2f at y=%.1f z=%.1f'%(tt[j],X[j,1],X[j,2]) if (X[:,0]<-34).any() else 'stays in')
R_=[]
for i in range(14):
    O=[(k,u+rg.normal(0,2),v+rg.normal(0,2)) for k,u,v in OUT]; bb,_,hh=fout(O,y0+.3+rg.normal(0,.5)); X=fly(np.r_[hh,bb.x],tt); R_.append((np.linalg.norm(bb.x),X[:,2].max()))
print('header speed range',np.percentile(R_,[2.5,50,97.5],axis=0).round(1).tolist())
def fin(I,yc,x0,yy):
    K=[o[0] for o in I];U=np.array([o[1:] for o in I],float);h=H(yc);t=tsec(np.array(K))
    def r(q): T0=q[3]; X=fly(np.r_[x0,yy,R,q[:3]],np.r_[T0-(tsec(1312)-t),T0]);return np.r_[(P(X[:-1],K)-U).ravel()/2,(X[-1]-h)/.1]
    return min((least_squares(r,q0,max_nfev=60,bounds=([0,-20,0,.6],[45,20,25,3])) for q0 in([20,4,8,1.4],[25,4,5,1.1])),key=lambda s:s.cost)
for yy in(.3,.8): 
    s=fin(IN,y0+.3,-33.7,yy);print('IN v',s.x.round(2),'speed %.1f'%np.linalg.norm(s.x[:3]),'cost %.1f'%s.cost,'struck at video t=%.2f'%(1312/30-s.x[3]))
