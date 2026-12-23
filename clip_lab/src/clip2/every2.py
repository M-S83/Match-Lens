import numpy as np,json,sys,cv2
from concurrent.futures import ProcessPoolExecutor
from match2 import feat,pair
src=open('solve2.py').read();ns={}
exec("import numpy as np\n"+src[src.index('def rots'):src.index('assert')]+src[src.index('def und'):src.index('i0=min')],ns)
from scipy.optimize import least_squares
J=json.load(open('g1/cam_kf2.json'));ns['kk']=J['k'];cam={int(k):np.array(v) for k,v in J['cam'].items()};KF=sorted(cam)
def seg(a):
    k0,k1=a;f0,f1=feat(k0),feat(k1);o={}
    for k in range(k0+1,k1):
        f=feat(k);ms=[]
        for fk,r in((k0,pair((f0,f))),(k1,pair((f1,f)))):
            if len(r[2])>=20:ms.append((cam[fk],np.array(r[2])))
        u=(k-k0)/(k1-k0);v=cam[k0]*(1-u)+cam[k1]*u
        if not ms:o[k]=[*v,99];continue
        def res(w):
            e=[]
            for c,m in ms:z=np.zeros(len(m),int);e.append(np.clip(ns['warp'](np.array([c,w]),z,z+1,m[:,:2])-m[:,2:],-100,100))
            return np.concatenate(e).ravel()
        s=least_squares(res,v,loss='soft_l1',x_scale=[.01,.01,.01,.1]);e=res(s.x).reshape(-1,2);o[k]=[*s.x,float(np.median(np.hypot(*e.T)))]
    return o
if __name__=='__main__':
    P=list(zip(KF[:-1],KF[1:]));w,n=int(sys.argv[1]),int(sys.argv[2]);o={}
    for a in P[w::n]:o.update(seg(a))
    json.dump(o,open(f'g1/ev{w}.json','w'));e=np.array([v[4] for v in o.values()]);print(w,len(o),'median err %.2f max %.2f'%(np.median(e),e.max()))
