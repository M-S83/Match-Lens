import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R
W,H=1280,720
# world: x right (as seen), y away from the near goal line, z up; metres
L=105.;HW=34.
A={390:[((-7.312,16.5,0),(383,342)),((7.312,16.5,0),(978,354)),((-9.16,5.5,0),(215,526)),((9.16,5.5,0),(1139,548)),((-9.16,0,0),(150,652)),((9.16,0,0),(1199,682)),((-3.66,0,2.44),(457,524)),((3.66,0,2.44),(888,535)),((-9.15,52.5,0),(451,37)),((9.15,52.5,0),(921,47))],
60:[((-20.16,16.5,0),(147,505)),((-7.312,16.5,0),(640,531)),((7.312,16.5,0),(1250,573)),((-9.16,5.5,0),(473,704)),((-9.15,52.5,0),(718,240)),((9.15,52.5,0),(1188,262)),((-34,52.5,0),(125,218)),((-20.16,88.5,0),(596,107)),((-20.16,105,0),(637,70)),((-9.16,105,0),(808,76))]}
def rot(p,t,r):
    # camera looks along +y; pan about z, tilt down, roll
    base=np.array([[1,0,0],[0,0,-1],[0,1,0]],float)
    return R.from_euler('z',r).as_matrix()@R.from_euler('x',t).as_matrix()@base@R.from_euler('z',p).as_matrix()
def proj(X,C,p,t,r,f,k=0):
    q=(np.asarray(X,float)-C)@rot(p,t,r).T
    x=q[:,:2]/q[:,2:3]; d=(x**2).sum(1,keepdims=True); x=x*(1+k*d)
    return x*f+[W/2,H/2],q[:,2]
if __name__=='__main__':
    ks=list(A)
    def res(v,full=False):
        out=[]
        for i,k in enumerate(ks):
            X,u=map(np.array,zip(*A[k])); P,_=proj(X,v[:3],*v[4+4*i:7+4*i],v[7+4*i]*1000,v[3]); out.append(P-u)
        return out if full else np.concatenate(out).ravel()
    best=None
    for h in (20,35):
        for d in (-30,-60):
            for t in (.3,.5):
                v0=[0,d,h,0]+[0,t,0,1.5]*2
                s=least_squares(res,v0,loss='soft_l1',f_scale=3,x_scale=[10,10,10,.1]+[.1,.1,.05,.3]*2,max_nfev=2000)
                if best is None or s.cost<best.cost: best=s
    v=best.x; print('C',v[:3].round(2),'k',v[3].round(4)); 
    for i,k in enumerate(ks): print(k,v[4+4*i:8+4*i].round(4)); print(res(v,True)[i].round(1).tolist())
