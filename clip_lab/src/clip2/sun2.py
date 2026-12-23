import io,contextlib
s=open('shot2c.py').read()
with contextlib.redirect_stdout(io.StringIO()):exec(s[:s.index("for cd in(.005")])
from check2 import height
def fixed(cd,sun):
    tb=[(k-T0)/FPS for k in B];ts=[(k-T0)/FPS for k in S]
    def r(v):
        pb=path(v,tb,cd);ps=path(v,ts,cd)
        return np.r_[np.array([px(p,k)[0]-U[k] for p,k in zip(pb,B)]).ravel(),np.array([px([p[0]+p[2]*sun[0],p[1]+p[2]*sun[1],0],k)[0]-SH[k] for p,k in zip(ps,S)]).ravel(),(v[2]-.35)*5]
    return least_squares(r,(-26,26,.2,-26,9,4),loss='soft_l1',f_scale=2,x_scale=[1,1,.3,5,5,2])
u=fit(.012,B,S).x;print('free fit sun vector',u[6:8].round(2))
for el,az in((25,(.7,-.72)),(31,(.7,-.72)),(35,(.7,-.72)),(31,(.5,-.87)),(31,(.87,-.5))):
    sun=np.array(az)/np.tan(np.radians(el));x=fixed(.012,sun);report(f'sun {el} dir {az}',.012,type('o',(),dict(x=np.r_[x.x,sun],fun=x.fun))(),len(B))
# height direct from ball+shadow with fixed sun, no gravity at all: P = S + h*(sx,sy,1) closest to the ball ray
for el in(25,31,35):
    sun=np.array([.7,-.72])/np.tan(np.radians(el));o=[]
    for k in S:
        if k not in U:continue
        g=np.r_[ground(SH[k],k)[0],0];m=np.array([-sun[0]*0+sun[0],sun[1],0])  # shadow = P + h*sun  =>  P = S - h*sun
        a=np.array([-sun[0],-sun[1],1.]);d=rays(U[k],k)[0];M=np.c_[a,-d];q,*_=np.linalg.lstsq(M,C-g,rcond=None);p=g+q[0]*a;o.append([k,*p,np.linalg.norm(p-(C+q[1]*d))])
    o=np.array(o);T=o[:,0]/30;v=[np.polyfit(T,o[:,i],1)[0] for i in(1,2)];print(f'no-physics, sun {el}: horizontal speed {3.6*np.hypot(*v):.0f} km/h; heights',o[:,3].round(2).tolist(),'miss (m)',o[:,4].round(2).mean().round(2))
