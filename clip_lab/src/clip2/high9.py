"""#9's high ball: one flight fitted to the picture on the way up and on the way down (out of shot in between)"""
from geo_g2 import *
from scipy.optimize import least_squares
B9={145:(1066,351),146:(1060,333),148:(1030,251),149:(1021,233),150:(1008,198),151:(996,162),152:(984,140),153:(974,107),154:(958,74),155:(952,58),156:(940,31),225:(794,7),226:(778,36),227:(772,53),228:(754,81),229:(740,109),230:(731,122),231:(714,154),232:(701,183),233:(692,199),234:(675,232),235:(655,264),236:(646,281),237:(622,315),238:(600,349),239:(590,366)}
K=np.array(sorted(B9));U=np.array([B9[k] for k in K],float)
def fly(v,ts,kd,sp=0.,wind=(0,0)):
    """drag relative to moving air; steps of 1/90 s"""
    p,u=np.array(v[:3],float),np.array(v[3:6],float);h=1/90;n=int(round(max(ts)/h))+1;o=np.empty((n+1,3));o[0]=p;wx,wy=wind
    def f(u):
        a,b,c=u[0]-wx,u[1]-wy,u[2];s=kd*(a*a+b*b+c*c)**.5;return np.array([-s*a-sp*b,-s*b+sp*a,-9.81-s*c])
    for i in range(n):a=f(u);m=u+a*h/2;p=p+m*h;u=u+f(m)*h;o[i+1]=p
    q=np.array(ts)/h;i=q.astype(int).clip(0,n-1);return o[i]+(o[i+1]-o[i])*(q-i)[:,None]
def res(v,kd,K_=K,U_=U):P=fly(v,(K_-145)/30,kd,v[6],v[7:9]);return np.array([px(P[i],int(k))[0]-U_[i] for i,k in enumerate(K_)])
G9=ground((1060,445),146)[0]
def fit(kd,wind=True,sw=4.):
    f=lambda v:np.r_[res(np.r_[v[:7],v[7:] if wind else [0,0]],kd).ravel(),(v[:2]-G9)/.6*2,v[6]/.3,v[7:]/sw]
    s=least_squares(f,[*G9,1.2,-6,-3,15,0,0,0],loss='soft_l1',f_scale=2,x_scale=[1,1,1,3,3,3,.2,3,3],max_nfev=40);return s.x if wind else np.r_[s.x[:7],0,0]
if __name__=='__main__':
    print('white #9 on the ground at 146:',G9.round(1));kd,w,sw=float(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]);v=fit(kd,w,sw);r=res(v,kd);e=np.hypot(*r.T);P=fly(v,np.linspace(0,95/30,300),kd,v[6],v[7:9])
    print('kd',kd,'wind',v[7:9].round(1),'miss median %.1f max %.1f px'%(np.median(e),e.max()),'start',P[0].round(1),'speed %.0f km/h'%(3.6*np.linalg.norm(v[3:6])),'top %.1f m'%P[:,2].max(),'at 240',P[-1].round(1),'spin %.2f'%v[6],'length %.1f'%np.linalg.norm(P[-1][:2]-P[0][:2]))
    if w and kd==.012:print(np.c_[K,r.round(1)].tolist())
