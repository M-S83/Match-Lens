from header import *
print('-----')
def fly2(p0,v0,t,mu,e,n=6):
    p=np.array(p0,float);v=np.array(v0,float);o=[];tc=0
    for T_ in t:
        m=max(1,int((T_-tc)/.01));h=(T_-tc)/m
        for _ in range(m):
            a=np.array([0,0,-9.81])-KD*np.linalg.norm(v)*v;p=p+v*h+.5*a*h*h;v=v+a*h
            if p[2]<R and v[2]<0:p[2]=R;v=np.array([v[0]*mu,v[1]*mu,-v[2]*e])
        o.append(p.copy());tc=T_
    return np.array(o)
K=[o[0] for o in OUT];U=np.array([o[1:] for o in OUT],float);t0=tsec(np.array(K))-tsec(1312)
S_=[]
for bounce in (True,False):
    def r(q): return np.r_[(P(fly2(H(q[3]),q[:3],t0-q[4],q[5],q[6] if bounce else .0),K)-U).ravel()/2,(q[3]-4.9)/.5,(q[5]-.7)/.12,(q[6]-.6)/.1]
    for q0 in ([-16,12,6],[-21,11,2],[-12,14,9],[-18,16,4]):
        s=least_squares(r,q0+[4.9,.02,.7,.6],bounds=([-40,-20,-15,3.9,-.03,.3,.2],[0,40,25,6.2,.06,1,.9]),max_nfev=80)
        e=r(s.x)[:14]*2; S_.append((np.sqrt((e**2).mean()),np.linalg.norm(s.x[:3]),s.x.round(2).tolist()))
for x in sorted(S_)[:6]: print('rms %.1f speed %.1f'%x[:2],x[2])
