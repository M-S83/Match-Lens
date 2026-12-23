import io,contextlib
s=open('shot2b.py').read()
with contextlib.redirect_stdout(io.StringIO()):exec(s[:s.index('fl=[')])
exec(s[s.index('fl=['):s.index('def fit')])
SH={640:(987.6,403),642:(951.9,412.3),644:(909.4,415.6),650:(793.3,402.5),652:(757,390.7),654:(730.7,380.6),656:(707.3,369.8),658:(679,352.3),660:(662.9,340),662:(646,327.5),664:(629.9,313.4)}
# image scale correction at close zoom: anchor to the goal frame itself in 661 (known 7.44 x 2.5 m)
gp={'LB':(286,281),'LT':(289,157),'RT':(590,168),'RB':(590,285)};X=np.array([[-LH,W/2-3.72,0],[-LH,W/2-3.72,2.5],[-LH,W/2+3.72,2.5],[-LH,W/2+3.72,0]])
print('goal frame drawn vs seen (px):',(px(X,661)-np.array(list(gp.values()))).round(1).tolist())
B=[k for k in U if 642<=k<=666 and k not in(646,648)];S=[k for k in SH if k>=642]
print('shadow path on the ground:',{k:ground(SH[k],k)[0].round(1).tolist() for k in SH})
def fit(cd,B,S,x0=(-29,27.7,.2,-20,7,4,1,1)):
    tb=[(k-T0)/FPS for k in B];ts=[(k-T0)/FPS for k in S]
    def r(v):
        pb=path(v,tb,cd);ps=path(v,ts,cd);sun=np.array([v[6],v[7]])
        a=[px(p,k)[0]-U[k] for p,k in zip(pb,B)];b=[px([p[0]+p[2]*sun[0],p[1]+p[2]*sun[1],0],k)[0]-SH[k] for p,k in zip(ps,S)]
        return np.r_[np.array(a).ravel(),np.array(b).ravel(),(v[2]-.35)*5]
    return least_squares(r,x0,loss='soft_l1',f_scale=2,x_scale=[1,1,.3,5,5,2,.5,.5])
def report(tag,cd,s,n):
    v=s.x;e=s.fun[:-1].reshape(-1,2);d=np.hypot(*e.T);q=path(v,np.arange(0,1.2,1/300),cd);b=np.where(q[8:,2]<.11)[0];i=b[0]+8 if len(b) else 359
    el=np.degrees(np.arctan(1/np.hypot(*v[6:8])));print(f'{tag} drag {cd}: from {v[:3].round(1)} launch {3.6*np.linalg.norm(v[3:6]):.0f} km/h, avg {3.6*np.linalg.norm(q[i,:2]-v[:2])/(i/300):.0f}, peak {q[:i,2].max():.2f} m, lands f{T0+i/10:.1f} {q[i,:2].round(1)}, sun {el:.0f} deg, err ball {d[:n].mean():.1f} shadow {d[n:].mean():.1f} px')
    return v
for cd in(.005,.012,.02):v=report('both',cd,fit(cd,B,S),len(B))
print('leave-out checks');rng=np.random.default_rng(0);o=[]
for t in range(12):
    b=sorted(rng.choice(B,len(B)-3,False));c=sorted(rng.choice(S,len(S)-3,False));w=fit(.012,b,c,v).x;o.append([3.6*np.linalg.norm(w[3:6]),w[0],w[1]])
print('launch speed range %.0f-%.0f km/h'%(min(a[0] for a in o),max(a[0] for a in o)),'start x',np.ptp([a[1] for a in o]).round(1),'y',np.ptp([a[2] for a in o]).round(1))
