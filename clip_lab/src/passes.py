"""which passes were on? time race between ball and opponents, for ground passes and lofted passes, to feet or led into the run.
margin = seconds the best version of the pass beats the nearest opponent by. positions jittered to give a chance, not a yes/no."""
import numpy as np
from tactics import PL,ballpos
REACT,VMAX,ACC,REACH=.25,7.5,6.0,.8  # reaction s, top speed m/s, acceleration m/s2, leg reach m
def run_t(d): return np.where(d<VMAX**2/2/ACC,np.sqrt(2*d/ACC),VMAX/ACC+(d-VMAX**2/2/ACC)/VMAX)
SPD=np.array([8,11,14,17,20.]);DEC=1.2;G=9.81
def t_arrive(pts,p,v,react=REACT,reach=REACH):
    """time for player(s) p,v (n,2) to reach pts (m,2)->(n,m). keeps drifting at v during reaction"""
    q=p+v*(react+.25); d=np.linalg.norm(pts[None]-q[:,None],axis=-1); d0=np.linalg.norm(pts[None]-p[:,None],axis=-1)
    return np.where(d0<=reach,0,react+run_t(np.maximum(d-reach,0)))
def ground_pass(b,tg,E,Ev,rp,rv):
    L=np.linalg.norm(tg-b); best=-9
    if L<2.5: return best
    s=np.linspace(.8,L,max(12,int(L*1.5))); pts=b+(tg-b)*(s/L)[:,None]; to=t_arrive(pts,E,Ev).min(0); tr=t_arrive(tg[None],rp[None],rv[None],.15,.8)[0,0]
    for v0 in SPD:
        disc=v0*v0-2*DEC*s
        if disc[-1]<9: continue                       # still moving at 3 m/s or more on arrival
        if disc[-1]>17**2: continue
        tb=(v0-np.sqrt(disc))/DEC; m=(to-tb).min(); m=min(m,to[-1]-max(tr,tb[-1])); 
        if tr-tb[-1]>.25: m=min(m,.25-(tr-tb[-1]))    # receiver late
        best=max(best,m)
    return best
def loft(b,tg,E,Ev,rp,rv):
    L=np.linalg.norm(tg-b); best=-9
    if L<15 or L>50: return best
    if np.linalg.norm(E-b,axis=1).min()<1.5: return best   # no room to clip it
    tr=t_arrive(tg[None],rp[None],rv[None],.15,.8)[0,0]
    for a in np.radians([25,35,45]):
        v0=np.sqrt(L*1.12*G/np.sin(2*a))                    # 12% for drag
        if v0>27: continue
        T=2*v0*np.sin(a)/G; t=np.linspace(0,T,40); z=v0*np.sin(a)*t-G*t*t/2; pts=b+(tg-b)*(t/T)[:,None]; low=(z<2.3)&(t>.05)
        to=t_arrive(pts,E,Ev).min(0); m=(to-t)[low].min(); m=min(m,to[-1]-max(tr,T)-.25)  # .25 s to bring it under control
        if tr-T>.25: m=min(m,.25-(tr-T))
        best=max(best,m)
    return best
def options(k,i,n=60,seed=0,sd=.35,ball=None):
    R=np.random.default_rng(seed); me=next(q for q in PL[k] if q['id']==i); b0=np.array(ballpos(k) if ball is None else ball,float); O=[q for q in PL[k] if q['team']!=me['team']]
    E0=np.array([q['p'] for q in O]);Ev=np.array([q['v'] for q in O]); out={}
    for q in PL[k]:
        if q['team']!=me['team'] or q['id']==i: continue
        def ev(e,p,b):
            tg=lambda l:np.clip(p+q['v']*l,[-33.7,.5],[33.7,104.5])   # keep the target on the pitch
            pick=lambda c:next((x for x in c if x[0]>.1),max(c,key=lambda x:x[0]))   # nearest to feet that works, else the best
            return pick([(ground_pass(b,tg(l),e,Ev,p,q['v']),l,'ground',tg(l)) for l in(0,.5,1.)]),pick([(loft(b,tg(l),e,Ev,p,q['v']),l,'loft',tg(l)) for l in(0,.7,1.4)])
        g,f=ev(E0,q['p'],b0); w=g if g[0]>=.0 or g[0]>=f[0]-.0 else f
        pr=np.mean([max(x[0] for x in ev(E0+R.normal(0,sd,E0.shape),q['p']+R.normal(0,sd,2),b0+R.normal(0,.15,2)))>0 for _ in range(n)])
        out[q['id']]=dict(m=max(g[0],f[0]),kind=w[2],lead=w[1],prob=float(pr),L=float(np.linalg.norm(q['p']-b0)),target=w[3],ground=g[0],loft=f[0])
    return out
def gap(b,q,E):
    d=q-b;L=np.linalg.norm(d);u=d/L;return min(np.linalg.norm((e-b)-np.clip((e-b)@u,0,L)*u) for e in E)
if __name__=='__main__':
    for n,k,i,r in(('keeper pass -> 4',87,1,4),('#31 pass -> 11',176,4,11),('midfielder 9.0s',270,6,None),('midfielder 9.7s',291,6,None),('loses it',300,6,None),('City -> 30',328,13,30)):
        me=next(q for q in PL[k] if q['id']==i);E=[q['p'] for q in PL[k] if q['team']!=me['team']]; print('\n',n)
        for j,o in sorted(options(k,i).items(),key=lambda x:-x[1]['prob']): print('   %3d len %2.0f  on %3.0f%%  ground %5.2f loft %5.2f  %s lead %.1f | old gap %.1f %s %s'%(j,o['L'],100*o['prob'],o['ground'],o['loft'],o['kind'],o['lead'],(g:=gap(me['p'],next(q['p'] for q in PL[k] if q['id']==j),E)),'GREEN' if g>=2.5 else 'red','<== played' if j==r else ''))
