import json,numpy as np,sys
from geom import *
from scipy.signal import savgol_filter
def dom(t): return max(t['kit'],key=t['kit'].get) if t['kit'] else None
def stitch(T,maxgap=60):
    T=sorted(T,key=lambda t:t['f'][0]); ch=True
    while ch:
        ch=False;best=None
        for a in T:
            for b in T:
                g=b['f'][0]-a['f'][-1]
                if a is b or not -8<=g<=maxgap or b['f'][-1]<=a['f'][-1] or dom(a)!=dom(b): continue
                n=min(8,len(a['f']));m=min(8,len(b['f']))
                va=(np.array(a['g'][-1])-a['g'][-n])/max(a['f'][-1]-a['f'][-n],1);vb=(np.array(b['g'][m-1])-b['g'][0])/max(b['f'][m-1]-b['f'][0],1)
                gap=np.array(b['g'][0])-a['g'][-1]; e=min(np.linalg.norm(gap-va*g*.7),np.linalg.norm(gap-(va+vb)/2*g),np.linalg.norm(gap))
                g=max(g,0)
                if np.linalg.norm(gap)<2.+9.5*g/30 and e<2.1+2.*g/30 and (best is None or e<best[0]): best=(e,a,b)
        if best:
            _,a,b=best; q=sum(f<=a['f'][-1] for f in b['f']); a['f']+=b['f'][q:];a['g']+=b['g'][q:];a['b']+=b['b'][q:]
            for k,v in b['kit'].items(): a['kit'][k]=a['kit'].get(k,0)+v
            a.setdefault('joined',[a['id']]).append(b['id']); T.remove(b); ch=True
    return T
def smooth(t,win=13):
    """position (m) and speed (m/s) per video frame, computed on the true 25 fps clock (win 13 = 0.5 s)"""
    f=np.array(t['f']);g=np.array(t['g']);F=np.arange(f[0],f[-1]+1);m=~isdup(f)
    if m.sum()<2: m[:]=True
    J=np.arange(np.round(tsec(f[0])*25),np.round(tsec(f[-1])*25)+1)/25; G=np.c_[np.interp(J,tsec(f[m]),g[m,0]),np.interp(J,tsec(f[m]),g[m,1])]
    if len(J)<win: P=G;S=np.zeros(len(J))
    else: P=savgol_filter(G,win,2,axis=0);S=np.hypot(*savgol_filter(G,win,2,deriv=1,delta=.04,axis=0).T)
    tf=tsec(F); return F,np.c_[np.interp(tf,J,P[:,0]),np.interp(tf,J,P[:,1])],np.interp(tf,J,S)
if __name__=='__main__':
    T=stitch(json.load(open(sys.argv[1]))); T=[t for t in T if len(t['f'])>=.6*(t['f'][-1]-t['f'][0]+1) or len(t['f'])>60]  # short flickering tracks are duplicates
    json.dump(T,open(sys.argv[2],'w')); print(len(T))
    for t in T:
        F,P,S=smooth(t); print(t['id'],t.get('joined',''),t['f'][0],t['f'][-1],'%d%%'%(100*len(t['f'])/len(F)),dom(t),P[0].round(1).tolist(),P[-1].round(1).tolist(),'peak m/s %.1f'%np.percentile(S,98))
