import json;from geom import *;from stitch import smooth,dom
rg=np.random.default_rng(0)
for t in json.load(open('T0.json')):
    if dom(t) in(None,'yellow') or len(t['f'])<200: continue
    F,P,S=smooth(t);u=~isdup(F);p=P[u];d=np.linalg.norm(np.diff(p,axis=0),axis=1).sum();s=S[u];top=np.convolve(s,np.ones(5)/5,'valid').max()
    raw=np.array(t['g']);res=raw-np.c_[np.interp(t['f'],F,P[:,0]),np.interp(t['f'],F,P[:,1])]
    print(t['id'],dom(t),'%.1fs'%(len(s)/25),'dist %.0f m'%d,'top (0.2s) %.1f m/s = %.0f km/h'%(top,top*3.6),'fast>5.5: %.1fs'%((s>5.5).sum()/25),'foot jitter %.2f m'%res.std(0).mean())
