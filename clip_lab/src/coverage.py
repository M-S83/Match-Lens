# goal mouth as seen from the ball: opening angle, distance, share blocked by the keeper's lifted body
import json,numpy as np,cv2
S=json.load(open('r3d/scene.json')); gk=[p for p in S['players'] if p['kit']=='red'][0]
B_=[(5,7,.06),(7,9,.06),(6,8,.06),(8,10,.06),(11,13,.09),(13,15,.07),(12,14,.09),(14,16,.07),(5,6,.09),(11,12,.12),(5,11,.16),(6,12,.16),(5,12,.16)]
def cover(b,J,scale=1.):
    sc=100;M=np.zeros((244,732),np.uint8); b=np.array([b[0],b[1],max(b[2],.11)])
    def pr(p): s=b[1]/(b[1]-p[1]) if p[1]<b[1]-.05 else None; return None if s is None else (b+(p-b)*s,s)
    segs=[(J[a],J[c],r) for a,c,r in B_]+[(J[0],J[0],.13)]
    for p,q,r in segs:
        u,w=pr(p),pr(q)
        if u is None or w is None: continue
        f=lambda X:(int((X[0]+3.66)*sc),int((2.44-X[2])*sc)); cv2.line(M,f(u[0]),f(w[0]),1,max(1,int(2*r*scale*(u[1]+w[1])/2*sc)))
    return M.mean()
print('  time  dist  angle  gk-ball  covered (body x0.8..x1.2)')
for k,b,j in zip(S['k'],S['ball'],gk['j']):
    if j is None or k%6 not in(0,3) or k>392: continue
    J=np.array(j);v=[np.array([x,0])-b[:2] for x in(-3.66,3.66)];ang=np.degrees(np.arccos(v[0]@v[1]/np.linalg.norm(v[0])/np.linalg.norm(v[1])))
    print('%.2f %6.1f %6.1f %6.1f   %s'%(k/30,np.hypot(*b[:2]),ang,np.linalg.norm(J[11:13,:2].mean(0)-b[:2]),[round(100*cover(b,J,s)) for s in(.8,1,1.2)]))
