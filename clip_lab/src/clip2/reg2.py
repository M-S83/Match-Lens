"""second pass: more reference views (zoomed 6:16 view read by eye, plus frames already matched well, whose line position is carried over)"""
from reg import *
R=json.load(open(S+'reg0.json'));RF2={'00376066':((262,712),(1005,203),(795,343),0)}
q=lambda H,p:tuple(float(v) for v in cv2.perspectiveTransform(np.float32([[p]]),np.array(H))[0,0])
def pick(lo,hi,n):
    c=[(int(f),v) for f,v in R.items() if lo<=int(f)<hi and v[0]>=45];o=[]
    for t in np.linspace(lo,hi,n):
        if c:
            f,v=min(c,key=lambda a:abs(a[0]-t));
            if f not in [x[0] for x in o]:o.append((f,v))
    return o
for lo,hi,h,n in((0,2735000,0,5),(2735000,5767000,1,5)):
    for f,(i,r,H) in pick(lo,hi,n):
        if f'{f:08d}' in REF:continue
        RF2[f'{f:08d}']=tuple(q(H,p) for p in REF[r][:3])+(h,)
if __name__=='__main__':
    w,n=int(sys.argv[1]),int(sys.argv[2])
    KR={r:kp(r) for r in RF2};F=[f for f in sorted(R) if R[f][0]<18][w::n];o={};t0=time.time()
    if w==0:print('refs',list(RF2))
    for f in F:
        h=int(int(f)>=2735000);P,D=kp(f);best=(0,None,None)
        if D is None or len(P)<20:continue
        for r,(p,d) in KR.items():
            if RF2[r][3]!=h:continue
            M=[a for a,b in bf.knnMatch(D,d,k=2) if a.distance<.75*b.distance]
            if len(M)<12:continue
            H,i=cv2.findHomography(p[[a.trainIdx for a in M]],P[[a.queryIdx for a in M]],cv2.RANSAC,4)
            if H is not None and i.sum()>best[0]:best=(int(i.sum()),r,H.tolist())
        o[f]=best
    json.dump(o,open(S+f'x{w}.json','w'));print(w,len(o),'matched now',sum(v[0]>=18 for v in o.values()),round(time.time()-t0),'s')
