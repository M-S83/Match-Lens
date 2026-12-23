# marking picture at the corner: positions in the box and nearest opponent, at the estimated kick and at the header
import json;from geom import *;from stitch import smooth,dom
T=json.load(open('T1190.json'))
for k in (1278,1296,1312):
    A=[]
    for t in T:
        F,P,S=smooth(t);d=dom(t)
        if d in('navy','sky') and F[0]<=k<=F[-1]: i=k-F[0]; A.append((d,t['id'],P[i],S[i]))
    # merge duplicates
    U=[]
    for a in A:
        if not any(a[0]==b[0] and np.linalg.norm(a[2]-b[2])<.5 for b in U): U.append(a)
    box=[a for a in U if abs(a[2][0])<20.2 and a[2][1]<16.5]; c=[a for a in box if a[0]=='navy'];m=[a for a in box if a[0]=='sky']
    print('%.1fs'%(k/30),'Chelsea outfield in box',len(c),'City in box',len(m));
    for a in m: d=sorted((round(float(np.linalg.norm(a[2]-b[2])),1),b[1]) for b in c); print('   City',a[1],a[2].round(1),'%.1f m/s'%a[3],'nearest Chelsea',d[:2])
