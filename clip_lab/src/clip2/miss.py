"""draw the team-mates the pass model left out (red) and the ones it used (green)"""
import numpy as np,cv2,passes2 as a,passes_g2 as b
M=[(a,'g1','Y',546,[-16.5,39.1]),(a,'g1','Y',550,[-12.5,34]),(a,'g1','Y',558,[-20.2,42.6]),(a,'g1','Y',594,[-22.2,35.8]),(a,'g1','Y',626,[-30.4,26.1]),(a,'g1','Y',630,[-30,28.6]),(b,'g2','W',136,[-44.9,38.9]),(b,'g2','W',144,[-48.7,49.7])]
r=[]
for p,g,t,k,q in M:
    im=cv2.imread(f'{g}/frames/{k:05d}.jpg');im=cv2.resize(im,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC);f=lambda x:tuple(int(v*2) for v in p.px([[x[0],x[1],0]],k)[0])
    for e in p.frame(k):
        c=(0,255,0) if e['team']==t else (255,120,0);u=f(e['p']);cv2.circle(im,u,7,c,2);cv2.putText(im,str(e['id']),(u[0]+8,u[1]+18),0,.7,c,2)
    u=f(q);cv2.circle(im,u,12,(0,0,255),3);x=int(np.clip(u[0]-450,0,2560-900));y=int(np.clip(u[1]-330,0,1440-500));c=im[y:y+500,x:x+900].copy();cv2.putText(c,f'{g} {k}',(8,30),0,1,(0,0,255),2);r.append(c)
cv2.imwrite('g2/miss.jpg',np.vstack([np.hstack(r[i:i+2]) for i in range(0,8,2)]))
