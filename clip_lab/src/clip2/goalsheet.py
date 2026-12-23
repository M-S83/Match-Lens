import cv2,numpy as np,sys
from geo_g2 import px,LH,W
B='../g2/frames/';q=px([[-LH,W/2-3.66,2.44]],396)[0];x,y=int(q[0]),int(q[1]);T=cv2.imread(B+'00396.jpg',0)[y-20:y+60,x-60:x+120]
def sheet(ks,out,w=370,h=215,s=2,dx=-110,dy=-10,n=4):
    r=[]
    for k in ks:
        im=cv2.imread(B+f'{k:05d}.jpg');m=cv2.matchTemplate(cv2.cvtColor(im,6),T,cv2.TM_CCOEFF_NORMED);l=cv2.minMaxLoc(m)[3];a,b=l[0]+60,l[1]+20
        x0=int(np.clip(a+dx,0,1280-w));y0=int(np.clip(b+dy,0,720-h));c=cv2.resize(im[y0:y0+h,x0:x0+w],None,fx=s,fy=s,interpolation=cv2.INTER_CUBIC);cv2.putText(c,str(k),(6,28),0,.9,(0,0,255),2);r.append(c)
    r+=[r[-1]*0]*(-len(r)%n);cv2.imwrite(out,np.vstack([np.hstack(r[i:i+n]) for i in range(0,len(r),n)]))
if __name__=='__main__':
    sheet(range(388,412),'../g2/z4.jpg');sheet(range(412,436),'../g2/z5.jpg');sheet(range(436,476,2),'../g2/z6.jpg')
