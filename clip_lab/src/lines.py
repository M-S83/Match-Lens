import numpy as np,cv2
def pitch_lines(L=105.,HW=34.,step=.25):
    S=[]
    def seg(a,b,n): 
        k=max(2,int(np.hypot(b[0]-a[0],b[1]-a[1])/step)); t=np.linspace(0,1,k)[:,None]; S.append((n,np.c_[np.array(a)*(1-t)+np.array(b)*t,np.zeros(k)]))
    def arc(c,r,a0,a1,n):
        t=np.linspace(a0,a1,int(abs(a1-a0)*r/step)); S.append((n,np.c_[c[0]+r*np.cos(t),c[1]+r*np.sin(t),0*t]))
    seg((-HW,0),(HW,0),'goal_near');seg((-HW,L),(HW,L),'goal_far');seg((-HW,0),(-HW,L),'touch_l');seg((HW,0),(HW,L),'touch_r');seg((-HW,L/2),(HW,L/2),'half')
    for s,y0 in((1,0),(-1,L)):
        n='near' if s>0 else 'far'
        for w,d,m in((20.16,16.5,'box'),(9.16,5.5,'six')):
            seg((-w,y0+s*d),(w,y0+s*d),m+'_'+n);seg((-w,y0),(-w,y0+s*d),m+'L_'+n);seg((w,y0),(w,y0+s*d),m+'R_'+n)
        a=np.arccos(5.5/9.15); m=np.pi/2*s; arc((0,y0+s*11),9.15,m-a,m+a,'arc_'+n)
    arc((0,L/2),9.15,0,2*np.pi,'circle')
    return S
OV=np.ones((720,1280),np.uint8); OV[20:140,128:356]=0; OV[600:692,1080:1148]=0
def line_mask(im):
    lab=cv2.cvtColor(im,cv2.COLOR_BGR2HSV); g=((lab[...,0]>28)&(lab[...,0]<60)&(lab[...,1]>70)).astype(np.uint8)
    pitch=cv2.morphologyEx(g,cv2.MORPH_CLOSE,np.ones((25,25),np.uint8)); pitch=cv2.erode(pitch,np.ones((5,5),np.uint8))
    y=im.min(2) # white: every channel lifts (blue especially)
    th=cv2.morphologyEx(y,cv2.MORPH_TOPHAT,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13)))
    m=((th>22)&(pitch>0)&(OV>0)).astype(np.uint8)
    n,l,st,_=cv2.connectedComponentsWithStats(m,connectivity=8)
    keep=np.zeros(n,bool); keep[1:]=(np.maximum(st[1:,2],st[1:,3])>22)
    return keep[l].astype(np.uint8)
