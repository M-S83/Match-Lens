import cv2,json,os,numpy as np,sys,time
cv2.setNumThreads(1);S=(__import__('os').environ.get('CLIP_LAB_DIR','.')+'/clip2/full/')
REF={'00000033':((140,718),(799,265),(643,361),0),'02740330':((45,718),(740,250),(609,350),1),'05604627':((0,610),(636,180),(496,274),1)}
sf=cv2.SIFT_create(1500,contrastThreshold=.02);cl=cv2.createCLAHE(3,(8,8))
def kp(f,mask=True):
    g=cl.apply(cv2.imread(S+'f/'+f+'.jpg',0));m=np.full(g.shape,255,np.uint8);m[655:,40:210]=0
    k,d=sf.detectAndCompute(g,m);return np.float32([a.pt for a in k]),d
bf=cv2.BFMatcher()
if __name__=='__main__':
    w,n=int(sys.argv[1]),int(sys.argv[2]);RF={r:kp(r) for r in REF}
    F=sorted(x[:-4] for x in os.listdir(S+'f'));F=F[::2] if len(sys.argv)<4 else F[1::2];o={};out=S+f'reg{w}{"b" if len(sys.argv)>3 else ""}.json';t0=time.time()
    for f in F[w::n]:
        h=0 if int(f)<2735000 else 1;P,D=kp(f);best=(0,None,None)
        if D is None or len(P)<20:continue
        for r,(p,d) in RF.items():
            if REF[r][3]!=h:continue
            M=[a for a,b in bf.knnMatch(D,d,k=2) if a.distance<.75*b.distance]
            if len(M)<12:continue
            H,i=cv2.findHomography(p[[a.trainIdx for a in M]],P[[a.queryIdx for a in M]],cv2.RANSAC,4)
            if H is not None and i.sum()>best[0]:best=(int(i.sum()),r,H.tolist())
        o[f]=best
    json.dump(o,open(out,'w'));print(w,len(o),'matched>=18:',sum(v[0]>=18 for v in o.values()),round(time.time()-t0),'s')
