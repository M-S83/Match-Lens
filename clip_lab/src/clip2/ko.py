import cv2,json,os,numpy as np,sys
S=(__import__('os').environ.get('CLIP_LAB_DIR','.')+'/clip2/full/')
def feats(f):
    im=cv2.imread(S+'f/'+f+'.jpg');o=[]
    for c,p,x0,y0,x1,y1 in json.load(open(S+'d/'+f+'.json')):
        if c!=1 or p<.35 or y1-y0<16:continue
        h=y1-y0;w=x1-x0;t=im[int(y0+.18*h):int(y0+.48*h),int(x0+.25*w):int(x1-.25*w)+1]
        g=im[min(719,int(y1)):min(720,int(y1)+4),int(x0):int(x1)+1]
        if t.size<30:continue
        q=cv2.cvtColor(t,cv2.COLOR_BGR2HSV).reshape(-1,3).astype(float);H,s,v=q.T
        # standing on grass?
        L=t.reshape(-1,3).astype(float).max(1);gm=np.median(im[250:640:4,::8].max(2))
        yel=((H>18)&(H<36)&(s>110)&(v>80)).mean();whi=((s<80)&(v>gm+25)).mean()
        k='Y' if yel>.4 else 'W' if whi>.22 and np.percentile(L,80)>gm+35 else '?'
        o.append((k,(x0+x1)/2,y1,h))
    return o
def split(o,H,ref):
    H=np.array(H);q=lambda p:cv2.perspectiveTransform(np.float32([[p]]),H)[0,0]
    a,b,c=(q(p) for p in ref[:3]);n=np.array([-(b-a)[1],(b-a)[0]]);n/=np.linalg.norm(n);n=n if n[0]>0 else -n
    r=[]
    for k,x,y,h in o:
        if k in 'YW':
            r.append((k,float((np.array([x,y])-a)@n)/h,x,y))         # signed distance from the line in body heights
    m=.35;best=None
    for s in(1,-1):                                                  # s=1: yellow on the right
        bad=sum((d*s< -m) if k=='Y' else (d*s>m) for k,d,*_ in r);
        if best is None or bad<best[0]:best=(bad,s)
    Y=sum(k=='Y' for k,*_ in r);return best[0],Y,len(r)-Y,best[1],[float(v) for v in c]
if __name__=='__main__':
    from reg2 import REF,RF2;REF={**REF,**RF2}
    import glob
    reg={};[reg.update({f:v for f,v in json.load(open(p)).items() if v[0]>=reg.get(f,(0,))[0]}) for p in ['full/reg0.json']+sorted(glob.glob('full/x?.json'))];R=[];m=lambda s:'%d:%04.1f'%(s//60,s%60)
    for f,(n,r,H) in sorted(reg.items()):
        if n<18 or not os.path.exists(S+'d/'+f+'.json'):continue
        try:o=feats(f)
        except json.JSONDecodeError:continue
        z=split(o,H,REF[r])
        if -100<z[4][0]<1380 and 0<z[4][1]<900:R.append((int(f)/1000,n)+z)
    json.dump(R,open('full/ko.json','w'))
    print(len(reg),'registered;',len(R),'with the centre spot in view')
    for r in R:
        t=r[3]+r[4]
        if t>=8 and min(r[3],r[4])>=2 and r[2]<=max(1,.12*t):print(m(r[0]),'wrong side',r[2],'Y',r[3],'W',r[4],'yellow on','right' if r[5]>0 else 'left')
