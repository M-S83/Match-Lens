"""key frames with every tracked player ringed, to spot anyone untracked by eye"""
import sys,json,os,cv2,numpy as np
w,ks=sys.argv[1],[int(x) for x in sys.argv[2].split(',')];BB=(__import__('os').environ.get('CLIP_LAB_DIR','.')+'/');s=json.load(open(BB+f'clip2/brain/{w}.json'))['frames']
if w=='c1':os.chdir(BB+'work');sys.path.insert(0,'.');import geom;px_=geom.px;fp=geom.B+'frames/%05d.jpg'
else:m=__import__('passes2' if w=='g1' else 'passes_g2');px_=m.px;fp=w+'/frames/%05d.jpg'
r=[]
for k in ks:
    im=cv2.imread(fp%k);f=s[str(min((int(a) for a in s),key=lambda a:abs(a-k)))]
    for q in f['pl']:
        u=px_([[*q['p'],0]],k)[0];h=px_([[*q['p'],1.8]],k)[0]
        if np.abs(u).max()<2500:cv2.rectangle(im,(int(u[0]-(u[1]-h[1])*.25),int(h[1])),(int(u[0]+(u[1]-h[1])*.25),int(u[1])),(0,0,255) if q['team'] in('W','CHE') else (255,0,255),2)
    cv2.putText(im,str(k),(8,80),0,1.3,(0,0,255),3);r.append(im)
cv2.imwrite(BB+f'rev/f5/eyes_{w}.jpg',np.vstack([np.hstack(r[i:i+2]) for i in range(0,len(r),2)]))
