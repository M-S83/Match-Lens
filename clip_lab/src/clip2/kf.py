"""contact sheet from the 2 s keyframes: kf.py out start-end start-end ... (m:ss)"""
import sys,os,cv2,numpy as np
S=(__import__('os').environ.get('CLIP_LAB_DIR','.')+'/clip2/full/');F=sorted(x[:-4] for x in os.listdir(S+'f'));T=np.array([int(x) for x in F])/1000
s=lambda a:int(a.split(':')[0])*60+float(a.split(':')[1]);R=[]
for a in sys.argv[2:]:
    p,q=a.split('-')
    for i in np.where((T>=s(p)-.5)&(T<=s(q)+.5))[0]:
        im=cv2.resize(cv2.imread(S+'f/'+F[i]+'.jpg'),(480,270),interpolation=cv2.INTER_AREA);cv2.putText(im,'%d:%02d'%(T[i]//60,T[i]%60),(5,24),0,.8,(0,0,255),2);R.append(im)
R+=[np.zeros_like(R[0])]*(-len(R)%5);cv2.imwrite(S+'r/'+sys.argv[1]+'.jpg',np.vstack([np.hstack(R[i:i+5]) for i in range(0,len(R),5)]));print(sys.argv[1],len(R))
