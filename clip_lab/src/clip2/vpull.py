"""passages at 10 frames a second for the pass test: names are tenths of a second from the start of the match; sheets at 3.3 fps"""
import subprocess,sys,glob,os,cv2,numpy as np,json
V=(__import__('os').environ.get('CLIP_LAB_DIR','.')+'/clip2/');a,n=int(sys.argv[1]),float(sys.argv[2]);o=V+f'val/tmp{a}';os.makedirs(o,exist_ok=True)
subprocess.run(['ffmpeg','-v','error','-y','-ss',str(a),'-t',str(n),'-i',V+'match.mp4','-vf','fps=10,scale=1280:720','-q:v','2',o+'/%04d.jpg'],check=True)
F=sorted(glob.glob(o+'/*.jpg'));r=[]
for i,f in enumerate(F):
    t=a*10+i;os.replace(f,V+f'val/f/{t:06d}.jpg')
    if i%3==0:im=cv2.resize(cv2.imread(V+f'val/f/{t:06d}.jpg'),(640,360),interpolation=cv2.INTER_AREA);cv2.putText(im,str(t),(4,24),0,.8,(0,0,255),2);r.append(im[40:])
os.rmdir(o);r+=[r[0]*0]*(-len(r)%4);cv2.imwrite(V+f'val/s{a}.jpg',np.vstack([np.hstack(r[i:i+4]) for i in range(0,len(r),4)]));print(a,len(F))
