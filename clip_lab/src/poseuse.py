# attach skeletons to tracks: best instance per player per frame, dedupe, draw at source scale
import json,glob,os,cv2,numpy as np
from geom import *
E_=[(5,7),(7,9),(6,8),(8,10),(5,6),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)]
T=json.load(open('T0.json'))
def poses(k):
    J=[]; o={}
    for p in [B+f'pose/{k:05d}.json']+glob.glob(B+f'posep/{k:05d}_*.json'):
        if os.path.exists(p): J+=json.load(open(p))
    for t in T:
        if k not in t['f'] : continue
        b=t['b'][t['f'].index(k)];w,h=b[2]-b[0],b[3]-b[1];best=None
        for d in J:
            xy=np.array(d['xy']);c=np.array(d['c'])
            if c.mean()<.35: continue
            x0,y0=xy.min(0);x1,y1=xy.max(0); iw=min(x1,b[2])-max(x0,b[0]);ih=min(y1,b[3])-max(y0,b[1])
            if iw<=0 or ih<=0: continue
            iou=iw*ih/((x1-x0)*(y1-y0)+w*h-iw*ih); s=iou+.3*c.mean()+.15*d['p']
            if iou>.4 and (best is None or s>best[0]): best=(s,xy,c)
        if best: o[t['id']]=best[1:]
    return o
if __name__=='__main__':
    COL={0:(255,120,60),1:(80,80,255),6:(255,120,60),13:(120,230,255),30:(255,230,120),17:(255,230,120),11:(255,120,60),7:(120,230,255)}
    r=[];ball={p['k']:p['u'] for p in json.load(open('ball_0.json'))}
    for k in (300,302,303,304,384,387,388,390,391,392,394,410):
        if not os.path.exists(B+f'pose/{k:05d}.json'): continue
        im=cv2.imread(B+f'frames/{k:05d}.jpg');q=poses(k);c=np.array(ball.get(k,[568,388]));s=5
        M=np.float32([[s,0,300-c[0]*s],[0,s,260-c[1]*s]]);z=cv2.warpAffine(im,M,(600,520),flags=cv2.INTER_CUBIC)
        for i,(xy,cf) in q.items():
            P=xy*s+M[:,2]
            for a,b in E_:
                if min(cf[a],cf[b])>.25: cv2.line(z,P[a].astype(int).tolist(),P[b].astype(int).tolist(),COL.get(i,(255,255,255)),2,cv2.LINE_AA)
        cv2.putText(z,str(k),(8,30),0,.9,(0,255,255),2);r.append(z)
    n=len(r)//4*4; cv2.imwrite('pose_key.jpg',np.vstack([np.hstack(r[i:i+4]) for i in range(0,n,4)])); print(len(r))
