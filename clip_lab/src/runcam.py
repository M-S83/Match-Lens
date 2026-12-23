from camtrack import *
J=json.load(open('cam0.json'));C=np.array(J['C']);kk=J['k']
def run(a):
    k0,k1,v=a; out={}; g0=None
    for k in range(k0,k1,1 if k1>k0 else -1):
        im=cv2.imread(B+f'frames/{k:05d}.jpg');g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
        try: p=predict(flow(g0,g),v,C,kk) if g0 is not None else v
        except Exception: p=v
        D,_=dt(k); best=fit(D,p,C,kk,(25,6)); 
        if best[2]<.6: 
            b2=fit(D,v,C,kk,(80,30,6)); best=max(best,b2,key=lambda t:t[2])
        v=best[0]; out[k]=[*map(float,v),best[1],best[2]]; g0=g
    return out
if __name__=='__main__':
    s=J['seeds']; jobs=[(0,240,s['0']),(240,420,s['240']),(390,1399,s['390'])]
    with ProcessPoolExecutor(3) as ex: 
        r={}
        for o in ex.map(run,jobs): r.update(o)
    json.dump(r,open('cam.json','w')); 
    q=np.array([r[k] for k in sorted(r)]); print(len(q),'median err',np.median(q[:,4]),'inlier pct 1/5/50',np.percentile(q[:,5],[1,5,50]).round(3)); print('weak',[k for k in sorted(r) if r[k][5]<.65][:80])
