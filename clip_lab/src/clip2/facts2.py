from geo2 import *
O=json.load(open('g1/T.json'));by={t['id']:t for t in O}
def at(k,team=None,tol=4):
    o={}
    for t in O:
        a=np.array(t['k']);i=abs(a-k).argmin()
        if abs(a[i]-k)<=tol and (team is None or t['team']==team):o[t['id']]=np.array(t['p'][i])
    return o
if __name__=='__main__':
    rng=np.random.default_rng(1)
    s=by[45];k=np.array(s['k']);p=np.array(s['p']);print('scorer tracked',k[0],k[-1],'biggest gap',np.diff(k).max())
    # smooth path (0.5 s window) then length and speed
    g=np.arange(504,642,2);q=np.array([[np.polyval(np.polyfit(k[abs(k-a)<=10]-a,p[abs(k-a)<=10,i],1),0) for i in(0,1)] for a in g]);d=np.linalg.norm(np.diff(q,axis=0),axis=1)
    for a,b in((504,552),(552,640),(504,640)):
        m=(g[:-1]>=a)&(g[:-1]<b);print(f'path {a}-{b}: {d[m].sum():.1f} m in {(b-a)/30:.1f} s, straight {np.linalg.norm(q[g==min(b,640)][0]-q[g==a][0]):.1f}')
    v=np.array([np.linalg.norm(q[i+10]-q[i])/(20/30) for i in range(len(q)-10)]);print('peak speed over 0.67 s %.1f m/s = %.0f km/h at %d'%(v.max(),v.max()*3.6,g[v.argmax()]))
    goal=np.array([-LH,W/2]);gs=lambda u:np.linalg.norm(u-goal)
    for f in(420,446,504,552,600,640):
        me=q[abs(g-f).argmin()] if f>=504 else p[abs(k-f).argmin()];w=at(f,'W');y=at(f,'Y')
        ds=sorted((round(float(np.linalg.norm(u-me)),1),i) for i,u in w.items())
        gd=[i for i,u in w.items() if gs(u)<gs(me)-.5]
        n=[sum(np.linalg.norm(u+rng.normal(0,.5,2)-me)<5 for u in w.values()) for _ in range(300)]
        print(f,'scorer',me.round(1),'to goal %.1f'%gs(me),'white nearest',ds[:4],'| within 5 m: %d (noise %d-%d)'%(sum(a<5 for a,_ in ds),*np.percentile(n,[5,95])),'| white goal-side',len(gd),'of',len(w),'| yellow ahead',[i for i,u in y.items() if i!=45 and gs(u)<gs(me)-.5])
    print('left-most white (last man) at 504:',min(at(504,'W').items(),key=lambda t:t[1][0]))
