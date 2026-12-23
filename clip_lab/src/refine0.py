from camtrack import *
# bundle: shared camera centre + distortion from several hand-seeded frames
C=np.array([.01,-36.55,18.73]);kk=.41
seeds={390:[-.0178,.3445,.0172,2.2776],60:[-.1382,.2592,.0132,2.2234]}
D={}
def grow(k0,ks):
    v=seeds[k0];g0=cv2.imread(B+f'frames/{k0:05d}.jpg',0)
    for k in ks:
        g=cv2.imread(B+f'frames/{k:05d}.jpg',0); v=predict(flow(g0,g),v,C,kk); D[k]=dt(k)[0]; v,e,i=fit(D[k],v,C,kk); seeds[k]=v; g0=g; print(k,np.round(v,4),round(e,2),round(i,3))
for k in (390,60): D[k]=dt(k)[0]; v,e,i=fit(D[k],seeds[k],C,kk); seeds[k]=v; print(k,np.round(v,4),round(e,2),round(i,3))
grow(60,[45,30,15,0]); grow(60,[75,90,105,120,150,180,210,240,270,300]); grow(390,[375,360,345,330,320])
ks=[0,60,120,180,240,300,330,360,390]
for rnd in range(3):
    cap=[10,5,3][rnd]
    pre={}
    for k in ks:
        P,z=proj(X,C,*seeds[k][:3],seeds[k][3]*1000,kk); idx=np.where(vis(P,z))[0]; pre[k]=(idx,weights(P)[idx])
    def F(q):
        return np.concatenate([np.minimum(samp(D[k],proj(X[pre[k][0]],q[:3],*q[4+4*i:7+4*i],q[7+4*i]*1000,q[3])[0]),cap)*pre[k][1] for i,k in enumerate(ks)])
    q0=np.r_[C,kk,np.concatenate([seeds[k] for k in ks])]
    s=least_squares(F,q0,x_scale=np.r_[1,1,1,.1,np.tile([.01,.01,.01,.05],len(ks))],loss='soft_l1',f_scale=2,diff_step=1e-5,max_nfev=25)
    C=s.x[:3];kk=s.x[3]
    for i,k in enumerate(ks): seeds[k]=s.x[4+4*i:8+4*i]
    print('round',rnd,'C',C.round(2),'k',round(kk,3),'cost',round(s.cost,1))
for k in ks: v,e,i=fit(D[k],seeds[k],C,kk,(5,)); print(k,round(e,2),round(i,3))
json.dump(dict(C=C.tolist(),k=float(kk),seeds={k:list(map(float,seeds[k])) for k in ks}),open('cam0.json','w'))
