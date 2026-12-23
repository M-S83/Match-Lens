from geo2 import *
import cv2
def height(foot,head,k):
    g=ground(foot,k)[0];d=rays(head,k)[0];t=np.dot(g-C[:2],d[:2])/np.dot(d[:2],d[:2]);return (C+t*d)[2],g
z,g=height((896.5,333),(880,267.8),350);t=ground((1000.6,350.6),350)[0];L=t-g
print('centre-back: at',g.round(1),'height %.2f m'%z,'shadow %.1f m'%np.linalg.norm(L),'sun angle %.0f deg'%np.degrees(np.arctan(z/np.linalg.norm(L))),'shadow dir',(L/np.linalg.norm(L)).round(2))
# all players: apparent height across the pitch from detector boxes (feet=box bottom, head=box top)
H=[]
for k in range(272,696,8):
    for d in dets(k) or []:
        if d[0]!='f' or d[1]!=1 or d[2]<.75:continue
        w,h=d[5]-d[3],d[6]-d[4]
        if h/w<2.3 or d[6]>712 or d[4]<8:continue
        x=(d[3]+d[5])/2;z,g=height((x,d[6]),(x,d[4]),k)
        if 1<g[1]<W-1 and abs(g[0])<LH:H.append((k,g[0],g[1],z))
H=np.array(H);print(len(H),'upright players: median height %.2f m'%np.median(H[:,3]),'10-90%%: %.2f-%.2f'%tuple(np.percentile(H[:,3],[10,90])))
for a,b in((-51,-38),(-38,-25),(-25,-12),(-12,0),(0,15),(15,40)):
    m=(H[:,1]>=a)&(H[:,1]<b)
    if m.sum()>5:print(f'  x {a}..{b}: n={m.sum()} median {np.median(H[m,3]):.2f} m, at y {np.median(H[m,2]):.0f}')
m=(H[:,0]>=630);print('close-up frames 630+: n=%d median %.2f m'%(m.sum(),np.median(H[m,3])))
