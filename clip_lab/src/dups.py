import cv2,numpy as np,json
from concurrent.futures import ThreadPoolExecutor
from geom import B
cv2.setNumThreads(1)
g=lambda k:cv2.imread(B+f'frames/{k:05d}.jpg',0)[160:600].astype(np.int16)
def d(k): return float(np.abs(g(k)-g(k-1)).mean())
with ThreadPoolExecutor(2) as e: v=np.array([np.nan]+list(e.map(d,range(1,1399))))
json.dump(v.tolist(),open('framediff.json','w'))
for r in range(6): 
    x=v[r::6]; print('k%6==',r,'median diff',np.nanmedian(x).round(3),'5-95%',np.nanpercentile(x,[5,95]).round(3))
loc=np.array([v[k]<.35*np.median(np.r_[v[k-3:k],v[k+1:k+4]]) for k in range(4,1395)]); dk=np.flatnonzero(loc)+4
print('duplicates',len(dk),'phases',np.bincount(dk%6,minlength=6),'expected',1399/6); print('spacing',np.unique(np.diff(dk),return_counts=True))
