import cv2,numpy as np,goalsheet
from geo_g2 import *
FB=(__import__('os').environ.get('CLIP_LAB_DIR','.')+'/clip2/g2/frames/');T=goalsheet.T;s=170/448
Z={399:None,406:(1237-896,178),407:(1682-1344,178),408:(330,522-343),421:(580-448,1441-1370),422:(1023-896,1441-1370),423:(1443-1344,1441-1370),424:(75,1784-1713),425:(515-448,1786-1713)}
def org(k):
    m=cv2.matchTemplate(cv2.imread(FB+f'{k:05d}.jpg',0),T,cv2.TM_CCOEFF_NORMED);l=cv2.minMaxLoc(m)[3];return l[0]+60-70,l[1]+20+78
if __name__=='__main__':
    for k,z in Z.items():
        if not z:continue
        x0,y0=org(k);u=(x0+z[0]*s,y0+z[1]*s);d=rays(u,k)[0];r=[f'k{k} px {u[0]:.0f},{u[1]:.0f}']
        if k<410:
            for h in(.2,.5,.8):r.append(f'z={h}: '+str((ground(u,k,h)[0]+[LH,-W/2]).round(2)))
        else:
            for dx in(0,.5,1.,1.5):
                t=((-LH-dx)-C[0])/d[0];p=C+d*t;r.append(f'{dx} m behind: across {p[1]-W/2:.2f} high {p[2]:.2f}')
        print('; '.join(r))
    from passes_g2 import frame
    for k in(396,404,408):print(k,{q['id']:(q['team'],(q['p']+[LH,-W/2]).round(1).tolist()) for q in frame(k)})
    for k in(400,420):print(k,'left post foot/top, right post foot/top px',px([[-LH,W/2-3.66,0],[-LH,W/2-3.66,2.44],[-LH,W/2+3.66,0],[-LH,W/2+3.66,2.44]],k).round().tolist())
