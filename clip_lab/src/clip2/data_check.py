"""tests on the tables"""
import csv,sys,numpy as np
from collections import defaultdict,Counter
D=(__import__('os').environ.get('CLIP_LAB_DIR','.')+'/clip2/data/');bad=0
def t(n,ok,x=''):
    global bad;bad+=not ok;print(('ok   ' if ok else 'FAIL '),n,x)
for w in('c1','g1','g2'):
    T=list(csv.DictReader(open(D+f'tracking_{w}.csv')));E=list(csv.DictReader(open(D+f'events_{w}.csv')));O=list(csv.DictReader(open(D+f'pass_options_{w}.csv')));P=[r for r in T if r['object']=='player'];L,W=(105,68) if w=='c1' else (101.04,65.6);print('\n',w,len(P),'player rows',len([r for r in T if r['object']=='ball']),'ball rows')
    c=Counter((r['frame'],r['team']) for r in P);t('no more than 11 a side',max(c.values())<=11,max(c.values()))
    d=Counter((r['frame'],r['track_id']) for r in P);t('one row per player per frame',max(d.values())==1)
    sp=np.array([float(r['speed_ms']) for r in P]);t('speeds believable (99% under 9 m/s)',np.mean(sp<9)>.99,f'over 9: {np.mean(sp>=9):.2%}, top {sp.max():.1f}')
    t('on or near the pitch',all(-3<float(r['x_m'])<L+3 and -3<float(r['y_m'])<W+3 for r in P))
    h=defaultdict(list);[h[r['track_id']].append((int(r['frame']),float(r['x_m']),float(r['y_m']))) for r in P];j=[(i,a[0],round(float(np.hypot(b[1]-a[1],b[2]-a[2])),1)) for i,v in h.items() for a,b in zip(v,v[1:]) if b[0]-a[0]<=2 and np.hypot(b[1]-a[1],b[2]-a[2])>1.2];t('no player jumps over 1.2 m between frames',not j,(len(j),j[:6]))
    at={(r['frame'],r['track_id']):(float(r['x_m']),float(r['y_m'])) for r in P};fs=sorted({int(r['frame']) for r in P});nr=lambda f:str(min(fs,key=lambda a:abs(a-int(f))))
    g=[(e['event_id'],round(float(np.hypot(float(e['x_m'])-at[nr(e['frame']),e['track_id']][0],float(e['y_m'])-at[nr(e['frame']),e['track_id']][1])),1)) for e in E if e['track_id'] and e['x_m'] and (nr(e['frame']),e['track_id']) in at];t('events within 3 m of the player',all(x[1]<=3 for x in g),g)
    ids={r['track_id'] for r in P};t('pass options point to tracked players',all(o['receiver_track_id'] in ids and o['passer_track_id'] in ids for o in O));t('events in time order',all(float(a['time_s'])<=float(b['time_s']) for a,b in zip(E,E[1:])))
    print('     rows by source',dict(Counter(r['source'] for r in T)))
print('\nfailed',bad)
