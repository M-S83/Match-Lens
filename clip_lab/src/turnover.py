import json,sys
from physics import *
D={p['k']:p for p in json.load(open('ball_0.json'))}
for a,b in ((304,314),(304,318),(304,322),(304,327),(314,327),(318,327)):
    K=[k for k in range(a,b+1) if k in D and D[k]['s']>.3 and not isdup(k)]; 
    r=fit(K,[D[k]['u'] for k in K]);q=np.array(r['fly']['q']);t=tsec(np.array(K))-tsec(K[0]);X=fly(q,t);e=np.array([px(x,k)[0]-D[k]['u'] for x,k in zip(X,K)])
    print(a,b,'n',len(K),'roll rms %.1f bic %.0f | fly rms %.2f bic %.0f'%(r['roll']['rms'],r['roll']['bic'],r['fly']['rms'],r['fly']['bic']),'v %.1f'%r['fly']['v'],q.round(1),'peak %.1f m'%X[:,2].max(),'end z %.1f'%X[-1,2],'max err %.1f'%np.abs(e).max())
