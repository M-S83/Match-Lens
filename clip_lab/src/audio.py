# can ball strikes be heard? onset strength around known contacts vs random moments (permutation test)
import numpy as np;from scipy.io import wavfile;from scipy.signal import stft
r,x=wavfile.read('a.wav');x=x/32768.;f,t,Z=stft(x,r,nperseg=512,noverlap=384);M=np.log1p(200*np.abs(Z));rg=np.random.default_rng(0)
for lo,hi in((80,400),(400,1500),(1500,6000)):
    s=np.maximum(np.diff(M[(f>=lo)&(f<hi)],axis=1),0).mean(0);tt=t[1:];s=(s-np.median(s))/s.std()
    C=np.array([2.93,5.9,7.67,10.1,10.95,13.0,13.75,43.8]); g=lambda c,l:np.array([s[(tt>q+l-.08)&(tt<q+l+.08)].max() for q in c])
    best=max((g(C,l).mean(),l) for l in np.arange(-.3,.31,.02)); null=[max(g(rg.uniform(1,45,len(C)),l).mean() for l in np.arange(-.3,.31,.02)) for _ in range(400)]
    print(lo,hi,'mean onset %.2f at lag %.2f'%best,'p=%.3f'%np.mean(np.array(null)>=best[0]),'each',g(C,best[1]).round(1))
rms=np.sqrt(np.convolve(x**2,np.ones(r//2)/(r//2),'same'))[::r//2];print('loudness dB per 0.5 s',(20*np.log10(rms+1e-6)).round().astype(int).tolist())
