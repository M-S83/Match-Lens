import json,numpy as np,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for w in('Regular','SemiBold'): fm.fontManager.addfont(f'/usr/share/fonts/opentype/inter/Inter-{w}.otf')
from tactics import possession
r=json.load(open('series.json'));ps=possession();t=np.array([x['t'] for x in r]);BG,INK,IN2,GR,BL,AQ='#191919','#efefef','#9c9c9c','#303030','#338ced','#00a888'
plt.rcParams.update({'font.family':'Inter','figure.facecolor':BG,'axes.facecolor':BG,'text.color':INK,'xtick.color':IN2,'ytick.color':IN2,'font.size':11})
fig,ax=plt.subplots(4,1,figsize=(12.8,9.6),sharex=True,gridspec_kw=dict(height_ratios=[.55,1.5,1.5,1.5],hspace=.42,left=.07,right=.885,top=.87,bottom=.07))
EV=[(2.93,'Keeper passes'),(5.93,'#31 passes'),(7.67,'Challenge'),(10.1,'Chelsea lose it'),(10.95,'Through ball'),(13.0,'Shot 1'),(13.7,'Shot 2')]
a=ax[0]
for s in ps: a.barh(0,max(s['b']-s['a'],3)/30-.04,left=s['a']/30,height=.8,color=BL if s['team']=='CHE' else AQ)
a.set_ylim(-.6,.6);a.set_yticks([]);a.text(0,1.32,'Who was nearest the ball',transform=a.transAxes,fontweight=600,fontsize=13)
for x,c,l in((.56,BL,'Chelsea'),(.66,AQ,'Man City')): a.add_patch(plt.Rectangle((x,1.36),.012,.24,transform=a.transAxes,color=c,clip_on=False));a.text(x+.018,1.32,l,transform=a.transAxes,color=IN2)
def ser(a,key,title,c,**k):
    y=np.array([np.nan if x[key] is None else x[key] for x in r],float);a.plot(t,y,color=c,lw=2,solid_capstyle='round',**k);a.text(0,1.07,title,transform=a.transAxes,fontweight=600,fontsize=13);return y
ser(ax[1],'press','Distance from the player on the ball to the nearest opponent (m)',INK);ax[1].set_ylim(0,17)
ax[1].annotate('0.6 m',(9.8,.62),(9.55,4),color=INK,ha='center',arrowprops=dict(arrowstyle='-',color=IN2,lw=1))
b=ser(ax[2],'ball','Distance from Chelsea\'s goal line (m)',INK);l=ser(ax[2],'line','',BL);ax[2].set_ylim(0,35);y=ax[2].lines[1].get_ydata().copy();j=int(np.argmax(np.diff(y)));y[j+1]=np.nan;ax[2].lines[1].set_ydata(y);ax[2].text(t[j]+.12,11.2,'Line restarts: #31\nleft the picture',color=IN2,fontsize=10,va='center');ax[2].text(14.35,b[-1]-3.2,'Ball',va='center');ax[2].text(14.35,l[-1]+1.2,'Deepest Chelsea\noutfield player',va='center',color=INK)
z=ser(ax[3],'box','City\'s modelled share of space in the penalty area (%)',AQ);ax[3].lines[0].set_ydata(z*100);ax[3].set_ylim(0,70);ax[3].axhline(50,color='#474747',lw=1)
for i,a in enumerate(ax):
    for s in a.spines.values(): s.set_visible(False)
    a.tick_params(length=0);a.set_xlim(0,14.3)
    if i: a.grid(axis='y',color=GR,lw=.8);a.set_axisbelow(True)
    for x,_ in EV: a.axvline(x,color='#5a5a5a',lw=.8,ls=(0,(3,3)),zorder=0)
for j,(x,n) in enumerate(EV): ax[0].text(x,-.75-.0,n if j not in(4,6) else '',ha='center',va='top',fontsize=9.5,color=IN2) if j not in(4,5,6) else ax[0].text(x+(.42 if j==4 else -.05 if j==5 else .3),-.75,n,ha='center',va='top',fontsize=9.5,color=IN2)
ax[3].set_xticks(range(0,15,2));ax[3].set_xticklabels([f'0:{i:02d}' for i in range(0,15,2)])
fig.text(.07,.955,'Pressure rose, Chelsea lost the ball, then the box opened up',fontsize=19,fontweight=600);fig.text(.07,.018,'Only players in the picture are counted. Space share is a model based on position, movement and an assumed top speed.',color=IN2,fontsize=10);fig.text(.07,.925,'One attack, video time. Gaps mean nobody was close enough to be on the ball.',color=IN2,fontsize=12)
fig.savefig('../out/02_timeline.png',dpi=150)
