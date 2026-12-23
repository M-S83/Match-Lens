"""turn kept claims into captions. every number is the middle of the reruns; a claim under 90% never gets here"""
import json,glob,numpy as np
from explain import NAMES,NUM,B
def load(n):return sum((json.load(open(f)) for f in sorted(glob.glob(B+f'why_{n}_*.json'),key=lambda f:int(f.split('_')[-1][:-5]))),[])
def say(n):
    R=load(n);N=NAMES[n];s=json.load(open(B+n+'.json'));C=lambda t:N[t][0].upper()+N[t][1:]
    ok=lambda q:sum(o[q][0] for o in R if q in o)/len(R)>=.9 if any(q in o for o in R) else False
    m=lambda q,k:float(np.median([o[q][1][k] for o in R if q in o and o[q][1].get(k) is not None]));w=lambda q,k:R[0][q][1][k];who=lambda i:N['id'].get(int(i))
    top=w('top','kind');t=w('top','team');x=next(a for a in s['goal'] if a!=t);T,X=C(t),C(x);O=[];add=lambda q,h,b,e='Measured':O.append(dict(q=q,head=h,body=b,ev=e,hold=round(sum(o[q][0] for o in R if q in o)/len(R),2)))
    lead=None
    if top=='won':
        up=f"{'None' if m('caught','gs')<.5 else 'Only '+NUM(m('caught','gs'))} of the {NUM(m('caught','n'))} {X} outfield players in shot {'was' if m('caught','gs')<1.5 else 'were'} clearly nearer the goal than the ball."
        lead=('This turned on where the ball was lost',f"{T} won it about {np.linalg.norm(np.array(s['frames'][str(next(int(k) for k in s['frames'] if s['frames'][k]['holder'] is not None and any(p['id']==s['frames'][k]['holder'] and p['team']==t for p in s['frames'][k]['pl'])))]['ball'])-s['goal'][t]):.0f} m from goal with {X} players the wrong side of it.")
        if ok('crowd'):add('crowd',f"{T} crowded the ball",f"{NUM(w('crowd','z')).capitalize()} {N[t]} players were within 15 m of it, to {X}’s {NUM(w('crowd','own'))}.\nAbout {m('crowd','sec'):.0f} seconds earlier there {'was' if w('crowd','a')==1 else 'were'} {NUM(w('crowd','a')).replace('no','none')}.")
        if ok('pushed_back'):add('pushed_back',f"The {X} player on the ball was going backwards",f"About {m('pushed_back','back'):.0f} m back towards their own goal in {m('pushed_back','sec'):.1f} seconds.")
        if ok('ways_out'):
            ids=[who(i) for i in w('ways_out','ids')];f=round(m('ways_out','fwd'));add('ways_out',f"{NUM(len(ids)).capitalize()} passes were still on"+(', neither of them forward' if f==0 and len(ids)==2 else ''),f"{' and '.join(ids)} were open right up to the moment it was lost.".replace('the goalkeeper and #6','#6 and the goalkeeper')[0:].capitalize() if ids[0][0]!='#' else f"{' and '.join(ids)} were open right up to the moment it was lost.",'Estimated from positions and speeds')
        if ok('caught'):add('caught',f"{X} were caught the wrong side of the ball",up)
        if ok('free'):add('free',f"The next {T} player had room",f"The ball reached them about {m('free','D'):.0f} m from goal. The nearest {X} outfield player\nwas about {m('free','d'):.0f} m from it.")
    if top=='opened':
        a=who(w('top','past'));lead=(f"The goal turned on the touch past {a}",f"It changed the open ground ahead more than anything else in the attack.")
        if ok('past'):add('past',f"One touch took {a} out of it",f"Open ground ahead of the ball went from about {max(1,m('past','r0')):.0f} m to about {m('past','r1'):.0f} m.",'Estimated from positions and speeds')
        if ok('dropped'):add('dropped','The next defender dropped, then held',f"About {m('dropped','m'):.0f} m back in {m('dropped','sec'):.1f} seconds. They were never closer than about {m('dropped','near'):.1f} m.")
    if ok('delivery') and s['touch']:
        add('delivery',f"{w('delivery','who')} put it back in front of goal, first time",f"From about {m('delivery','d0'):.0f} m out to about {m('delivery','d1'):.0f} m. {w('delivery','won')} got to it first.",'Seen clearly and measured')
    if ok('better'):add('better',f"A pass to {'#14' if n=='g2' else who(w('better','id'))} was also on",f"They were in space, nearer goal. The ball was dropping, so it would\nhave had to be first time too." if n=='g2' else 'It got the ball closer to goal than carrying it.','Estimated from positions and speeds')
    if ok('repeat'):
        lead=(f"{X} never got it clear",f"{T} had {NUM(m('repeat','w'))} touches in the box in about {m('repeat','sec'):.0f} seconds. {X} had {NUM(m('repeat','y'))}.");add('repeat',lead[0],lead[1]+(f"\n{X}’s one touch was a block." if w('repeat','kinds')==['block'] else ''),'Seen clearly')
    if ok('numbers'):add('numbers',f"{X} were not short of players",f"At each white touch, {N[x]} had about as many outfield players\nin the box as {N[t]}, or more." if t=='W' else '','Counted from tracking')
    if ok('no_better'):add('no_better','Going on got closer than passing' if m('no_better','best')<-1 else 'No open pass was clearly better',f"Every open pass left the ball further from goal than running with it." if m('no_better','best')<-1 else 'Passes that were clearly open got the ball no closer to goal\nthan running with it.','Estimated from positions and speeds')
    drop=[q for q in dict.fromkeys(k for o in R for k in o) if q not in('better','no_better') and 0<sum(o[q][0] for o in R if q in o)/len(R)<.9]
    return lead,O,drop
if __name__=='__main__':
    for n in('c1','g1','g2'):
        l,O,d=say(n);print('\n##',n,'|',l[0],'|',l[1]);[print(f"  {o['q']:12}{o['hold']:.0%}  {o['head']} — {o['body']!r}") for o in O];print('  not said:',d)
