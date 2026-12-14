"""Build print-resolution figures from archived data and labelled illustrations."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Circle

OUT = Path(__file__).resolve().parents[1]
BLUE, TEAL, RED, GRAY = '#235273', '#147870', '#a74b35', '#566373'
plt.rcParams.update({'font.size':10,'axes.spines.right':False,'axes.spines.top':False,
                     'axes.labelcolor':'#192f3e','text.color':'#192f3e','axes.axisbelow':True})
def rows(name):
    with (OUT/'tables'/name).open() as f: return list(csv.DictReader(f))
def chart(height=2.5):
    return plt.subplots(figsize=(7,height),layout='constrained')
def save(fig,name):
    fig.savefig(OUT/'figures'/(name+'.png'),dpi=240,facecolor='white')
    plt.close(fig)
def chain(name,labels,sub):
    f,ax=chart(1.45); ax.set(xlim=(0,len(labels)),ylim=(0,1));ax.axis('off')
    for i,(a,b) in enumerate(zip(labels,sub)):
        ax.add_patch(FancyBboxPatch((i+.035,.27),.93,.48,boxstyle='round,pad=0.003,rounding_size=0.025',
                                    facecolor='#eaf2f3',edgecolor=BLUE,lw=1))
        ax.text(i+.50,.57,a,ha='center',va='center',fontsize=10,weight='bold')
        ax.text(i+.50,.39,b,ha='center',va='center',fontsize=9)
        if i+1<len(labels):ax.annotate('',xy=(i+1.07,.50),xytext=(i+.93,.50),arrowprops={'arrowstyle':'->','color':BLUE})
    save(f,name)
def comparison(name,field,xlabel,limit,fmt):
    f,ax=chart(2.55); vals=[float(r[field]) for r in recovery]; y=np.arange(len(vals))
    ax.barh(y,vals,color=[BLUE,TEAL,GRAY,'#98703a',RED],height=.56)
    ax.set_yticks(y,labels=labels);ax.invert_yaxis();ax.set_xlim(0,limit);ax.set_xlabel(xlabel)
    ax.grid(axis='x',alpha=.18)
    for j,v in enumerate(vals): ax.text(v+.012*limit,j,format(v,fmt),va='center',fontsize=9)
    save(f,name)
# Transformation and scene use link0 values recorded in the positioning audit.
chain('02-frames',['Task coordinates','Rigid transform','World coordinates'],
      ['link0  ·  (x, y, z)','−90° about x  ·  z offset −0.3 m','(x, z, −y − 0.3)'])
f,axes=plt.subplots(1,2,figsize=(7,2.85),layout='constrained')
start=np.array([.64,-.195,.48]); target=np.array([.31,-.28,.58]); center=np.array([.469978,-.248148,.567439])
for ax,j in zip(axes,[1,2]):
    ax.plot([start[0],target[0]],[start[j],target[j]],'--',color=GRAY,lw=1)
    ax.add_patch(Circle((center[0],center[j]),.05,color='#e7bdaf',ec=RED))
    ax.scatter(start[0],start[j],color=BLUE,marker='o');ax.scatter(target[0],target[j],marker='*',s=95,color=TEAL)
    ax.annotate('Start', (start[0],start[j]),(-22,8),textcoords='offset points')
    ax.annotate('Target',(target[0],target[j]),(0,-15),textcoords='offset points')
    ax.set(aspect='equal',xlim=(.28,.67),ylim=((-0.33,-.155) if j==1 else (.43,.635)),xlabel='Task x (m)',ylabel='Task '+('y' if j==1 else 'z')+' (m)')
    ax.grid(alpha=.2)
save(f,'03-scene')
chain('04-environment',['Reset','Agent','Step callback','Transition'],['valid q, target','7 increments','clip · FK · contact','state · reward · done'])
chain('05-actor',['Observation','Dense + ReLU','Dense + ReLU','Action head'],['17 features','128 units','128 units','7 · tanh · Δmax'])
chain('06-critic',['Two inputs','Concatenate','ReLU layers','Linear Q'],['state 17 · action 7','24 features','128 → 128','1 scalar'])
# Two rows with explicit update and data directions.
f,ax=chart(2.25); ax.axis('off');ax.set(xlim=(0,7),ylim=(0,2.35))
for (x,y),a,b in [((1,1.75),'Actor + OU','request action'),((3.5,1.75),'Environment','observe transition'),((6,1.75),'Replay buffer','store experience'),
                   ((6,.55),'Minibatch','sample 128'),((3.5,.55),'Critic and actor','update parameters'),((1,.55),'Target networks','soft update')]:
    ax.text(x,y,a+'\n'+b,ha='center',va='center',bbox={'boxstyle':'round,pad=.48','fc':'#edf3f4','ec':BLUE},fontsize=10)
for a,b in [((1.86,1.75),(2.64,1.75)),((4.47,1.75),(5.13,1.75)),((6,1.44),(6,.89)),((5.18,.55),(4.47,.55)),((2.51,.55),(1.96,.55))]:
    ax.annotate('',xy=b,xytext=a,arrowprops={'arrowstyle':'->','color':BLUE,'lw':1.5})
save(f,'07-training')
chain('08-curriculum',['Nearby target','Distant target','Vary target','Vary start + target'],['40k · no sphere','60k · sphere','80k · planned','120k · planned'])
f,ax=chart(2.15);ax.barh(['Stage 2 total allocation'],[200000],color='#e1e7e8');ax.barh([0],[60000],color=BLUE,label='Original run')
ax.barh([0],[10105],left=[60000],color=TEAL,label='Resume');ax.set_xlim(0,200000)
ax.set_xticks([0,50000,100000,150000,200000],labels=['0','50k','100k','150k','200k']);ax.set_xlabel('Official Stage 2 transitions')
ax.text(133000,0,'129,895 remaining',va='center',ha='center');ax.legend(loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2,frameon=False);save(f,'10-stage2-accounting')
recovery=rows('recovery.csv'); labels=[r['Experiment'] for r in recovery]
for args in [('11-violations','Violation_pct','Training episodes with any constraint violation (%)',112,'.2f'),
             ('12-obstacle','Obstacle_pct','Training episodes with obstacle contact (%)',103,'.2f'),
             ('13-joint','Joint_limit_pct','Training episodes with a joint-limit violation (%)',103,'.2f'),
             ('14-saturation','Saturation_pct','Deterministic action components at ≥99% of bound (%)',113,'.2f'),
             ('15-distance','Final_distance_m','Final deterministic distance (m)',1.03,'.4f'),
             ('16-q-gap','Q0_gap','Initial-state Q minus observed discounted return (reward units)',190,'.4f')]:
    comparison(*args)
f,ax=chart(2.25); ax.barh(['0.01 rad','0.02 rad'],[114,58],height=.50,color=[BLUE,TEAL]);ax.invert_yaxis()
ax.set(xlabel='Transitions on the offline route',xlim=(0,130));ax.grid(axis='x',alpha=.18)
for i,v in enumerate([114,58]):ax.text(v+2,i,str(v),va='center')
save(f,'17-increment')
f,ax=chart(2.35);ax.axhline(0,color=GRAY,ls='--',lw=1);ax.scatter([0,.5,1],[.261,-.253,.297],color=[TEAL,RED,TEAL],s=55)
for x,y in [(0,.261),(.5,-.253),(1,.297)]:ax.annotate(f'{y:+.3f} mm',(x,y),(0,8),ha='center',textcoords='offset points')
ax.set(xlim=(-.18,1.18),ylim=(-.34,.42),ylabel='Signed clearance (mm)');ax.set_xticks([0,.5,1],labels=['Start','Half increment','Full increment']);ax.grid(axis='y',alpha=.18);save(f,'18-tunneling')
f,ax=chart(2.65); rr=rows('reward.csv'); y=np.arange(4);ax.axvline(0,color=GRAY,lw=.8)
for off,k,col,lab in [(-.17,'Return',BLUE,'Undiscounted'),(.17,'Discounted_return',TEAL,'Discounted')]:
    ax.barh(y+off,[float(r[k]) for r in rr],height=.31,color=col,label=lab)
ax.set_yticks(y,labels=[r['Scenario'] for r in rr]);ax.invert_yaxis();ax.set_xlabel('Return (reward units)');ax.legend(ncol=2,frameon=False,loc='lower center',bbox_to_anchor=(.5,1.0));ax.grid(axis='x',alpha=.18);save(f,'19-rewards')
f,ax=chart(2.35);rr=rows('random.csv')
for status,col in [('Collision',RED),('Timeout',BLUE)]:
    sub=[r for r in rr if r['Status']==status];ax.scatter([int(r['Episode']) for r in sub],[int(r['Steps']) for r in sub],color=col,label=status,s=44)
ax.set(xlabel='Uniform random episode',ylabel='Transitions',ylim=(0,440),xticks=range(1,11));ax.grid(axis='y',alpha=.18);ax.legend(frameon=False,ncol=2,loc='center right');save(f,'20-random')
f,ax=chart(2.35);ds=[.34007,.1911,.047933];ax.barh(['Uniform random best','Fresh actor training best','Offline route endpoint'],ds,color=[BLUE,RED,TEAL],height=.55);ax.invert_yaxis();ax.axvline(.05,color=GRAY,lw=1,ls='--',label='Success tolerance')
ax.set(xlabel='Distance to target (m)',xlim=(0,.42));ax.legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,1.0))
for i,v in enumerate(ds):ax.text(v+.006,i,str(v),va='center')
save(f,'21-minima')
chain('22-strategy',['Diagnose','Isolate factors','Validate safety','Advance task'],['RNG · gradients','scale · noise · targets','route · swept path','Stage 2 → 3 → 4'])
