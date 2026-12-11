"""Three experiment figures; original full-width and paired assets are preserved.
Run from the paper root: python scripts/draw_experiment_diagrams.py
Requires matplotlib and the two companion drawing scripts in this directory.
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon
from draw_compact_method_diagrams import node, txt, arr, export, CHECKS, C, draft

OUT=Path(__file__).resolve().parents[1]/'figures'

def frame(ax,title,top=4.8):
 ax.set(xlim=(0,3.30),ylim=(0,top));ax.axis('off')
 ax.add_patch(FancyBboxPatch((.025,.065),3.25,top-.13,
  boxstyle='round,pad=.005,rounding_size=.055',facecolor='white',
  edgecolor=C['line'],lw=.65,zorder=0))
 txt(ax,.12,top-.20,title,size=9.0,weight='bold',ha='left',color=C['blue'])

def diamond(ax,x,y,w,h,label):
 p=Polygon([(x-w/2,y),(x,y+h/2),(x+w/2,y),(x,y-h/2)],closed=True,
  facecolor=C['green_fill'],edgecolor=C['green'],lw=.85,zorder=3)
 ax.add_patch(p);CHECKS.append((p,txt(ax,x,y,label,size=6.2,weight='bold')))
 return dict(N=(x,y+h/2),S=(x,y-h/2),W=(x-w/2,y),E=(x+w/2,y))

def e3(ax):
 frame(ax,'E3: Check-and-Refine')
 source=node(ax,.16,4.10,2.96,.29,'Question $q$ + images $V$ + text $T$',fs=7.2)
 j=node(ax,.18,3.43,1.15,.43,'Joint draft $J$','$q+V+T$',fs=7.6,bs=6.9)
 t=node(ax,1.97,3.43,1.15,.43,'Textual draft $T_d$','$q+T$',fs=7.4,bs=6.9)
 arr(ax,[(.755,4.10),j['N']]);arr(ax,[(2.545,4.10),t['N']])
 txt(ax,1.65,3.98,'Generate in parallel',size=6.4)
 checker=node(ax,.85,2.72,1.60,.48,'Trained source checker','quality scores + ranking',kind='purple',fs=7.2,bs=6.4)
 arr(ax,[j['S'],(.755,3.30),(1.25,3.30),(1.25,3.20)])
 arr(ax,[t['S'],(2.545,3.30),(2.05,3.30),(2.05,3.20)])
 # Same original source context is supplied to every candidate check.
 arr(ax,[(.16,4.245),(.08,4.245),(.08,2.96),checker['W']],kind='purple')
 txt(ax,.43,3.16,'Same\n$q,V,T$',size=6.1)
 selected=node(ax,.85,2.04,1.60,.41,'Select higher-ranked draft','$J$ or $T_d$',fs=6.9,bs=6.7)
 arr(ax,[checker['S'],selected['N']],kind='purple',label='$J,T_d$ scores',at=(2.13,2.57),fs=6.1)
 gate=diamond(ax,1.65,1.60,1.20,.58,'Lowest quality\nbelow $\\tau$?')
 arr(ax,[selected['S'],gate['N']])
 stages=[]
 for x,title,body in [(.18,'Search','$r$'),(.94,'Locate','$L$'),(1.70,'Ground','$e_v$'),(2.46,'Edit','revise $J$')]:
  stages.append(node(ax,x,.86,.63,.40,title,body,kind='green',fs=7.0,bs=6.2))
 for left,right in zip(stages,stages[1:]):arr(ax,[left['E'],right['W']],kind='green')
 arr(ax,[gate['W'],(.12,1.60),(.12,1.06),stages[0]['W']],kind='green',label='yes',at=(.56,1.60),fs=6.4)
 # R returns to the same checker; its score bypasses the initial quality gate.
 arr(ax,[stages[-1]['E'],(3.22,1.06),(3.22,3.06),(2.45,3.06)],kind='purple',label='check $R$',at=(2.86,3.12),fs=6.2)
 final=node(ax,.75,.20,1.80,.44,'Select final answer','rank nonempty $J,T_d[,R]$',fs=7.3,bs=6.2)
 arr(ax,[gate['S'],final['N']],label='no',at=(1.84,.75),fs=6.3)
 # Cross the refinement-row connector without joining it.
 ax.plot([1.65,1.65],[1.10,1.02],color='white',lw=2.8,zorder=2.5)
 ax.plot([1.65,1.65],[1.10,1.02],color=C['blue'],lw=.8,zorder=2.6)
 arr(ax,[(2.45,2.85),(3.12,2.85),(3.12,.58),(2.55,.58)],kind='purple',label='$R$ score',at=(2.79,2.65),fs=6.2)
 txt(ax,.76,.72,'Drafts remain eligible',size=5.9)

def e4_train(ax):
 frame(ax,'(a) Offline: fit for each generator',top=5.0)
 data=node(ax,.16,4.10,2.96,.44,'Development questions','234 training | 134 calibration',fs=7.7,bs=6.8)
 routes=node(ax,.16,3.27,2.96,.55,'Run all five answering routes','E3 | Visual | Fusion | DR-V | DR-VT',fs=7.6,bs=6.6)
 arr(ax,[data['S'],routes['N']])
 features=node(ax,.16,2.32,1.34,.60,'41 input features','retrieval + E3',fs=7.1,bs=6.5)
 utility=node(ax,1.78,2.32,1.34,.60,'5 action utilities','judge quality\nminus time penalty',kind='blue',fs=7.1,bs=6.2)
 arr(ax,[(.83,3.27),features['N']]);arr(ax,[(2.45,3.27),utility['N']])
 fit=node(ax,.16,1.43,2.96,.58,'Fit candidate trees','test feature cutoffs; maximize utility\n5 source-group folds select depth 0–3',kind='purple',fs=7.5,bs=6.3)
 arr(ax,[features['S'],(.83,2.15),(.95,2.15),(.95,2.01)])
 arr(ax,[utility['S'],(2.45,2.15),(2.35,2.15),(2.35,2.01)])
 cal=node(ax,.16,.61,2.96,.55,'Select on calibration questions','quality + cost requirements; else use E3',kind='purple',fs=7.3,bs=6.1)
 arr(ax,[fit['S'],cal['N']],kind='purple',label='10 trees + constant E3',at=(1.65,1.29),fs=6.2)
 frozen=node(ax,.50,.13,2.30,.28,'Frozen model-specific route tree',kind='purple',fs=7.0)
 arr(ax,[cal['S'],frozen['N']],kind='purple')

def e4_online(ax):
 frame(ax,'(b) Online: follow the frozen tree',top=5.0)
 source=node(ax,.16,4.10,2.96,.44,'Question + retrieved images + text',fs=7.0)
 retrieval=node(ax,.16,3.18,1.48,.60,'Retrieval features','text–image documents',fs=7.2,bs=6.1)
 tree=node(ax,1.90,3.18,1.20,.60,'Frozen route tree','feature cutoffs',kind='purple',fs=7.0,bs=6.3)
 arr(ax,[(.90,4.10),retrieval['N']])
 arr(ax,[retrieval['E'],tree['W']],kind='purple')
 check=node(ax,.16,2.25,1.48,.58,'E3: Check-and-Refine','run once; save answer\nand checker features',fs=6.8,bs=6.0)
 arr(ax,[(2.50,3.18),(2.50,2.98),(.90,2.98),check['N']],kind='purple',label='if rule needs E3 features',at=(1.66,3.01),fs=6.0)
 # A short white bridge keeps the returned-feature arrow independent at crossing.
 ax.plot([1.76,1.76],[2.94,3.02],color='white',lw=2.8,zorder=2.5)
 arr(ax,[check['E'],(1.76,2.54),(1.76,3.32),(1.90,3.32)],kind='purple')
 txt(ax,1.37,3.10,'resume rule',size=5.9)
 # The same traversal applies to any fitted generator-specific tree.
 rules=node(ax,.16,1.48,2.96,.64,'Follow the learned rules',
  'feature value ≤ cutoff: left; otherwise: right\nrepeat until a leaf selects a route',
  kind='purple',fs=7.4,bs=6.3)
 arr(ax,[tree['E'],(3.20,3.48),(3.20,2.20),(1.65,2.20),rules['N']],kind='purple')
 execute=node(ax,.16,.65,2.96,.59,'Execute the route selected at the leaf',
  'E3 | Visual | Fusion | DR-V | DR-VT\nreuse the E3 answer if already computed',fs=7.0,bs=6.3)
 arr(ax,[rules['S'],execute['N']],kind='purple')
 result=node(ax,.70,.17,1.90,.28,'Return route answer',fs=7.5)
 arr(ax,[execute['S'],result['N']],label='Empty optional answer → use E3',at=(1.65,.53),fs=6.0)

def main():
 OUT.mkdir(exist_ok=True)
 fig=plt.figure(figsize=(3.25,3.70));ax=fig.add_axes([0,0,1,1]);draft(ax,prefix='E2: ');export(fig,'e2_draft_refine')
 fig=plt.figure(figsize=(3.25,4.35));ax=fig.add_axes([0,0,1,1]);e3(ax);export(fig,'e3_check_refine')
 fig=plt.figure(figsize=(6.75,4.35))
 for left,draw in [(0.,e4_train),(.5185,e4_online)]:
  ax=fig.add_axes([left,0,.4815,1]);draw(ax)
 export(fig,'e4_answer_route')
if __name__=='__main__':main()
