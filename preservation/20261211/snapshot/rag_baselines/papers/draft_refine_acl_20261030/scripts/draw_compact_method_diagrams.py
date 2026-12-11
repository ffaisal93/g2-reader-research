"""Column-sized companion diagrams; full-width originals are unchanged.

Native width: 3.25 inches; Draft-Refine is 3.70 inches tall and Adaptive-Refine
is slightly taller to separate its refinement loop from the inputs.
The paired preview places the same drawings side by side at final paper scale.
Palette and typography derive from draw_method_diagrams.py.
"""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon
from matplotlib.path import Path as MplPath
from draw_method_diagrams import C

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'figures'
CHECKS=[]
plt.rcParams.update({'font.family':['DejaVu Sans','sans-serif'],
 'font.size':7,'mathtext.fontset':'dejavusans','pdf.fonttype':42,
 'svg.fonttype':'none','savefig.facecolor':'white'})

def txt(ax,x,y,s,size=7,color=None,weight='normal',ha='center'):
 return ax.text(x,y,s,fontsize=size,color=color or C['ink'],fontweight=weight,
  va='center',ha=ha,linespacing=1.14,zorder=6)

def node(ax,x,y,w,h,title,body='',kind='blue',dash=False,fs=7.3,bs=6.6):
 p=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.008,rounding_size=.035',
  facecolor=C[kind+'_fill'],edgecolor=C[kind],lw=.85,
  linestyle=(0,(3,2)) if dash else 'solid',zorder=3)
 ax.add_patch(p)
 if body:
  title_y=.75 if '\n' not in title else .70
  a=txt(ax,x+w/2,y+h*title_y,title,size=fs,weight='bold')
  b=txt(ax,x+w/2,y+h*.28,body,size=bs)
  CHECKS.extend([(p,a),(p,b)])
 else: CHECKS.append((p,txt(ax,x+w/2,y+h/2,title,size=fs,weight='bold')))
 return dict(N=(x+w/2,y+h),S=(x+w/2,y),W=(x,y+h/2),E=(x+w,y+h/2))

def arr(ax,pts,kind='blue',dash=False,label=None,at=None,fs=6.1):
 p=MplPath(pts,[MplPath.MOVETO]+[MplPath.LINETO]*(len(pts)-1))
 ax.add_patch(FancyArrowPatch(path=p,arrowstyle='-|>',mutation_scale=5.2,lw=.8,
  color=C[kind],linestyle=(0,(3,2)) if dash else 'solid',zorder=2,
  capstyle='round',joinstyle='round'))
 if label:
  t=txt(ax,*at,label,size=fs)
  t.set_bbox(dict(facecolor='white',edgecolor='none',pad=.35,alpha=.98))

def setup(ax,title,extra=0):
 ax.set(xlim=(0,3.30),ylim=(0,4.10+extra));ax.axis('off')
 ax.add_patch(FancyBboxPatch((.025,.07),3.25,3.97+extra,
  boxstyle='round,pad=.005,rounding_size=.055',facecolor='white',
  edgecolor=C['line'],lw=.65,zorder=0))
 txt(ax,.12,3.91+extra,title,size=9.2,weight='bold',ha='left',color=C['blue'])

def draft(ax,prefix=''):
 setup(ax,prefix+'Draft-Refine')
 source=node(ax,.16,3.51,2.96,.25,'Question $q$ + retrieved page images $V$',fs=7.1)
 d=node(ax,.20,2.76,1.10,.44,'Direct','draft $d$',fs=7.8,bs=7)
 e=node(ax,2.20,2.76,.85,.44,'Edit','final answer',kind='green',fs=7.8,bs=6.8)
 s=node(ax,.20,1.96,.85,.45,'Search','request $r$',kind='green',fs=7.5,bs=6.8)
 l=node(ax,1.20,1.96,.85,.45,'Locate','pages from $V$',kind='green',fs=7.5,bs=6.4)
 g=node(ax,2.20,1.96,.85,.45,'Ground','facts $e_v$',kind='green',fs=7.5,bs=6.8)
 arr(ax,[(.75,3.51),d['N']])
 arr(ax,[(.16,3.635),(.10,3.635),(.10,2.185),s['W']],kind='green',label='$q$ only',at=(.31,2.57))
 arr(ax,[d['E'],e['W']],label='preserve draft $d$',at=(1.74,3.08),fs=6.4)
 arr(ax,[s['E'],l['W']],kind='green')
 arr(ax,[l['E'],g['W']],kind='green')
 arr(ax,[g['N'],e['S']],kind='green',label='$e_v$',at=(2.49,2.57),fs=6.5)
 # The text route is a preset variant, not a learned per-question decision.
 ax.add_patch(FancyBboxPatch((1.10,.99),2.04,.76,
  boxstyle='round,pad=.01,rounding_size=.035',facecolor=C['green_fill'],
  edgecolor=C['green'],lw=.7,linestyle=(0,(3,2)),zorder=0))
 txt(ax,2.12,.87,'DR-VT only: textual evidence',size=6.7,weight='bold')
 r=node(ax,1.20,1.12,.85,.45,'Retrieve text','top-$k_t$ chunks',kind='green',dash=True,fs=7.1,bs=6.3)
 t=node(ax,2.20,1.12,.85,.45,'Ground text','facts $e_t$',kind='green',dash=True,fs=7.1,bs=6.8)
 arr(ax,[s['S'],(.625,1.345),r['W']],kind='green',dash=True,label='query $r$',at=(.89,1.49),fs=6.0)
 index=node(ax,.16,.90,.85,.34,'Document pool\ntext index',dash=True,fs=6.1)
 arr(ax,[index['E'],(1.08,1.07),(1.08,.97),(1.625,.97),r['S']],dash=True)
 arr(ax,[r['E'],t['W']],kind='green',dash=True)
 arr(ax,[t['E'],(3.16,1.345),(3.16,2.57),(2.88,2.57),(2.88,2.76)],kind='green',dash=True,label='$e_t$',at=(3.10,2.68),fs=6.5)
 txt(ax,1.65,.72,'DR-V: solid route; DR-VT: add dashed text route',size=6.5)
 txt(ax,1.65,.48,'Direct and Search run in parallel.',size=6.5)
 txt(ax,1.65,.27,'Edit reads the draft and notes, not images.',size=6.5)

def adaptive(ax,prefix=''):
 setup(ax,prefix+'Adaptive-Refine',extra=.60)
 source=node(ax,.16,4.11,2.96,.25,'Question + retrieved images + text',fs=6.9)
 d=node(ax,.12,2.93,.85,.44,'Drafts','joint $J$ | text $T_d$',fs=7.7,bs=6.3)
 c=node(ax,1.10,2.93,1.05,.44,'Source checker','rank + quality',kind='purple',fs=7.05,bs=6.4)
 x,y,w,h=2.66,3.15,.66,.57
 p=Polygon([(x-w/2,y),(x,y+h/2),(x+w/2,y),(x,y-h/2)],closed=True,
  facecolor=C['green_fill'],edgecolor=C['green'],lw=.8,zorder=3)
 ax.add_patch(p)
 CHECKS.append((p,txt(ax,x,y,'Low\nquality?',size=6.2,weight='bold')))
 arr(ax,[d['E'],c['W']])
 arr(ax,[c['E'],(x-w/2,y)])
 stages=[]
 for px,title,body in [(.12,'Search','$r$'),(.71,'Locate','$L$'),(1.30,'Ground','$e_v$'),(1.89,'Edit','$R$')]:
  stages.append(node(ax,px,2.15,.48,.40,title,body,kind='green',fs=6.8,bs=6.6))
 for a,b in zip(stages,stages[1:]):arr(ax,[a['E'],b['W']],kind='green')
 arr(ax,[(x,y+h/2),(x,3.65),(.055,3.65),(.055,2.35),stages[0]['W']],kind='green',label='yes: refine',at=(1.30,3.65),fs=6.2)
 # Input-to-draft arrow crosses the refinement loop without joining it.
 ax.plot([.545,.545],[3.69,3.61],color='white',lw=2.4,zorder=2.5)
 ax.add_patch(FancyArrowPatch((.545,4.11),d['N'],arrowstyle='-|>',
  mutation_scale=5.2,lw=.8,color=C['blue'],zorder=2.6))
 # Refined R reuses the original source checker; no second checker is drawn.
 arr(ax,[stages[-1]['N'],(2.13,2.72),(1.80,2.72),(1.80,2.93)],kind='purple',label='$R$',at=(1.99,2.74),fs=6.5)
 ranked=node(ax,1.60,1.54,1.50,.44,'Rank available answers','$J,T_d$ and $R$ if produced',fs=7.1,bs=6.3)
 arr(ax,[(x+w/2,y),(3.20,y),(3.20,1.76),ranked['E']],label='no',at=(3.09,3.34),fs=6.2)
 arr(ax,[c['E'],(2.18,3.15),(2.18,2.85),(2.50,2.85),(2.50,2.10),(2.35,2.10),ranked['N']],kind='purple',label='$R$ score',at=(2.78,2.72),fs=6.1)
 txt(ax,.78,1.77,'Original drafts\nremain eligible',size=6.4)
 # Only the inputs used by a fitted rule need to be evaluated online.
 f=node(ax,.12,.65,.85,.60,'Policy inputs','first-match rank\nchecker scores',fs=7.0,bs=6.4)
 policy=node(ax,1.20,.65,.85,.60,'Model-specific\naction-policy','frozen tree',kind='purple',fs=6.6,bs=6.1)
 out=node(ax,2.15,.40,.95,.85,'Final route','keep answer\nvisual answer\ntext+image fusion',fs=7.3,bs=7.0)
 arr(ax,[ranked['S'],(2.35,1.38),(.545,1.38),f['N']],kind='purple',label='scores, when needed',at=(1.31,1.38),fs=5.9)
 arr(ax,[f['E'],policy['W']])
 arr(ax,[policy['S'],(1.625,.26),(2.625,.26),out['S']],kind='purple',label='learned thresholds',at=(2.17,.26),fs=6.0)
 txt(ax,.78,.33,'Overlap-only rules\ncan skip drafting.',size=6.2)

def check(fig):
 fig.canvas.draw();renderer=fig.canvas.get_renderer()
 for p,t in CHECKS:
  if p.figure is not fig:continue
  a=p.get_window_extent(renderer);b=t.get_window_extent(renderer)
  if b.x0<a.x0+.4 or b.x1>a.x1-.4 or b.y0<a.y0+.3 or b.y1>a.y1-.3:
   raise ValueError('Compact text exceeds node: '+t.get_text())
  if isinstance(p,Polygon):
   corners=[(b.x0,b.y0),(b.x0,b.y1),(b.x1,b.y0),(b.x1,b.y1)]
   if not p.get_path().transformed(p.get_transform()).contains_points(corners,radius=-.4).all():
    raise ValueError('Compact diamond overflow: '+t.get_text())

def export(fig,name):
 check(fig)
 # Preserve physical scale while allowing Adaptive-Refine extra vertical room.
 for ext in ['pdf','svg','png']:fig.savefig(OUT/(name+'.'+ext),dpi=300,pad_inches=0)
 plt.close(fig);print('Wrote',name,'PDF / SVG / PNG')

if __name__=='__main__':
 OUT.mkdir(exist_ok=True)
 heights=[3.70,3.70*4.70/4.10]
 for (name,draw),height in zip([('draft_refine_column',draft),('adaptive_refine_column',adaptive)],heights):
  fig=plt.figure(figsize=(3.25,height));ax=fig.add_axes([0,0,1,1]);draw(ax);export(fig,name)
 fig=plt.figure(figsize=(6.75,max(heights)))
 for (x,draw,label),height in zip([(.0,draft,'(a) '),(.5185,adaptive,'(b) ')],heights):
  fraction=height/max(heights)
  ax=fig.add_axes([x,1-fraction,.4815,fraction]);draw(ax,prefix=label)
 export(fig,'methods_side_by_side')
