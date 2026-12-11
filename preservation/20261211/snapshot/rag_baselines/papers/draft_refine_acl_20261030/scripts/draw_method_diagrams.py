"""Editable vector schematics for the paper; no model calls or result changes.

Design reference: ChenLiu-1996/figures4papers, commit
0ddfbd3fc9892e804a3fa01ae46bd0d32617f2aa, scientific-figure-making.
Original drawing code and icons; no external artwork is copied.
"""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Rectangle
from matplotlib.path import Path as MplPath

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'figures'
C = dict(blue='#19323C', blue_fill='#E8EBEC', green='#F2545B',
         green_fill='#FEEEF0', teal='#F2545B', teal_fill='#FEEEF0',
         purple='#3D348B', purple_fill='#EEEDF7', ink='#272727',
         gray='#767676', light='#F7F8FA', line='#D9DEE5', white='#FFFFFF')
plt.rcParams.update({'font.family': ['DejaVu Sans', 'sans-serif'], 'font.size': 16,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
                     'mathtext.fontset': 'dejavusans', 'savefig.facecolor': 'white'})
TEXT_BOUNDS=[]

def text(ax, x, y, value, size=16, color=None, weight='normal', ha='center', va='center', mono=False):
    # Keep small text high-contrast; coral/indigo are accents; neutral labels preserve contrast.
    if color in [C['green'], C['teal'], C['purple']]:
        color = C['ink']
    return ax.text(x, y, value, fontsize=size, color=color or C['ink'],
                   fontweight=weight, ha=ha, va=va,
                   fontfamily='DejaVu Sans Mono' if mono else 'DejaVu Sans', zorder=6,
                   linespacing=1.35)

def panel(ax, xy, wh, tag, title, subtitle=None):
    x,y=xy;w,h=wh
    ax.add_patch(FancyBboxPatch((x,y),w,h, boxstyle='round,pad=0.02,rounding_size=.12',
                              facecolor='white',edgecolor=C['line'],linewidth=1.2,zorder=0))
    text(ax,x+.20,y+h-.30,tag,size=18,weight='bold',ha='left',color=C['blue'])
    text(ax,x+.64,y+h-.30,title,size=18,weight='bold',ha='left')
    if subtitle: text(ax,x+w-.20,y+h-.30,subtitle,size=12.5,color=C['gray'],ha='right')

def box(ax, x,y,w,h,title,body='',kind='blue', dashed=False, trained=False, title_size=16, body_size=15.5):
    color=C.get(kind,C['blue']);fill=C.get(kind+'_fill',C['light'])
    patch=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.015,rounding_size=.09',
                        facecolor=fill,edgecolor=color,linewidth=1.5,
                        linestyle=(0,(5,3)) if dashed else 'solid',zorder=3)
    ax.add_patch(patch)
    if body:
        a=text(ax,x+w/2,y+h*.72,title,size=title_size,weight='bold',color=color)
        b=text(ax,x+w/2,y+h*.32,body,size=body_size)
        TEXT_BOUNDS.extend([(ax,patch,a),(ax,patch,b)])
    else:
        a=text(ax,x+w/2,y+h/2,title,size=title_size,weight='bold',color=color)
        TEXT_BOUNDS.append((ax,patch,a))
    if trained:
        text(ax,x+w-.08,y+h-.11,'TRAINED',size=10.5,color=C['purple'],ha='right',weight='bold')
    return dict(x=x,y=y,w=w,h=h,W=(x,y+h/2),E=(x+w,y+h/2),N=(x+w/2,y+h),S=(x+w/2,y))

def arrow(ax, pts, color='ink', dashed=False, label=None, label_xy=None, label_size=13):
    verts=list(pts)
    path=MplPath(verts,[MplPath.MOVETO]+[MplPath.LINETO]*(len(verts)-1))
    ax.add_patch(FancyArrowPatch(path=path,arrowstyle='-|>',mutation_scale=14,
                                linewidth=1.65,color=C[color],
                                linestyle=(0,(5,3)) if dashed else 'solid',
                                capstyle='round',joinstyle='round',zorder=2))
    if label:
        x,y=label_xy
        t=text(ax,x,y,label,size=label_size,color=C[color])
        t.set_bbox(dict(facecolor='white',edgecolor='none',pad=1.0,alpha=.97))

def note(ax,x,y,w,h,value,kind='blue',size=13):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.02,rounding_size=.06',
                              facecolor=C[kind+'_fill'],edgecolor='none',zorder=0))
    text(ax,x+w/2,y+h/2,value,size=size,color=C[kind])

def canvas(height):
    fig=plt.figure(figsize=(14.8,height));ax=fig.add_axes([0,0,1,1]);ax.set_xlim(0,14.8);ax.set_ylim(0,height);ax.axis('off')
    return fig,ax

def finalize(fig,name):
    fig.canvas.draw();renderer=fig.canvas.get_renderer()
    for ax,patch,t in TEXT_BOUNDS:
        if ax.figure is not fig:continue
        pb=patch.get_window_extent(renderer);tb=t.get_window_extent(renderer)
        if tb.x0 < pb.x0+2 or tb.x1 > pb.x1-2 or tb.y0 < pb.y0+1 or tb.y1 > pb.y1-1:
            raise ValueError('Text exceeds node boundary: '+t.get_text())
        if isinstance(patch, Polygon):
            corners=[(tb.x0,tb.y0),(tb.x0,tb.y1),(tb.x1,tb.y0),(tb.x1,tb.y1)]
            polygon=patch.get_path().transformed(patch.get_transform())
            if not polygon.contains_points(corners,radius=-3).all():
                raise ValueError('Text exceeds diamond interior: '+t.get_text())
    for ext in ['pdf','svg','png']:
        fig.savefig(OUT/(name+'.'+ext),dpi=300,bbox_inches='tight',pad_inches=.04)
    plt.close(fig)
    print('Wrote',name,'PDF / SVG / 300-dpi PNG')

def draft_refine():
    fig,ax=canvas(6.7)
    text(ax,.25,6.37,'Draft-Refine',size=22,weight='bold',ha='left',color=C['blue'])
    text(ax,14.5,6.37,'One fixed pipeline; two evidence configurations',size=14,ha='right',color=C['gray'])
    panel(ax,(.12,.62),(14.56,5.35),'','Online generation: direct draft and evidence refinement')
    # Original inputs; the question is supplied to all generation stages.
    source=box(ax,.25,2.72,2.25,1.45,'Inputs',r'Question $q$'+'\nRetrieved pages $V$',kind='blue',title_size=17,body_size=15)
    direct=box(ax,3.35,4.35,2.05,.85,'Direct','Initial draft $d$',body_size=15.5)
    search=box(ax,3.35,2.45,2.05,.95,'Search','Evidence request $r$',kind='green',body_size=15.5)
    locate=box(ax,6.2,2.45,2.05,.95,'Locate','Select pages',kind='green',body_size=15.5)
    ground=box(ax,9.0,2.45,2.05,.95,'Ground','Visual facts $e_v$',kind='green',body_size=15.5)
    edit=box(ax,12.0,4.35,2.4,.85,'Edit','Revise the draft',kind='green',body_size=15.5)
    # Direct draft bypasses all evidence notes and remains an editor input.
    arrow(ax,[source['N'],(1.375,4.775),direct['W']],label='$q,V$',label_xy=(2.6,4.95))
    arrow(ax,[(source['E'][0],2.925),search['W']],color='green',label='$q$ only',label_xy=(2.9,2.65),label_size=12)
    arrow(ax,[direct['E'],edit['W']],color='blue',label='Keep the direct draft available',label_xy=(8.7,5.00),label_size=14)
    arrow(ax,[search['E'],locate['W']],color='green',label='$r$',label_xy=(5.8,3.13))
    arrow(ax,[locate['E'],ground['W']],color='green',label='$V_L$',label_xy=(8.61,3.15),label_size=13)
    arrow(ax,[ground['E'],(11.5,2.925),(11.5,4.55),(12.0,4.55)],color='green',label='$e_v$',label_xy=(11.55,3.75),label_size=14)
    arrow(ax,[(2.5,3.7),(7.225,3.7),locate['N']],color='green',label='Original pages $V$',label_xy=(5.7,3.91),label_size=13)
    # The text branch is optional by configuration, not a learned runtime choice.
    ax.add_patch(FancyBboxPatch((5.86,.69),5.48,1.18,boxstyle='round,pad=.03,rounding_size=.10',
                               facecolor=C['teal_fill'],edgecolor=C['teal'],linewidth=1.15,
                               linestyle=(0,(5,3)),zorder=0))
    text(ax,8.6,2.05,'DR-VT only: text branch',size=14,color=C['teal'],weight='bold')
    retrieve=box(ax,6.2,.86,2.05,.82,'Retrieve text',r'Top-$k_t$ chunks',kind='teal',dashed=True,title_size=17,body_size=15.5)
    tg=box(ax,9.0,.86,2.05,.82,'Ground text','Text facts $e_t$',kind='teal',dashed=True,title_size=17,body_size=15.5)
    arrow(ax,[search['S'],(4.375,1.27),retrieve['W']],color='teal',dashed=True,label='$r$',label_xy=(5.38,1.47))
    arrow(ax,[retrieve['E'],tg['W']],color='teal',dashed=True)
    arrow(ax,[tg['E'],(13.2,1.27),edit['S']],color='teal',dashed=True,label='$e_t$',label_xy=(13.44,2.6),label_size=15)
    arrow(ax,[edit['N'],(13.2,5.43)],color='blue')
    text(ax,13.2,5.52,'Answer',size=14,weight='bold',color=C['blue'])
    
    note(ax,.25,.77,3.75,.71,'DR-V: visual note only\nDR-VT: visual note + textual note',kind='blue',size=14)
    for x,kind,label,dashed in [(.48,'blue','Drafting and answer flow',False),(5.13,'green','Evidence collection and revision',False),(10.30,'green','DR-VT-only text branch',True)]:
        ax.add_patch(Rectangle((x,.18),.24,.21,facecolor='none' if dashed else C[kind+'_fill'],edgecolor=C[kind],linewidth=1.3,linestyle=(0,(3,2)) if dashed else 'solid',zorder=3))
        text(ax,x+.36,.285,label,size=13,ha='left',color=C[kind])
    finalize(fig,'draft_refine_overview')

def adaptive_refine():
    fig,ax=canvas(8.9)
    text(ax,.25,8.57,'Adaptive-Refine',size=22,weight='bold',ha='left',color=C['blue'])
    text(ax,14.5,8.57,'Online generation with frozen trained components',size=14,ha='right',color=C['gray'])
    panel(ax,(.12,.62),(14.56,7.51),'','Online generation: checker, refinement, and action policy')
    # Local drawing coordinates preserve the readable checking layout, shifted up.
    offset=-2.60
    def B(x,y,*args,**kwargs):
        n=box(ax,x,y+offset,*args,**kwargs)
        n['y']-=offset
        for k in ['W','E','N','S']:n[k]=(n[k][0],n[k][1]-offset)
        return n
    def T(x,y,*args,**kwargs):return text(ax,x,y+offset,*args,**kwargs)
    def A(pts,**kwargs):
        if kwargs.get('label_xy') is not None:
            x,y=kwargs['label_xy'];kwargs['label_xy']=(x,y+offset)
        return arrow(ax,[(x,y+offset) for x,y in pts],**kwargs)
    T(.47,9.97,'Inputs: question, images, text',size=13.5,ha='left',color=C['gray'])
    T(6.30,9.97,'Reuse cached evidence state\nfor each answer check',size=12.5,ha='right',color=C['purple'])
    drafts=B(.48,8.62,2.55,1.13,'Generate drafts','Joint $J$  |  Text $T_d$',body_size=15)
    checker=B(3.65,8.62,2.65,1.13,'Source checker',r'Quality $(s_c,s_f,s_m)$'+'\nRanking $s_r$',kind='purple',trained=True,title_size=17,body_size=15.5)
    selected=B(6.94,8.62,2.45,1.13,'Select a draft','Higher ranking score',body_size=15.5)
    cx,cy=10.84,9.185;dw,dh=2.20,1.45
    diamond=Polygon([(x,y+offset) for x,y in [(cx-dw/2,cy),(cx,cy+dh/2),(cx+dw/2,cy),(cx,cy-dh/2)]],closed=True,
                    facecolor=C['green_fill'],edgecolor=C['green'],linewidth=1.5,zorder=3)
    ax.add_patch(diamond)
    decision_text=T(cx,cy,'Any quality\nscore < $\\tau$?',size=13,color=C['green'],weight='bold')
    TEXT_BOUNDS.append((ax,diamond,decision_text))
    answer=B(12.45,8.62,1.95,1.13,'Selected','answer',body_size=15)
    search=B(.48,6.92,1.50,1.05,'Search','Request $r$',kind='green',title_size=16,body_size=15)
    locate=B(2.33,6.92,1.50,1.05,'Locate','Pages $L$',kind='green',title_size=16,body_size=15)
    ground=B(4.18,6.92,1.65,1.05,'Ground','Facts $e_v$',kind='green',title_size=16,body_size=15)
    edit=B(6.18,6.92,1.50,1.05,'Edit','Answer $R$',kind='green',title_size=16,body_size=15)
    rerank=B(11.95,6.92,2.45,1.05,'Rank again','Choose from $J,T_d,R$',title_size=15,body_size=15.5)
    A([drafts['E'],checker['W']]);A([checker['E'],selected['W']])
    A([selected['E'],(cx-dw/2,cy)])
    A([(cx+dw/2,cy),answer['W']],label='No',label_xy=(12.18,9.42),label_size=12.5)
    A([(cx,cy+dh/2),(cx,10.18),(.20,10.18),(.20,7.445),search['W']],color='green',label='Yes: collect evidence and revise',label_xy=(7.7,10.18),label_size=12)
    for left,right in [(search,locate),(locate,ground),(ground,edit)]:
        A([left['E'],right['W']],color='green')
    # R returns to the original checker, not to a second trained module.
    A([edit['N'],(6.93,8.12),(5.65,8.12),(5.65,8.62)],color='purple',label='Refined $R$',label_xy=(6.25,8.12),label_size=11.5)
    # A rechecked R bypasses the initial-draft threshold decision.
    A([checker['E'],(6.60,9.185),(6.60,8.40),(11.50,8.40),(11.50,7.445),rerank['W']],color='purple',label='$R$ score: rank again',label_xy=(9.1,8.40),label_size=12.5)
    A([rerank['N'],(13.175,8.30),(13.425,8.30),answer['S']],color='blue')
    T(5.15,6.53,'Keep both original drafts $J,T_d$ available for ranking',size=12.5,color=C['blue'])

    T(.48,5.98,'Model-specific action-policy',size=16,ha='left',weight='bold',color=C['blue'])
    features=B(.48,3.66,4.60,1.64,'Inputs to the action-policy','Text–image document overlap\n(first-match rank)\nSource checker scores (when needed)',title_size=17,body_size=14.7)
    tree=B(5.52,3.92,2.98,1.12,'Model-specific\naction-policy','Frozen decision tree',kind='purple',title_size=16,body_size=14)
    actions=B(9.03,3.66,5.37,1.64,'Chosen route → final answer','Keep selected answer  |  Visual answer\n(Text + image) modality fusion',title_size=16,body_size=15.5)
    A([features['E'],tree['W']])
    A([tree['S'],(7.01,3.4),(11.715,3.4),actions['S']],color='purple',label='Apply learned thresholds',label_xy=(9.3,3.4),label_size=13)
    A([answer['E'],(14.53,9.185),(14.53,5.45),(2.78,5.45),features['N']],color='purple',label='Source checker scores, when required',label_xy=(9.8,5.47),label_size=11.5)

    for x,kind,label in [(.48,'blue','Drafting and answer flow'),(5.13,'green','Conditional refinement'),(9.42,'purple','Trained source checker / action-policy')]:
        ax.add_patch(Rectangle((x,.18),.24,.21,facecolor=C[kind+'_fill'],edgecolor=C[kind],linewidth=1.3,zorder=3))
        text(ax,x+.36,.285,label,size=13,ha='left',color=C[kind])
    finalize(fig,'adaptive_refine_overview')

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    draft_refine();adaptive_refine()
