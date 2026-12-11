"""Static scientific figure from the exported current rows, without interpolation."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parents[1]
d=json.loads((P/'data/study_evidence.json').read_text())['current']
labels={'q3':'Qwen3-VL-2B','q35':'Qwen3.5-2B','gemma4_e4b':'Gemma-4-E4B'}
styles={'Visual RAG':('#777777','o'),'Text RAG':('#a76e00','s'),'VisDoM control':('#225ea8','D'),'DR-V':('#41ab5d','^'),'DR-VT':('#006d2c','v'),'Adaptive-Refine':('#b2182b','*')}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,3,figsize=(10,3.3),sharey=True)
for ax,(family,title) in zip(axes,labels.items()):
 for method,(color,marker) in styles.items():
  row=d[family][method]
  ax.scatter(row['mean_seconds'],row['avg3'],c=color,marker=marker,s=85 if marker=='*' else 42,label=method,zorder=3,edgecolor='white',linewidth=.4)
 ax.set_title(title);ax.set_xlabel('Mean online time (s)');ax.set_ylim(39,68);ax.set_xlim(left=0);ax.grid(alpha=.2,zorder=0)
axes[0].set_ylabel('Avg3 (%)')
handles,legend=axes[0].get_legend_handles_labels();fig.legend(handles,legend,loc='lower center',ncol=6,frameon=False,bbox_to_anchor=(.5,-.005),columnspacing=1.2)
fig.tight_layout(rect=(0,.08,1,1));fig.savefig(P/'figures/current_quality_latency.pdf',bbox_inches='tight');plt.close(fig)
print('Wrote figures/current_quality_latency.pdf')
