"""Render final manuscript Figure 2 from the retained descriptive contrasts."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

try:
    from audit_panel_alignment import require_matplotlib_panel_alignment
except ImportError:
    require_matplotlib_panel_alignment = None

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--source', type=Path, required=True)
parser.add_argument('--output-dir', type=Path, required=True)
parser.add_argument('--dpi', type=int, default=300)
args = parser.parse_args()
args.output_dir.mkdir(parents=True, exist_ok=True)
with args.source.open(encoding='utf8') as source:
    rows=list(csv.DictReader(source))
contrasts=[('AHEF','timing_permuted_fusion'),('hemodynamic_branch','timing_permuted_branch')]
metrics=['auc_rest_vs_mi','auc_left_vs_right']
selected=[]
for model,reference in contrasts:
    for metric in metrics:
        match=[r for r in rows if r['kind']=='paired_difference' and r['model']==model and r['reference']==reference and r['metric']==metric]
        assert len(match)==1,(model,reference,metric)
        selected.append(match[0])

plt.rcParams.update({'font.family':'Arial','font.size':9,'axes.titlesize':10,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':9,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.linewidth':.6})
fig,axes=plt.subplots(1,2,figsize=(7.0866,2.6),sharex=True,sharey=True)
fig.subplots_adjust(left=.20,right=.97,bottom=.25,top=.76,wspace=.23)
for j,(ax,title) in enumerate(zip(axes,['AHEF\nvs timing-permuted fusion','Hemodynamic branch\nvs timing-permuted branch'])):
    for k,(y,c) in enumerate(zip([1,0],['#187B83','#B7782D'])):
        r=selected[j*2+k]
        v,lo,hi=[float(r[f]) for f in ['value','ci_low','ci_high']]
        ax.errorbar(v,y,xerr=[[v-lo],[hi-v]],fmt='o',color=c,ecolor=c,markersize=5.5,elinewidth=1.4,capsize=3,zorder=3)
    ax.axvline(0,color='#777777',linestyle='--',linewidth=.7,zorder=1)
    ax.set(xlim=(-.006,.08),ylim=(-.65,1.65),xticks=[0,.02,.04,.06,.08],yticks=[1,0],yticklabels=['Rest vs imagery','Left vs right'],xlabel='AUC difference')
    ax.tick_params(axis='y',length=0,pad=8)
    ax.tick_params(axis='x',length=3)
    ax.set_title(title,pad=16,fontsize=8.7)
    ax.text(-.02,1.22,chr(ord('a')+j),transform=ax.transAxes,fontsize=12,fontweight='bold',ha='left',va='bottom')
fig.text(.20,.07,'Positive values favor intact temporal assignment',fontsize=8,color='#444444')
fig.canvas.draw()
out=args.output_dir/'Figure_2_task_decomposition'
if require_matplotlib_panel_alignment is not None:
    require_matplotlib_panel_alignment(fig,json_out=out.with_suffix('.alignment.json'),overlay_svg=out.with_suffix('.alignment.svg'),strict=True)
for suffix in ('pdf', 'svg'):
    fig.savefig(out.with_suffix('.'+suffix))
fig.savefig(out.with_suffix('.tiff'),dpi=args.dpi,pil_kwargs={'compression':'tiff_lzw'})
fig.savefig(out.with_suffix('.png'),dpi=args.dpi)
plt.close(fig)
(args.output_dir/'Figure_2_source_rows.json').write_text(json.dumps({'source':args.source.name,'selection':'Two named matched contrasts, two task AUC metrics; no new calculation of estimates or intervals','rows':selected},ensure_ascii=False,indent=2),encoding='utf8')
print('Rendered four existing estimate/interval rows without recalculating statistics.')
