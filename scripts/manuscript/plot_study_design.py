"""Unified Figure 1; all signal and probability glyphs are illustrative."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle,Ellipse,FancyArrowPatch,FancyBboxPatch,Rectangle
try:
    from audit_panel_alignment import require_matplotlib_panel_alignment
except ImportError:
    require_matplotlib_panel_alignment = None
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output-dir', type=Path, required=True)
parser.add_argument('--dpi', type=int, default=300)
args = parser.parse_args()
args.output_dir.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family':'Arial','font.size':8.5,'pdf.fonttype':42,'svg.fonttype':'none'})
INK='#252E38';GRAY='#596370';LIGHT='#F4F6F8';PURPLE='#7A60A2'
LILAC='#F4F0F8';TEAL='#087B89';PALE='#ECF5F6';ORANGE='#C98324';BLUE='#388EBD'
fig=plt.figure(figsize=(8.6,5.9),facecolor='white')
rects={'a':[.025,.395,.215,.555],'b':[.275,.395,.395,.555],
       'c':[.705,.395,.27,.555],'d':[.025,.045,.95,.285]}
axes={k:fig.add_axes(v,label=k) for k,v in rects.items()}
for ax in axes.values():
    ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
def text(ax,x,y,s,size=8.5,color=INK,weight='normal',ha='left',**kw):
    return ax.text(x,y,s,fontsize=size,color=color,fontweight=weight,ha=ha,va='center',
                   transform=ax.transAxes,linespacing=1.2,**kw)
def arrow(ax,a,b,color=GRAY,style='-|>',lw=.9,rad=0,shrinkA=2):
    p=FancyArrowPatch(a,b,transform=ax.transAxes,arrowstyle=style,mutation_scale=8,
        color=color,lw=lw,connectionstyle=f'arc3,rad={rad}',shrinkA=shrinkA,shrinkB=2,clip_on=False)
    ax.add_patch(p);return p
def box(ax,x,y,w,h,color=GRAY,fill=LIGHT,r=.018):
    bb=ax.get_window_extent();sx=bb.width;sy=bb.height
    radius=3.2*(r/.018)*fig.dpi/72/sx
    p=FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={radius}',
                    mutation_aspect=sx/sy,transform=ax.transAxes,
                    facecolor=fill,edgecolor=color,linewidth=.9)
    ax.add_patch(p);return p
def disk(ax,x,y,diameter_pt,color,edge=None):
    bb=ax.get_window_extent();diameter=diameter_pt*fig.dpi/72
    ax.add_patch(Ellipse((x,y),diameter/bb.width,diameter/bb.height,
        transform=ax.transAxes,facecolor=color,edgecolor=edge or 'none',lw=.9))
def title(ax,letter,s):
    text(ax,0,1.035,letter,11.5,weight='bold')
    text(ax,18/(ax.get_position().width*fig.get_figwidth()*72),1.035,s,10.4,weight='bold')
def bars(ax,x,y,w,h,values,color,gap=.024):
    bw=(w-gap*(len(values)-1))/len(values)
    for i,v in enumerate(values):
        ax.add_patch(Rectangle((x+i*(bw+gap),y),bw,h*v,transform=ax.transAxes,
                              facecolor=color,edgecolor='none'))
a=axes['a'];title(a,'a','Event response')
left,right,bottom,top=.22,.97,.19,.88
a.add_patch(Rectangle((left+.10*(right-left),bottom),.75*(right-left),top-bottom,transform=a.transAxes,
                      facecolor=PALE,edgecolor='none'))
tt=np.linspace(-2,18,300)
response=np.where(tt>0,(tt/4.7)**3*np.exp(-tt/1.8),0.)
response/=response.max()
hbo=.72*response+.018*np.sin(tt*1.15)
hbr=-.32*response+.012*np.cos(tt*1.05)
xx=left+(tt+2)/20*(right-left)
yy=lambda v:bottom+(v+.43)/1.43*(top-bottom)
a.plot([left,right],[yy(0),yy(0)],color='#AAB3BC',lw=.65)
a.plot(xx,yy(hbo),color=ORANGE,lw=2.1);a.plot(xx,yy(hbr),color=BLUE,lw=1.9)
a.plot([left,left],[bottom,top],color=INK,lw=.8)
a.plot([left,right],[bottom,bottom],color=INK,lw=.8)
for value in [0,5,10,15]:
    x=left+(value+2)/20*(right-left)
    a.plot([x,x],[bottom,bottom-.018],color=INK,lw=.7)
    text(a,x,bottom-.05,str(value),8.2,ha='center')
for value in [-.4,0,.4,.8]:
    y=yy(value);a.plot([left-.02,left],[y,y],color=INK,lw=.7)
    text(a,left-.05,y,f'{value:g}',8.2,ha='right')
text(a,(left+right)/2,.055,'Time from onset (s)',8.4,ha='center')
text(a,.015,.54,'Concentration (a.u.)',8.2,ha='center',rotation=90,rotation_mode='anchor')
text(a,.36,.94,'[0, 15) s',8.4,color=TEAL)
text(a,.33,.84,'MI onset',8,color=GRAY)
text(a,.68,.66,'HbO',9,color=ORANGE,weight='bold')
text(a,.68,.28,'HbR',9,color=BLUE,weight='bold')
b=axes['b'];title(b,'b','Dual-view encoding & control')
box(b,.06,.68,.92,.24);box(b,.06,.075,.92,.53,PURPLE,LILAC)
for y,ch,col in [(.86,'E',GRAY),(.55,'H',PURPLE)]:
    disk(b,.13,y,15,col)
    text(b,.13,y,ch,8.4,color='white',weight='bold',ha='center')
text(b,.20,.86,'Event statistics',9.1,weight='bold')
text(b,.91,.86,'LR',8.4,color=GRAY,weight='bold',ha='center')
bars(b,.25,.73,.14,.071,[.45,.95,.65],GRAY,.012)
for j in range(4):
    b.plot([.55+j*.013,.55+j*.013],[.738,.768+(j%2)*.02],color=GRAY,lw=.8)
b.plot([.77,.87],[.735,.79],color=GRAY,lw=1.5)
text(b,.32,.705,'Magnitude',7.9,color=GRAY,ha='center')
text(b,.57,.705,'Variability',7.9,color=GRAY,ha='center')
text(b,.82,.705,'Endpoint slope',7.9,color=GRAY,ha='center')
text(b,.20,.55,'Hemodynamic view',9.1,weight='bold')
u=np.linspace(0,1,100)
for delay,col in [(0,PURPLE),(.16,'#A18ABC'),(.31,'#C5B8D7')]:
    v=np.maximum(u-delay,0);g=v**3*np.exp(-9*v);g=g/max(g.max(),1e-12)
    b.plot(.25+.33*u,.38+.10*g,color=col,lw=1.4)
for j,col in enumerate(['#DDD4E7','#CCBDDD','#B79FCD','#9C7DB8','#7A60A2']):
    b.add_patch(Rectangle((.66+j*.048,.38),.037,.084,transform=b.transAxes,facecolor=col,edgecolor='none'))
text(b,.41,.342,'HRF: 0 / 2 / 4 s',8.1,color=PURPLE,ha='center')
text(b,.78,.342,'FIR: 0-3 ... 12-15 s',8.0,color=PURPLE,ha='center')
text(b,.20,.245,'Reassign delay / interval slots',8,color=PURPLE)
shades=[PURPLE,'#AA91C2','#D3C6E1']
for start,order in [(.25,[0,1,2]),(.55,[2,0,1])]:
    for j,k in enumerate(order):
        b.add_patch(Rectangle((start+j*.049,.17),.036,.045,transform=b.transAxes,
                             facecolor=shades[k],edgecolor='none'))
arrow(b,(.414,.192),(.52,.192),PURPLE)
text(b,.96,.192,'Timing-permuted\ncontrol',8,color=PURPLE,ha='right')
text(b,.52,.112,'Training-only stabilization  |  SGD',8.0,color=PURPLE,ha='center')
fork=(-.055,.57)
arrow(b,fork,(.055,.80),'#9FA9B3',shrinkA=0);arrow(b,fork,(.055,.34),'#9FA9B3',shrinkA=0)
c=axes['c'];title(c,'c','Fusion & decisions')
text(c,.23,.92,'Event',8.3,color=GRAY,ha='center')
text(c,.77,.92,'Hemodynamic',8.3,color=PURPLE,ha='center')
bars(c,.09,.77,.28,.175,[.51,.32,.17],GRAY,.026)
bars(c,.63,.77,.28,.175,[.29,.46,.25],PURPLE,.026)
text(c,.23,.719,'\u00d7 0.5',8.5,color=GRAY,ha='center')
text(c,.77,.719,'\u00d7 0.5',8.5,color=PURPLE,ha='center')
arrow(c,(.23,.68),(.475,.61),GRAY)
arrow(c,(.77,.68),(.525,.61),PURPLE)
disk(c,.5,.592,12,'white',TEAL)
text(c,.5,.592,'+',10,color=TEAL,ha='center')
arrow(c,(.5,.558),(.5,.51),TEAL)
box(c,.15,.305,.70,.20,TEAL,PALE)
text(c,.5,.465,'AHEF',9.2,color=TEAL,weight='bold',ha='center')
bars(c,.30,.345,.40,.15,[.40,.39,.21],TEAL,.035)
text(c,.5,.262,'Saved NITRC predictions',8.0,color=GRAY,ha='center')
arrow(c,(.43,.23),(.24,.175),TEAL)
arrow(c,(.57,.23),(.76,.175),TEAL)
box(c,.035,.085,.41,.085,TEAL,PALE)
box(c,.555,.085,.41,.085,PURPLE,LILAC)
text(c,.24,.127,'Rest | MI',8.3,ha='center')
text(c,.76,.127,'Left | Right',8.3,ha='center')
text(c,.24,.035,'Task detection',8.0,color=TEAL,ha='center')
text(c,.76,.035,'Hand discrimination',8.0,color=PURPLE,ha='center')
d=axes['d'];title(d,'d','Cohort-preserving participant holdout')
cohorts=[('NITRC\nstroke',15,10592,TEAL,'2 Hz'),('HEFMI-ICH\npatient',20,1470,TEAL,'2 Hz'),
 ('HEFMI-ICH\nhealthy',17,1500,GRAY,'2 Hz'),('FineMI',18,5760,GRAY,'Native grid'),
 ('Shin\n2017A',29,1740,GRAY,'Native grid')]
for j,(name,n,events,color,grid) in enumerate(cohorts):
    x=.006+j*.119;box(d,x,.27,.106,.56,color,PALE if j<2 else LIGHT)
    text(d,x+.053,.705,name,8.0,ha='center',weight='bold')
    text(d,x+.053,.51,f'n = {n}',8.2,ha='center',color=color,weight='bold')
    text(d,x+.053,.385,f'{events:,} events',7.9,ha='center',color=GRAY)
    text(d,x+.053,.205,grid,7.8,color=GRAY,ha='center')
text(d,.295,.082,'99 participants  |  21,062 task events',8.6,weight='bold',ha='center')
text(d,.295,-.025,'35 patients; 64 healthy participants',7.9,color=GRAY,ha='center')
arrow(d,(.607,.56),(.653,.56),TEAL)
text(d,.81,.92,'Within each cohort',8.5,weight='bold',ha='center')
def person(ax,x,y,color):
    from matplotlib.path import Path as MPath
    from matplotlib.patches import PathPatch
    width_pt=ax.get_position().width*fig.get_figwidth()*72
    height_pt=ax.get_position().height*fig.get_figheight()*72
    # One standard avatar outline, sized in points rather than axis fractions.
    def point(dx,dy):return (x+dx/width_pt,y+dy/height_pt)
    bb=ax.get_window_extent();diameter=6.6*fig.dpi/72
    ax.add_patch(Ellipse(point(0,8.5),diameter/bb.width,diameter/bb.height,
        transform=ax.transAxes,facecolor='white',edgecolor=color,lw=1.15))
    coords=[point(-6,-7),point(-6,-4),point(-6,2.5),point(0,2.5),
            point(6,2.5),point(6,-4),point(6,-7)]
    codes=[MPath.MOVETO,MPath.LINETO,MPath.CURVE3,MPath.CURVE3,
           MPath.CURVE3,MPath.CURVE3,MPath.LINETO]
    ax.add_patch(PathPatch(MPath(coords,codes),transform=ax.transAxes,
        facecolor='none',edgecolor=color,lw=1.15,capstyle='round',joinstyle='round'))
for x in [.688,.728,.768]:person(d,x,.53,GRAY)
person(d,.895,.53,TEAL)
d.plot([.82,.82],[.29,.77],color='#BBC3CB',lw=.8,ls=(0,(3,3)),transform=d.transAxes)
text(d,.728,.77,'Train',8.4,color=GRAY,weight='bold',ha='center')
text(d,.895,.77,'Hold out',8.4,color=TEAL,weight='bold',ha='center')
text(d,.728,.31,'Fit transforms\nand classifiers',7.9,color=GRAY,ha='center')
text(d,.895,.31,'Predict one\nparticipant',7.9,color=TEAL,ha='center')
arrow(d,(.89,.11),(.70,.11),GRAY,rad=-.15)
text(d,.81,-.025,'Rotate held-out participant',7.9,color=GRAY,ha='center')
fig.canvas.draw()
if require_matplotlib_panel_alignment is not None:
    require_matplotlib_panel_alignment(fig,axes=list(axes.values()),panel_ids=list(axes),
        row_groups=[{'id':'top','panels':['a','b','c']}],
        exemptions=[{'checks':['panel-width'],'panels':['a','b','c'],
            'reason':'Intentional unequal spans: signal, dual-view hero panel, fusion.'}],
        json_out=args.output_dir/'Figure_1_alignment.json',
        overlay_svg=args.output_dir/'Figure_1_alignment.svg',strict=True)
stem=args.output_dir/'Figure_1_study_design'
for suffix in ['pdf','svg']:fig.savefig(str(stem)+'.'+suffix)
fig.savefig(str(stem)+'.tiff',dpi=args.dpi,pil_kwargs={'compression':'tiff_lzw'})
fig.savefig(stem.with_suffix('.png'),dpi=args.dpi)
plt.close(fig)
(args.output_dir/'Figure_1_contract.json').write_text(json.dumps({
 'archetype':'schematic-led composite','backend':'Python/matplotlib',
 'claim':'Two views, temporal controls, fixed fusion and within-cohort holdout define evaluation.',
 'panels':['Event response','Dual-view features and temporal control','Fusion and post-hoc decisions','Separate cohort LOSO'],
 'cohorts':[{'name':n.replace('\n',' '),'n':k,'events':e,'grid':g} for n,k,e,_,g in cohorts],
 'response_and_probability_glyphs':'Illustrative, not measured data or fitted predictions.',
 'temporal_control':'HRF and FIR blocks reassigned separately before spatial stabilization; raw samples unchanged.',
 'statistic_matched_control':'Unchanged method specified in the caption.',
 'values_changed':False,'analysis_changed':False,'separate_e_f_panels':False,
},ensure_ascii=False,indent=2),encoding='utf8')
print('Unified four-panel Figure 1 exported; no result recalculated.')
