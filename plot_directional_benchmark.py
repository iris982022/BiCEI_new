#!/usr/bin/env python3
"""Render an eight-panel benchmark from completed numerical results.

Reads the saved metrics and distributions produced by benchmark_bi_v4.py.
"""
from pathlib import Path
import argparse,os,json,hashlib
os.environ.setdefault('MPLCONFIGDIR',str(Path(os.environ.get('TMPDIR','/tmp'))/'bicei_plot_cache'))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.colors import to_rgba
from matplotlib.ticker import FormatStrFormatter
import xml.etree.ElementTree as ET

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--results',type=Path,required=True,help='Output directory from a completed benchmark_bi_v4.py run.')
parser.add_argument('--out_dir',type=Path,required=True)
parser.add_argument('--full-range',action='store_true',help='Display all finite observations, including RMSE tails.')
parser.add_argument('--allow-synthetic',action='store_true',help='For implementation checks only; render an explicit synthetic-data label.')
args=parser.parse_args()
DATA=args.results.resolve();OUT=args.out_dir.resolve()
if OUT.exists():parser.error('Output directory exists; choose a new directory.')
status=json.loads((DATA/'completed.json').read_text())
assert status['status']=='complete'
synthetic=bool(status.get('synthetic_check',False))
assert args.allow_synthetic or not synthetic,'Refusing to render synthetic data as manuscript results.'
METHODS=['GlobalMean','CondMean','Tree16+Cond','PCR16+Cond','BiCEI']
COLORS=['#59595b','#7d9490','#c5a885','#bc7f75','#8b494c']
RED='#ac3035';INK='#252529';NAVY='#191454'
LABELS=['Global\nMean','Cond\nMean','Tree16\n+Cond','PCR16\n+Cond','BiCEI']
plt.rcParams.update({'font.family':['Arial','DejaVu Sans'],'font.size':14,'axes.labelsize':15,'xtick.labelsize':13,'ytick.labelsize':13,
 'svg.fonttype':'none','svg.hashsalt':'bicei-directional-benchmark','axes.unicode_minus':True,'savefig.facecolor':'white','figure.facecolor':'white'})
full=pd.read_csv(DATA/'metrics.tsv',sep='\t').set_index(['task','method'])
assert full.index.is_unique
rows=[];dist={};drawn=[]
for task in ['Editing','Expression']:
 reference=None
 for m in METHODS:
  row=full.loc[(task,m)]
  with np.load(DATA/'distributions'/(task+'_'+m.replace('+','_')+'.npz'),allow_pickle=False) as z:
   dat={k:z[k].copy() for k in z.files}
  if reference is None:reference=dat
  for key in ['sample_index','sample_count','feature_index']:np.testing.assert_array_equal(dat[key],reference[key])
  assert dat['sample_count'].sum()==row.evaluation_entries
  np.testing.assert_allclose(np.sqrt(dat['sample_sse'].sum()/dat['sample_count'].sum()),row.rmse,rtol=1e-10)
  np.testing.assert_allclose(1-row.rmse**2/row.target_variance,row.r2,atol=1e-10)
  for key,column,count in [('sample_r','sample_r_median','sample_n'),('feature_rmse','feature_rmse_median','feature_n')]:
   ar=dat[key];ar=ar[np.isfinite(ar)]
   assert len(ar)==row[count]
   np.testing.assert_allclose(np.median(ar),row[column],rtol=1e-10)
  dist[(task,m)]=dat
  rows.append({'task':task,'method':m,**row.to_dict()})
OUT.mkdir(parents=True,exist_ok=False)
fig,axes=plt.subplots(4,2,figsize=(14.2,17.8),dpi=160)
fig.subplots_adjust(left=.078,right=.985,bottom=.081,top=.936,hspace=.70,wspace=.29)
bar_texts=[]; median_artists=[]

def style(ax,title,letter):
    ax.set_title(title,loc='left',fontsize=16.3,fontweight='bold',color=NAVY,pad=15)
    ax.text(-.145,1.065,letter,transform=ax.transAxes,fontsize=20,fontweight='bold',ha='left',va='bottom',color=INK)
    ax.spines[['top','right']].set_visible(False)
    for s in ['bottom','left']:ax.spines[s].set_color('#77777a');ax.spines[s].set_linewidth(.8)
    ax.grid(axis='y',color='#d4d4d9',linestyle=(0,(3,3)),linewidth=.7,zorder=0)
    ax.set_axisbelow(True);ax.tick_params(length=3,color='#77777a',pad=5)

def num(v,kind):
    if kind=='editing_error':return f'{v:.4f}'
    if 0<abs(v)<.001:return f'{v:.4f}'
    return f'{v:.3f}'

def bars(ax,task,keys,letter):
    n=len(keys);width=.16
    for j,m in enumerate(METHODS):
        for k,key in enumerate(keys):
            v=float(full.loc[(task,m),key]);x=k+(j-2)*width
            ax.bar(x,v,width=width,color=COLORS[j],edgecolor='#666267',lw=.7,zorder=3)
            label=num(v,'editing_error' if task=='Editing' and keys==['mae','rmse'] else 'other')
            txt=ax.annotate(label,(x,v),xytext=(0,(5+18*(j%2)) if v>=0 else -6),textcoords='offset points',ha='center',va='bottom' if v>=0 else 'top',fontsize=13.1,fontweight='bold' if m=='BiCEI' else 'normal',color=RED if m=='BiCEI' else INK,zorder=7,clip_on=False)
            bar_texts.append((ax,txt,v,x))
            drawn.append({'panel':letter,'task':task,'method':m,'metric':key,'value':v,'label':label})
    ax.set_xticks(range(n),['Pearson','Spearman','R²'] if n==3 else ['MAE','RMSE'],fontsize=15,fontweight='bold')
    ax.set_xlim(-.53,n-.47);ax.axhline(0,color='#77777a',lw=.8)
    if n==3:
        if task=='Editing':ax.set_ylim(0,1.36);ax.set_yticks([0,.2,.4,.6,.8,1.0])
        else:ax.set_ylim(-.36,.70);ax.set_yticks([-.2,0,.2,.4,.6])
    else:
        if task=='Editing':ax.set_ylim(0,.064);ax.set_yticks([0,.01,.02,.03,.04,.05]);ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
        else:ax.set_ylim(0,1.30);ax.set_yticks([0,.2,.4,.6,.8,1.0])

zoom_counts={}
def distributions(ax,task,key,letter,limits,ticks):
    if args.full_range:
        all_values=np.concatenate([dist[(task,m)][key][np.isfinite(dist[(task,m)][key])] for m in METHODS])
        if key=='feature_rmse':
            limits=(0,float(all_values.max())*1.055);ticks=np.linspace(0,limits[1],6)
        else:
            limits=(min(0,float(all_values.min())-.025),min(1.025,float(all_values.max())+.04));ticks=np.linspace(*limits,6)
    arrays=[]
    rng=np.random.default_rng(42)
    for i,(m,c) in enumerate(zip(METHODS,COLORS)):
        a=dist[(task,m)][key];a=a[np.isfinite(a)];arrays.append(a)
        x=np.clip(rng.normal(i+1,.069,len(a)),i+1-.235,i+1+.235)
        ax.scatter(x,a,s=3.0,color=c,alpha=.20,lw=0,rasterized=False,zorder=2,clip_on=True)
    bp=ax.boxplot(arrays,positions=np.arange(1,6),widths=.46,patch_artist=True,showfliers=False,whis=1.5,
         medianprops={'color':'#343437','lw':1.15},whiskerprops={'color':'#59595b','lw':.9},capprops={'color':'#59595b','lw':.9},zorder=3)
    for patch,c in zip(bp['boxes'],COLORS):patch.set_facecolor(to_rgba(c,.24));patch.set_edgecolor(c);patch.set_linewidth(.9)
    for i,(m,c,a) in enumerate(zip(METHODS,COLORS,arrays)):
        v=float(np.median(a));label=f'{v:.4f}' if key=='feature_rmse' and task=='Editing' else num(v,'other')
        t=ax.text(i+1,v,label,fontsize=14.2,fontweight='bold',ha='center',va='center',color=RED if m=='BiCEI' else INK,
               bbox={'boxstyle':'square,pad=0.26','facecolor':'white','edgecolor':'#dddddf','linewidth':.55,'alpha':1},zorder=6)
        median_artists.append(t)
        drawn.append({'panel':letter,'task':task,'method':m,'metric':key+'_median','value':v,'label':label,'n':len(a)})
        above=int((a>limits[1]).sum());below=int((a<limits[0]).sum());zoom_counts[f'{letter}/{m}']={'below':below,'above':above,'n':len(a)}
        assert below==0 or not args.full_range
        if above:
            ax.text(i+1,.96,f'↑ {above}',transform=ax.get_xaxis_transform(),ha='center',va='top',fontsize=11.5,color=RED if m=='BiCEI' else '#535357',bbox={'facecolor':'white','edgecolor':'none','pad':1.2},zorder=7)
    ax.set_xlim(.48,5.52);ax.set_ylim(*limits);ax.set_yticks(ticks)
    if key=='feature_rmse' and task=='Editing':ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.set_xticks(np.arange(1,6),LABELS,fontsize=13.5,fontweight='bold')
    for i,t in enumerate(ax.get_xticklabels()):
        if METHODS[i]=='BiCEI':t.set_color(RED)
    for i,(m,a) in enumerate(zip(METHODS,arrays)):
        ax.text(i+1,-.245,f'(n={len(a):,})',transform=ax.get_xaxis_transform(),ha='center',va='top',fontsize=11.4,color=RED if m=='BiCEI' else INK)
    ax.set_ylabel('Per-sample Pearson r' if key=='sample_r' else 'Per-site RMSE' if task=='Editing' else 'Per-gene RMSE',fontsize=15,fontweight='bold',labelpad=8)

for col,task in enumerate(['Editing','Expression']):
    direction='I from E' if col==0 else 'E from I'
    bars(axes[0,col],task,['pearson','spearman','r2'],'AB'[col]);style(axes[0,col],direction+' benchmark: correlation metrics','AB'[col])
    bars(axes[1,col],task,['mae','rmse'],'CD'[col]);style(axes[1,col],direction+' benchmark: error metrics','CD'[col])
    limits=(.20,1.025) if col==0 else (-.50,.90)
    ticks=[.2,.4,.6,.8,1.0] if col==0 else [-.4,-.2,0,.2,.4,.6,.8]
    distributions(axes[2,col],task,'sample_r','EF'[col],limits,ticks);style(axes[2,col],task+' performance across samples','EF'[col])
    limits=(0,.15) if col==0 else (.15,1.65)
    ticks=[0,.03,.06,.09,.12,.15] if col==0 else [.25,.5,.75,1.0,1.25,1.5]
    distributions(axes[3,col],task,'feature_rmse','GH'[col],limits,ticks);style(axes[3,col],task+' performance across '+('sites' if col==0 else 'genes'),'GH'[col])
legend_order=[4,0,1,2,3]
fig.legend([Patch(facecolor=COLORS[i],edgecolor='#666267',linewidth=.7) for i in legend_order],[METHODS[i] for i in legend_order],
       loc='upper center',ncol=5,frameon=False,fontsize=15,handlelength=1.5,handletextpad=.5,columnspacing=1.6,bbox_to_anchor=(.53,.989))
fig.text(.53,.013,'All finite observations are displayed.' if args.full_range else 'G, H: ↑ marks the number of points above the displayed range; boxes and medians use all observations.',ha='center',fontsize=12.2,color='#55555a')
# Resolve value-label collisions while keeping each label centered on its bar.
fig.canvas.draw();renderer=fig.canvas.get_renderer()
for ax in axes[:2].flat:
    items=[(t,v,x) for a,t,v,x in bar_texts if a is ax]
    placed=[]
    for t,v,x in items:
        for attempt in range(40):
            box=t.get_window_extent(renderer).expanded(1.035,1.13)
            if not any(box.overlaps(b) for b in placed):break
            px,py=t.get_position();t.set_position((px,py+(4 if v>=0 else -4)))
        else:raise AssertionError('Unable to place value label')
        placed.append(t.get_window_extent(renderer).expanded(1.035,1.13))
        dy=t.get_position()[1]
        if abs(dy)>10:
            ax.annotate('',xy=(x,v),xytext=(0,dy-(3 if v>=0 else -3)),textcoords='offset points',arrowprops={'arrowstyle':'-','color':'#aaaaaf','lw':.5},zorder=5)
fig.canvas.draw();renderer=fig.canvas.get_renderer()

fig.canvas.draw();renderer=fig.canvas.get_renderer()
W,H=fig.canvas.get_width_height()
for t in [v[1] for v in bar_texts]+median_artists:
 bb=t.get_window_extent(renderer)
 assert bb.x0>=0 and bb.y0>=0 and bb.x1<=W and bb.y1<=H,('clipped annotation',t.get_text())
if synthetic:fig.text(.53,.037,'SYNTHETIC IMPLEMENTATION CHECK - NOT MANUSCRIPT RESULTS',ha='center',color='red',weight='bold')
pd.DataFrame(rows).to_csv(OUT/'selected_metrics.tsv',sep='\t',index=False)
pd.DataFrame(drawn).to_csv(OUT/'displayed_values.tsv',sep='\t',index=False)
fig.savefig(OUT/'directional_benchmark.svg',format='svg',facecolor='white')
fig.savefig(OUT/'directional_benchmark.png',dpi=150,facecolor='white')
plt.close(fig)
svg=ET.parse(OUT/'directional_benchmark.svg');ns={'s':'http://www.w3.org/2000/svg'}
texts=[''.join(x.itertext()) for x in svg.findall('.//s:text',ns)]
assert all(x in texts for x in list('ABCDEFGH'))
assert all(x['label'] in texts for x in drawn)
assert not svg.findall('.//s:image',ns),'SVG must be fully vector'
report={'status':'passed','synthetic_check':synthetic,'selected_models':METHODS,'displayed_values':len(drawn),'source_metrics_sha256':hashlib.sha256((DATA/'metrics.tsv').read_bytes()).hexdigest(),
 'full_range':args.full_range,'axis_clipping_counts':zoom_counts,'numeric_labels_match_source':True,'svg_all_vector':True}
(OUT/'plot_audit.json').write_text(json.dumps(report,indent=2)+'\n')
print('Saved',OUT/'directional_benchmark.svg')
