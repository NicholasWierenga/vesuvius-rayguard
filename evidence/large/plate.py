"""Matched single-plane CT figures. All labels and highlights derive from the recorded rays."""
from pathlib import Path
import json,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from .surface import DEPTHS,LABELS,Volume

PANELS={
    '1447_75':(263,214,0,'Fewer flags along a compressed band','benefit'),
    '1447_max':(265,232,0,'A bend with persistent local failures','residual'),
    '0139_max':(346,234,27,'A local regression against Guard','adverse'),
}
LABEL=['Bicubic','Linear','Guard','Preserve']
NAVY='#172d38'
MUTED='#425e68'
ACCENT='#006e65'
CYAN='#23f2ee'
GOLD='#ffcf5b'
RED='#ff5443'
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':NAVY})

def close_count(s):
    a=[np.linalg.norm(np.diff(s.astype(float),axis=i),axis=-1).ravel() for i in (0,1)]
    gap=np.concatenate(a)
    return dict(pairs=len(gap),near=int((gap<.25).sum()),median=float(np.median(gap)),
                p95=float(np.quantile(gap,.95)),expanded_1_5=int((gap>1.5).sum()))

def display(name,data,cache_dir,out):
    u,v,k,title,role=PANELS[name]
    case=data[name]
    rx,ry,rw,rh=case['box']
    scan=case['source']['id']
    micron=9.362 if scan=='0139' else 8.64
    root=out/'cache'/name
    arms={m:dict(np.load(root/(m+'.npz'))) for m in LABELS}
    stats=json.loads((root/'summary.json').read_text())
    sl=np.s_[v-22:v+22,u-32:u+32]
    pp=arms['bicubic']['p']
    signed=float(DEPTHS[k])
    layer=f'{signed:+.1f}'.replace('-','−')
    def bad(m):
        return arms[m]['lim'][sl][...,int(signed>0)]<=abs(signed)
    change=(bad('preserve')&~bad('guard')) if role=='adverse' else (bad('bicubic')&~bad('preserve'))
    line=int(change.sum(-1).argmax())
    positions=np.flatnonzero(change[line])
    col=int(positions[len(positions)//2])
    row_global=v-22+line
    col_global=u-32+col
    base=arms['bicubic']
    anchor=base['p'][row_global,col_global]
    endpoint=anchor+signed*base['d'][row_global,col_global]
    cross=(anchor+endpoint)/2
    cross[2]=endpoint[2]
    vol=Volume(cache_dir,case)
    xy,off=vol.xy(cross,32,22)
    del vol
    z,oy,ox=map(int,off)
    lo,hi=map(float,np.percentile(base['stack'],[1,99.5]))
    report=dict(crop=case['box'],layer=k,depth=signed,detail=[rx+u-32,ry+v-22,64,44],
            row=ry+row_global,anchor=[rx+col_global,ry+row_global],
            xy=[ox,oy,z,64,44],window=[lo,hi],methods={})
    W,H,res=2288,2150,120
    fig=plt.figure(figsize=(W/res,H/res),dpi=res,facecolor='white')
    def text(x,y,s,size=12,color=NAVY,weight='normal',**options):
        fig.text(x/W,1-y/H,s,size=size,color=color,weight=weight,va='top',**options)
    def axis(x,y,w,h):
        ax=fig.add_axes([x/W,(H-y-h)/H,w/W,h/H])
        ax.set_axis_off()
        return ax
    def raster(ax,array):
        ax.imshow(array,cmap='gray',interpolation='nearest',vmin=lo,vmax=hi,aspect='auto')
    def rule(y):
        fig.add_artist(plt.Line2D([72/W,1-72/W],[1-y/H,1-y/H],transform=fig.transFigure,color='#d9e2e4',lw=.9))
    def bar(ax,x,y,length):
        ax.plot([x,x+length],[y,y],lw=3.8,color='black',solid_capstyle='butt')
        ax.plot([x,x+length],[y,y],lw=2.1,color='white',solid_capstyle='butt')
    text(72,34,f'PHerc. {scan.lstrip("0")}    /    {title}',25,weight='bold')
    text(72,102,f'Layer {layer} voxels    •    512 × 512 surface pixels from ({rx}, {ry})    •    Cell flags span all 28 unit-spaced layers    •    Matched CT window {lo:.0f}–{hi:.0f}',14,MUTED)
    rule(155)
    text(72,805,'Local detail',16,weight='bold')
    text(281,807,'64 × 44 pixels in the outlined box. Side ticks locate the depth section below. Counts use the displayed offset.',13,MUTED)
    text(72,1310,'Depth section',16,weight='bold')
    text(311,1312,f'Surface row {ry+row_global}, columns {rx+u-32}–{rx+u+31}. Top to bottom runs from −13.5 to +13.5 voxels.',13,MUTED)
    text(72,1617,'Native XY',16,weight='bold')
    text(254,1619,f'Z = {z}   •   X right, Y down   •   64 × 44 voxels   •   Markers within ±0.5 voxel   •   White bar = 10 voxels ({10*micron:.1f} µm)',13,MUTED)
    for j,m in enumerate(LABELS):
        x=72+544*j
        obj=arms[m]
        title_color=ACCENT if m in ('guard','preserve') else NAVY
        text(x,182,LABEL[j],17,title_color,'bold')
        text(x,225,f"{stats[m]['cells']:,} flagged cells   ·   max center shift {stats[m]['maxshift']:.2f} vox",10.9,MUTED)
        ax=axis(x,263,512,512)
        raster(ax,obj['stack'][k])
        for color,width in [('black',2.2),(GOLD,1.05)]:
            ax.add_patch(Rectangle((u-32-.5,v-22-.5),64,44,linewidth=width,fill=False,edgecolor=color))
        bar(ax,18,489,64)
        ax=axis(x,856,512,352)
        detail=obj['stack'][k][sl]
        raster(ax,detail)
        for start,stop in ((-.5,-1.8),(63.5,64.8)):
            ax.plot([start,stop],[line,line],color=ACCENT,lw=2.4,clip_on=False)
        ax.set_xlim(-.5,63.5);ax.set_ylim(43.5,-.5)
        p=obj['p'][sl]
        qs=p+np.float32(signed)*obj['d'][sl]
        risk=bad(m)
        measures=close_count(qs)
        measures.update(failed_positions=int(risk.sum()),full_window_cells=stats[m]['cells'],
                        total_samples=stats[m]['valid'],center_max=stats[m]['maxshift'],
                        center_spacing=close_count(p))
        text(x,1225,f"{int(risk.sum()):,} flagged positions   ·   {measures['near']:,} close pairs",12.2,NAVY,'bold')
        ax=axis(x,1355,512,224)
        raster(ax,obj['stack'][:,row_global,u-32:u+32])
        for start,stop in ((-.5,-1.8),(63.5,64.8)):
            ax.plot([start,stop],[k,k],color=ACCENT,lw=2.4,clip_on=False)
        ax.set_xlim(-.5,63.5);ax.set_ylim(27.5,-.5)
        ax=axis(x,1665,512,352)
        raster(ax,xy)
        for a,include,color,metric in [(p,np.ones_like(risk),CYAN,'centers'),
                                        (qs,~risk,GOLD,'positive'),(qs,risk,RED,'flagged')]:
            select=(np.abs(a[...,2]-z)<=.5)&include
            select&=(a[...,0]>=ox-.5)&(a[...,0]<ox+63.5)&(a[...,1]>=oy-.5)&(a[...,1]<oy+43.5)
            ax.scatter(a[...,0][select]-ox,a[...,1][select]-oy,c=color,s=8,edgecolors='#18242a',linewidths=.22)
            measures['xy_'+metric]=int(select.sum())
        ax.set_xlim(-.5,63.5);ax.set_ylim(43.5,-.5)
        bar(ax,2,40.5,10)
        report['methods'][m]=measures
    centers_in_plane=any(v['xy_centers'] for v in report['methods'].values())
    center_key='Surface centers' if centers_in_plane else 'Centers off plane'
    for i,(x,color,s) in enumerate([(75,CYAN,center_key),(403,GOLD,'Model-clear samples'),(744,RED,'Flagged samples')]):
        fig.add_artist(plt.Line2D([x/W],[1-2054/H],marker='o',color=color,markeredgecolor=NAVY,
                                 markeredgewidth=.6,markersize=8,transform=fig.transFigure))
        text(x+20,2041,s,12.6,NAVY)
    text(1116,2041,'Close pairs are adjacent queries less than 0.25 voxel apart. Top bar = 64 pixels.',12.4,MUTED)
    rule(2080)
    text(72,2097,'Vesuvius Challenge CT and mesh    •    Giorgio Angelotti et al.    •    CC BY-NC 4.0    •    Cropped, resampled, contrast-adjusted and annotated',11.8,MUTED)
    fig.savefig(out/f'{name}.png',dpi=res)
    plt.close(fig)
    return report
