"""Make the paired physical-box plot from the numerical results only.

Run python -m evidence.boxes.plot from the checkout. Requires Matplotlib.
"""
from pathlib import Path
import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
MESHES = ("0009B", "0139", "0343P", "0500P2", "1447")
BENDS = ("50","75","90","max")
COMPARATORS = ("bicubic","gauss10_rollback")
N = 24**3
INK, MUTED, GRID = "#142b40", "#425a6c", "#dae3e8"
GAIN, LOSS, TIE = "#006c68", "#b5401a", "#516376"


def differences(folder):
    with (folder/"results.csv").open(encoding="utf-8",newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["method"]=="idw"]
    hits = {(r["id"],r["window"],r["arm"]):int(r["within_5"]) for r in rows}
    pairs = [(m,w) for m in MESHES for w in BENDS]+[(m,"control") for m in MESHES]
    if len(hits)!=125 or len(rows)!=125 or any(int(r["total"])!=N for r in rows):
        raise ValueError("expected five paired methods and 13,824 targets per box")
    result = {c:[hits[m,w,"guard"]-hits[m,w,c] for m,w in pairs] for c in COMPARATORS}
    with (folder/"summary.csv").open(encoding="utf-8",newline="") as f:
        ref = {r["group"]:r for r in csv.DictReader(f)
               if r["method"]=="idw" and r["arm"]=="guard"}
    for c,ds in result.items():
        for group,part in (("bend",ds[:20]),("control",ds[20:])):
            observed = (sum(part),sum(d>0 for d in part),sum(d==0 for d in part),
                        sum(d<0 for d in part),min(part))
            expected = tuple(int(ref[group][c+"_"+k]) for k in ("delta","wins","ties","losses","worst"))
            if observed!=expected:
                raise ValueError(f"paired results disagree with summary for {group}, {c}")
    return pairs,result


def signed(n):
    return ("+" if n>0 else "−" if n<0 else "")+str(abs(n))


def plot(folder,out):
    pairs,results = differences(folder)
    fig = plt.figure(figsize=(11.5,11.65),facecolor="white")
    def text(x,y,s,size=10,color=INK,weight="normal",align="left"):
        fig.text(x,y,s,ha=align,va="center",fontsize=size,color=color,
                 fontfamily="DejaVu Sans",fontweight=weight)
    def rule(y,color=GRID,width=.7):
        fig.add_artist(Line2D([.036,.965],[y,y],transform=fig.transFigure,lw=width,color=color))
    def style(d):
        return (GAIN,"o") if d>0 else (LOSS,"v") if d<0 else (TIE,"D")

    text(.038,.962,"CT recovery with Guard",22,weight="bold")
    text(.038,.927,"A voxel counts as recovered if its estimate is within five 8-bit CT levels of the scan.",11,MUTED)
    text(.038,.895,"Change in recovery rate (percentage points)",10.2,weight="bold")
    for x,delta,label in ((.595,1,"Gain"),(.703,-1,"Loss"),(.812,0,"Tie")):
        c,m=style(delta)
        fig.add_artist(Line2D([x],[.895],transform=fig.transFigure,marker=m,
                               ms=6,mec=c,mfc=c if delta else "white",mew=1.2))
        text(x+.015,.895,label,10,c,"bold")
    rule(.87,INK,1)

    first,step=.759,.0254
    ys=[first-step*(i+.32*(i//4)) for i in range(20)]
    ys += [ys[-1]-step*(i+2.35) for i in range(5)]
    text(.038,.84,"20 bends",12.5,weight="bold")
    text(.038,.798,"Input",9,MUTED,"bold")
    text(.133,.798,"Rank",9,MUTED,"bold")
    for g,m in enumerate(MESHES):
        text(.038,ys[g*4],m,10.4,weight="bold")
        if g:
            rule((ys[g*4]+ys[g*4-1])/2)
    for i,((mesh,window),y) in enumerate(zip(pairs,ys)):
        if i<20:
            text(.133,y,window if window=="max" else window+"th",9.3,MUTED)
        else:
            text(.038,y,mesh,10.4,weight="bold")
    rule(ys[19]-step*.67,INK,1)
    control_y=ys[19]-step*1.42
    text(.038,control_y,"5 controls",11.5,weight="bold")

    panels = ((.21,.289,.568,"Guard vs. native bicubic"),
              (.607,.289,.965,"Guard vs. Gaussian σ10 + rollback"))
    for comp,(x,width,right,title) in zip(COMPARATORS,panels):
        values=results[comp]
        bends=values[:20]
        nwin,nloss=sum(d>0 for d in bends),sum(d<0 for d in bends)
        change=100*sum(bends)/(N*len(bends))
        text(x,.848,title,11.6,weight="bold")
        text(x,.824,f"{change:+.2f} pp     {nwin} wins, {nloss} loss"+("es" if nloss!=1 else ""),10,MUTED)
        text(right,.798,"Δ voxels",9,MUTED,"bold","right")
        xmin,xmax=-1.8,4.15
        for t in range(-1,5):
            tx=x+width*(t-xmin)/(xmax-xmin)
            text(tx,.798,signed(t),9,MUTED,align="center")
        for start,end in ((0,20),(20,25)):
            top,bottom=ys[start]+step*.48,ys[end-1]-step*.48
            ax=fig.add_axes([x,bottom,width,top-bottom],facecolor="none")
            ax.set_xlim(xmin,xmax)
            ax.set_ylim(bottom,top)
            ax.set_axis_off()
            for t in range(-1,5):
                ax.axvline(t,color="#7b8e9b" if t==0 else GRID,lw=1.1 if t==0 else .55,zorder=1)
            for i in range(start,end):
                v,y=values[i],ys[i]
                pct=100*v/N
                c,marker=style(v)
                ax.plot([0,pct],[y,y],lw=1.8,color=c,solid_capstyle="round",zorder=2)
                ax.plot(pct,y,marker=marker,ms=6 if v>0 else 7 if v<0 else 5.2,
                        mec=c,mfc=c if v else "white",mew=1.1,zorder=3)
                text(right,y,signed(v),9.6,c,"bold" if v<0 else "normal","right")
        controls=values[20:]
        control_label=("All five tied" if not any(controls) else
                       f"{sum(v>0 for v in controls)} win, {sum(v<0 for v in controls)} losses")
        text(x,control_y,control_label,10,MUTED,"bold")
    rule(ys[-1]-.017)
    text(.038,.051,"Each row compares the same 24 × 24 × 24 box. Missing estimates count as failures. Δ voxels is the net count change.",9.4,MUTED)
    text(.038,.029,"Ranks describe native bend severity. The markers show paired differences for inverse-distance averaging within one voxel.",9.4,MUTED)
    fig.savefig(out,dpi=160,facecolor="white",metadata={"Title":"Paired recovery of physical CT boxes"})
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables",type=Path,default=HERE/"tables")
    parser.add_argument("--out",type=Path,default=HERE/"paired_recovery.png")
    args=parser.parse_args()
    plot(args.tables,args.out)
