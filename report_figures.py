"""Regenerate the paper's figures from the archived environment and event data."""
from collections import deque
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from maze import GridMaze, MOVES

OUT = Path("report_evidence/figures")
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.right":False,
                     "axes.spines.top":False,"axes.labelcolor":"#172d39","axes.edgecolor":"#67808b"})

def shortest_route(maze):
    queue = deque([[(1, 1)]])
    seen = {(1, 1)}
    while queue:
        route = queue.popleft()
        if route[-1] == maze.spec.goal:
            return route
        row, col = route[-1]
        for dr, dc in MOVES:
            cell = row+dr, col+dc
            if cell in maze.open_cells and cell not in seen:
                seen.add(cell)
                queue.append(route + [cell])

def save(fig, name):
    fig.savefig(OUT/name, dpi=260, bbox_inches="tight", pad_inches=0.08, facecolor="white")
    plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(6.0,2.07), layout="constrained")
for ax, blocked in zip(axes,(False,True)):
    maze=GridMaze("loop-7x7-v1",11,blocked=blocked)
    for r in range(7):
        for c in range(7):
            fill = "#ffffff" if (r,c) in maze.open_cells else "#e1e6e9"
            if blocked and (r,c)==maze.spec.blockage: fill="#ca7852"
            ax.add_patch(Rectangle((c-.5,r-.5),1,1,fc=fill,ec="white",lw=.7))
    path=shortest_route(maze)
    ax.plot([c for r,c in path],[r for r,c in path],lw=2.5,color="#206176")
    for loc, label in [(path[0],"S"),(path[-1],"G")]:
        ax.text(loc[1],loc[0],label,ha="center",va="center",color="white",size=8,weight="bold",
                bbox=dict(boxstyle="circle,pad=.2",fc="#123d4b",ec="none"))
    ax.set(xlim=(-.55,6.55),ylim=(6.55,-.55),aspect="equal",title=f"{'Blocked' if blocked else 'Original'}   |   {len(path)-1} moves")
    ax.axis("off")
save(fig,"maze.png")

fig, axes=plt.subplots(1,2,figsize=(6.55,2.18),sharey=True,layout="constrained")
df=pd.read_csv("baseline_evaluation.csv")
for ax,phase in zip(axes,("original","blocked")):
    for agent,label,color,style in (("q_learning","Q-learning","#0f6376","-"),("dqn","Deep Q-network","#aa4b22","--"),("random","Random actions","#61616d",":")):
        grp=df[(df.phase==phase)&(df.agent==agent)].groupby("phase_step").success.mean()
        ax.plot(grp.index/1000,100*grp.values,label=label,color=color,ls=style,lw=1.9)
    ax.set(xlim=(0,6),ylim=(-3,103),xticks=[0,2,4,6],yticks=[0,25,50,75,100],title=phase.capitalize()+" map",xlabel="Training actions (thousands)")
    ax.grid(axis="y",alpha=.2)
axes[0].set_ylabel("Goals reached (%)")
axes[1].legend(fontsize=7.5,loc="best",framealpha=.95)
save(fig,"baselines.png")

fig,axes=plt.subplots(1,2,figsize=(6.55,2.05),layout="constrained")
df=pd.read_csv("snn_evidence/recall/after/bins.csv")
groups=["untrained","trained","trained_recurrence_off"]
vals=[df[(df.experiment=="short")&(df.condition==g)&(df.bin==1)].target_voltage_max.iloc[0] for g in groups]
ax=axes[0]
ax.bar([0,1,2],vals,color=["#b4c1c6","#17677a","#b4c1c6"],width=.55)
ax.axhline(1,ls="--",lw=1,color="#a24922")
ax.text(.03,.92,"Spike threshold",color="#8a3816",fontsize=8)
ax.set(ylim=(0,1.1),ylabel="Peak voltage",xticks=[0,1,2],xticklabels=["Untrained","Trained","Recurrence\noff"],title="First successor")
ax=axes[1]
for j,folder in enumerate(["after","persistent_current_5ms"]):
    df=pd.read_csv(f"snn_evidence/recall/{folder}/bins.csv")
    x=df[(df.experiment=="original")&(df.condition=="trained")&(df.bin>0)]
    # A missing prediction can be silence or a tie. Count both as undecoded.
    wrong=int((x.status=="wrong").sum()); none=int(x.decoded.isna().sum())
    ax.bar(j,none,color="#b9cbd0",width=.54,label="Undecoded" if j==0 else "")
    ax.bar(j,wrong,bottom=none,color="#a54f2b",width=.54,label="Wrong" if j==0 else "")
    assert wrong+none==60
    ax.text(j,none/2,str(none),ha="center",va="center")
    ax.text(j,none+wrong/2,str(wrong),ha="center",va="center",color="white",fontsize=8)
ax.set(ylim=(0,67),ylabel="Post-cue bins",xticks=[0,1],xticklabels=["Standard","5 ms current"],title="Clean-cue decoding")
ax.legend(loc="upper center",bbox_to_anchor=(.5,-.13),ncol=2,frameon=False,fontsize=8)
save(fig,"recall.png")
