"""Render predeclared chain-stiffness summaries from saved evaluation results."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
CONTROLS=['no_edit','learned','wrong_actual_pair','reset','shuffled_memory','reencoded_post_history']
LABELS=['No edit','Learned','Wrong edge','Mean reset','Shuffled','Post-history*']
COLORS=['#9ca3af','#167d9a','#cc6677','#ddaa33','#9467bd','#44aa99']

def metric(summary,key):
    entry=summary['metrics'][key]
    value=entry['rmse_px']; lo,hi=entry['ci95_px']
    return value, [max(0,value-lo),max(0,hi-value)]

def bar_panel(ax,summary,kind,scope,title):
    data=[metric(summary,f'single_{control}_{kind}_{scope}_mse') for control in CONTROLS]
    ax.bar(np.arange(len(CONTROLS)),[x[0] for x in data],color=COLORS,
           yerr=np.array([x[1] for x in data]).T,capsize=3)
    ax.set_xticks(np.arange(len(CONTROLS)),LABELS,rotation=28,ha='right')
    ax.set_ylabel('Coordinate RMSE (pixels)')
    ax.set_title(title,loc='left',fontweight='bold')
    ax.spines[['right','top']].set_visible(False)
    ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)

def main():
    summaries={name:json.loads((ROOT/'results'/f'evaluation_{name}.json').read_text())
               for name in ['test','test_ood']}
    plt.rcParams.update({'font.size':10,'axes.titlesize':12,'figure.dpi':130})
    fig,axes=plt.subplots(2,3,figsize=(15,8.5))
    for row,(name,label) in enumerate([('test','New worlds'),('test_ood','Rotated queries')]):
        s=summaries[name]
        bar_panel(axes[row,0],s,'effect','all',f'{label}: overall edit effect')
        bar_panel(axes[row,1],s,'effect','two_hop',f'{label}: two-hop propagation')
        bar_panel(axes[row,2],s,'endpoint','isolated',f'{label}: independent object')
    fig.suptitle('InReL-Edit: halving one spring in a connected chain',fontsize=17,fontweight='bold')
    fig.text(.5,.015,'Lower is better. 256 paired worlds × 3 fitted seeds; 95% whole-world bootstrap intervals.\n*Post-history re-encodes the observed changed system; it is a privileged reference.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.07,1,.95))
    for extension in ['png','svg']:
        fig.savefig(ROOT/'results'/f'chain_results.{extension}',bbox_inches='tight')
    plt.close(fig)
    # Show actual physical signal and learned change error at each time horizon.
    fig,axes=plt.subplots(1,2,figsize=(11,4.4))
    for ax,(name,label) in zip(axes,[('test','New worlds'),('test_ood','Rotated queries')]):
        s=summaries[name]
        for control,color,label_line in [('no_edit','#9ca3af','Physical change / no-edit error'),('learned','#167d9a','Learned effect error')]:
            keys=[f'single_{control}_effect_two_hop_h{h}_mse' for h in range(3)]
            if not all(key in s['metrics'] for key in keys):
                continue
            values=[metric(s,key) for key in keys]
            ax.errorbar([.2,.6,1.2],[v[0] for v in values],yerr=np.array([v[1] for v in values]).T,
                        marker='o',color=color,capsize=3,label=label_line)
        ax.set_title(label,fontweight='bold');ax.set_xlabel('Time after push starts (seconds)')
        ax.set_ylabel('Two-hop coordinate RMSE (pixels)');ax.set_xticks([.2,.6,1.2])
        ax.spines[['right','top']].set_visible(False);ax.grid(alpha=.15);ax.legend(fontsize=8)
    fig.suptitle('Does the learned edit capture a change two links away?',fontsize=14)
    fig.tight_layout()
    fig.savefig(ROOT/'results'/'chain_timecourse.png',bbox_inches='tight');plt.close(fig)
    print('Saved chain_results.png, chain_results.svg, chain_timecourse.png')

if __name__=='__main__':main()
