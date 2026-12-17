# Presentation-only copy made after freezing, with legends moved for readability.
"""Scientific summary plots from sealed final evaluation (no model fitting)."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]


def main():
    results=[json.loads((ROOT/'results'/f'evaluation_{name}.json').read_text()) for name in ['test','test_ood']]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(2,2,figsize=(13.3,8.6),constrained_layout=True)
    colors={'learned':'#087f8c','no_edit':'#8b939b','wrong_actual_pair':'#dd8436','reset':'#9270b1','reencoded_post_history':'#386cb0'}
    labels={'learned':'Learned edit','no_edit':'No edit','wrong_actual_pair':'Wrong pair','reset':'Memory reset','reencoded_post_history':'Actual cut history'}
    def bars(ax,kind,title,controls):
        width=.8/len(controls);x=np.arange(2)
        for i,c in enumerate(controls):
            values=[r['metrics'][f'single_{c}_{kind}_all_mse'] for r in results]
            y=np.array([v['rmse_px'] for v in values]);ci=np.array([v['ci95_px'] for v in values]);positions=x+(i-(len(controls)-1)/2)*width
            ax.bar(positions,y,width*.93,label=labels[c],color=colors[c]);ax.errorbar(positions,y,yerr=np.stack([y-ci[:,0],ci[:,1]-y]),fmt='none',color='#263238',capsize=2,lw=1)
        ax.set_xticks(x,['New worlds / IID layouts','Held-out global rotations']);ax.set_ylabel('RMSE (pixels; lower is better)');ax.set_title(title,loc='left',fontweight='bold');ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    bars(axs[0,0],'endpoint','A  Predicting the disconnected world',['no_edit','learned','wrong_actual_pair','reset','reencoded_post_history'])
    bars(axs[0,1],'effect','B  Matching the physical change',['no_edit','learned','wrong_actual_pair'])
    axs[0,0].set_ylim(0,.31)
    axs[0,0].legend(fontsize=8,ncol=3,frameon=False,loc='upper center')
    axs[0,1].legend(fontsize=9,frameon=False)
    ax=axs[1,0]
    for i,r in enumerate(results):
        a=r['ratios']['learned_vs_no_edit_endpoint_unaffected'];v=a['ratio'];lo,hi=a['ci95'];ax.errorbar(i,v,yerr=[[v-lo],[hi-v]],fmt='o',color='#087f8c',capsize=5,ms=7)
    ax.axhline(1,color='#59636b',lw=1,label='Equal error');ax.axhline(1.10,color='#bf4b45',ls='--',lw=1,label='Predeclared 10% tolerance');ax.set_xticks([0,1],['New worlds / IID layouts','Held-out global rotations']);ax.set_xlim(-.5,1.5);ax.set_ylabel('Unaffected-pair error / no-edit error');ax.set_title('C  Does the other relationship stay accurate?',loc='left',fontweight='bold');ax.legend(fontsize=9,frameon=False);ax.grid(axis='y',alpha=.15)
    ax=axs[1,1];controls=[('no_edit','No edits','#8b939b'),('forward','Two learned edits','#087f8c'),('reencoded_post_history','Actual both-cut history','#386cb0')];width=.23
    for j,(key,label,color) in enumerate(controls):
        vs=[r['metrics'][f'composition_{key}_endpoint_mse'] for r in results];y=np.array([v['rmse_px'] for v in vs]);ci=np.array([v['ci95_px'] for v in vs]);x=np.arange(2)+(j-1)*width;ax.bar(x,y,width*.93,label=label,color=color);ax.errorbar(x,y,yerr=np.stack([y-ci[:,0],ci[:,1]-y]),fmt='none',color='#263238',capsize=2,lw=1)
    ax.set_xticks([0,1],['New worlds / IID layouts','Held-out global rotations']);ax.set_ylabel('RMSE after both cuts (pixels)');ax.set_title('D  Composing edits without composition training',loc='left',fontweight='bold');ax.set_ylim(0,.31);ax.legend(fontsize=9,frameon=False,loc='upper right');ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.suptitle('InReL: does an internal edit reproduce a physical disconnection?\n3 fitted seeds · 256 unseen worlds · paired world-bootstrap 95% intervals',fontsize=15,fontweight='bold')
    fig.savefig(ROOT/'results/latent_edit_results.png',dpi=170);fig.savefig(ROOT/'results/latent_edit_results.pdf')
    # A fixed first held-out world and first query that actuates a selected member.
    a=dict(np.load(ROOT/'results/evaluation_test.npz',allow_pickle=False));w=0;edge=a['example_edges'][0,w,0];pos=a['example_q_before'][0,w];cmd=a['example_q_command'][0,w];acted=((pos-cmd[:,None,:2])**2).sum(-1).argmin(-1);q=int(np.flatnonzero(np.isin(acted,edge))[0]);anchors=pos[q]*63;colors_body=['#d43b32','#25a351','#356bdb','#d1aa16'];truth=a['example_y_true'][0,w,1,q,2];learn=a['example_learned_single'][:,w,0,q,2].mean(0);base=a['example_factual'][:,w,0,q,2].mean(0)
    fig,axs=plt.subplots(1,3,figsize=(12,4),constrained_layout=True)
    for ax,response,title in zip(axs,[truth,base,learn],['Actual physical cut','Prediction without edit','Prediction with latent edit']):
        ax.scatter(anchors[:,0],anchors[:,1],c=colors_body,s=85,zorder=3)
        for pair in a['example_edges'][0,w]:
            iscut=np.array_equal(pair,edge);ax.plot(anchors[pair,0],anchors[pair,1],ls='--' if iscut else '-',color='#a5adb4',lw=1.5)
        scale=5
        ax.quiver(anchors[:,0],anchors[:,1],response[:,0]*scale,response[:,1]*scale,angles='xy',scale_units='xy',scale=1,color=colors_body,width=.012,zorder=4)
        ax.scatter(*anchors[acted[q]],s=160,facecolors='none',edgecolors='black',lw=1.5);ax.set_title(title);ax.set_xlim(4,60);ax.set_ylim(60,4);ax.set_aspect('equal');ax.set_xlabel('Image x (pixels)');ax.set_ylabel('Image y (pixels)')
    fig.suptitle('Fixed example: first held-out world, first relevant push, response at 0.8 s\nArrows enlarged ×5; ring marks pushed body; dashed link is the requested cut',fontsize=12)
    fig.savefig(ROOT/'results/latent_edit_example.png',dpi=170)

if __name__=='__main__':main()
