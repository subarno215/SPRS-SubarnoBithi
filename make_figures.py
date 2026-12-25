import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
plt.rcParams.update({'font.family':'Liberation Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':0.8,'savefig.dpi':300})
C={'AST':'#0072B2','MFCC':'#E69F00','ResNet-18':'#009E73','Age and sex':'#444444'}
MK={'AST':'s','MFCC':'D','ResNet-18':'o','Age and sex':'^'}
INK='#222222'
def save(fig,n):
    fig.savefig(f'fig/{n}.png',dpi=300,bbox_inches='tight',facecolor='white'); fig.savefig(f'fig/{n}.tif',dpi=300,bbox_inches='tight',facecolor='white',pil_kwargs={'compression':'tiff_lzw'}); plt.close(fig)

# ---------- Figure 1: schematic
fig,axs=plt.subplots(1,2,figsize=(7.2,3.1))
rng=np.random.default_rng(3)
kids=6; recs=5
pal=['#0072B2','#E69F00','#009E73','#CC79A7','#D55E00','#56B4E9']
for ax,mode in zip(axs,['grouped','random']):
    ax.set_xlim(-0.2,recs+1.6); ax.set_ylim(-0.2,kids+0.6); ax.axis('off')
    test_child=2
    for k in range(kids):
        for r in range(recs):
            y=kids-1-k
            if mode=='grouped': test=(k==test_child)
            else: test=rng.random()<0.2
            fc=pal[k]; 
            ax.add_patch(Rectangle((r+0.05,y+0.08),0.82,0.78,fc=fc if not test else 'white',ec=fc,lw=1.6 if test else 0.8,alpha=1 if not test else 1,hatch='////' if test else None))
        ax.text(-0.1,kids-1-k+0.47,f'Child {k+1}',ha='right',va='center',fontsize=8,color=INK)
    ax.set_title(('A  Children kept together' if mode=='grouped' else 'B  Recordings split at random'),loc='left',fontsize=9.5,fontweight='bold',color=INK)
    ax.text(0.0,-0.15,'',fontsize=8)
axs[0].set_xlim(-1.3,recs+0.3); axs[1].set_xlim(-1.3,recs+0.3)
from matplotlib.patches import Patch
fig.legend(handles=[Patch(fc='#999999',ec='#999999',label='Training recording'),Patch(fc='white',ec='#333333',hatch='////',label='Test recording (one fold shown)')],loc='lower center',ncol=2,frameon=False,fontsize=8.5,bbox_to_anchor=(0.5,-0.04))
fig.text(0.26,0.06,'every test child is new to the model',ha='center',fontsize=8,color=INK,style='italic')
fig.text(0.75,0.06,'most test children also appear in training',ha='center',fontsize=8,color=INK,style='italic')
fig.subplots_adjust(bottom=0.2,wspace=0.1); save(fig,'Figure1')

# ---------- Figure 2: inflation
S=pd.read_csv('inflation_summary_NB.csv'); E4=pd.read_csv('exp4_inflation.csv')
fig,axs=plt.subplots(1,2,figsize=(7.4,3.2),gridspec_kw={'width_ratios':[1.25,1]})
ax=axs[0]; mets=[('macroF1','Macro-F1'),('pneumonia_vs_rest','Pneumonia vs\nall others'),('control_vs_pneumonia','Control vs\npneumonia'),('severity','Severe vs\nnon-severe')]
for i,(m,lab) in enumerate(mets):
    for j,f in enumerate(['AST','MFCC']):
        r=S[(S.features==f)&(S.metric==m)].iloc[0]; y=len(mets)-1-i+(0.17 if j==0 else -0.17)
        ax.errorbar(r.inflation,y,xerr=[[r.inflation-r.NB_lo],[r.NB_hi-r.inflation]],fmt=MK[f],color=C[f],ms=6,capsize=2.5,lw=1.4,label=f if i==0 else None,mec='white',mew=0.6)
ax.axvline(0,color='#888',lw=0.8,ls='--'); ax.set_yticks(range(len(mets))); ax.set_yticklabels([l for _,l in mets][::-1]); ax.set_xlabel('Inflation (random minus patient-grouped)'); ax.set_xlim(-0.02,0.30)
ax.set_title('A  AST and MFCC features, ten partitions',loc='left',fontsize=9,fontweight='bold'); ax.legend(frameon=False,loc='upper right',fontsize=8)
ax=axs[1]; rows=[('severity','Severe vs\nnon-severe'),('control_vs_pneumonia','Control vs\npneumonia'),('pneumonia_vs_rest','Pneumonia vs\nall others')]
for i,(t,lab) in enumerate(rows):
    for j,(lv,mk,fill) in enumerate([('recording','o',True),('child','o',False)]):
        r=E4[(E4['level']==lv)&(E4.task==t)].iloc[0]; y=i+(0.17 if j==0 else -0.17)
        ax.errorbar(r['diff'],y,xerr=[[r['diff']-r.lo],[r.hi-r['diff']]],fmt='o',color=C['ResNet-18'],mfc=C['ResNet-18'] if fill else 'white',ms=6,capsize=2.5,lw=1.4,mew=1.4,label=('Per recording' if j==0 else 'Per child') if i==0 else None)
ax.axvline(0,color='#888',lw=0.8,ls='--'); ax.set_yticks(range(len(rows))); ax.set_yticklabels([l for _,l in rows]); ax.set_xlim(-0.02,0.30); ax.set_xlabel('Inflation (random minus patient-grouped)')
ax.set_title('B  ResNet-18, one partition',loc='left',fontsize=9,fontweight='bold'); ax.legend(frameon=False,loc='upper right',fontsize=8,bbox_to_anchor=(1.0,0.78))
fig.tight_layout(); save(fig,'Figure2')

# ---------- Figure 3: age and sex vs audio
A=pd.read_csv('exp2_auroc.csv'); A['grp']=np.where(A.set.str.contains('ResNet'),'rn','as')
tasks=[('pneumonia_vs_rest','Pneumonia vs all others'),('control_vs_pneumonia','Control vs pneumonia'),('severity','Severe vs non-severe')]
fig,axs=plt.subplots(2,3,figsize=(7.4,4.6),sharex=True)
order=['Age and sex','ResNet-18','AST','MFCC']
for ri,lv in enumerate(['recording','child']):
    for ci,(t,tl) in enumerate(tasks):
        ax=axs[ri,ci]; d=A[(A['level']==lv)&(A.task==t)]
        for yi,mname in enumerate(order[::-1]):
            if mname=='Age and sex': r=d[(d.grp=='as')&(d.model=='Age and sex')]
            elif mname=='ResNet-18': r=d[(d.grp=='rn')&(d.model=='ResNet-18')]
            else: r=d[(d.grp=='as')&(d.model==mname+' features')]
            r=r.iloc[0]
            ax.errorbar(r.auroc,yi,xerr=[[r.auroc-r.lo],[r.hi-r.auroc]],fmt=MK[mname],color=C[mname],ms=6,capsize=2.5,lw=1.4,mec='white',mew=0.6)
        ax.axvline(0.5,color='#888',lw=0.8,ls='--'); ax.set_yticks(range(4)); ax.set_yticklabels(order[::-1] if ci==0 else []); ax.set_xlim(0.35,0.95)
        if ri==0: ax.set_title(tl,fontsize=8.8,color=INK)
        if ri==1: ax.set_xlabel('AUROC')
        if ci==0: ax.set_ylabel('Per recording' if ri==0 else 'Per child',fontsize=9,fontweight='bold')
fig.tight_layout(); save(fig,'Figure3')

# ---------- Figure 4: nearest neighbour
pf=pd.read_csv('exp3_resnet_fig4_per_fold.csv'); nn=pd.read_csv('exp3_nn_without_same_child.csv'); idd=pd.read_csv('exp3_identity_decomposition_pooled.csv')
fig,axs=plt.subplots(1,2,figsize=(7.4,3.0))
ax=axs[0]; feats=['ResNet-18','AST','MFCC']
rn=pf.nn_same_child_pct.mean(); rn_ch=pf.same_child_chance_pct.mean()
vals={'ResNet-18':(rn,rn_ch),'AST':tuple(idd[(idd.features=='AST')&(idd.relation=='same_child')][['nn_pct','chance_pct']].iloc[0]),'MFCC':tuple(idd[(idd.features=='MFCC')&(idd.relation=='same_child')][['nn_pct','chance_pct']].iloc[0])}
for i,f in enumerate(feats[::-1]):
    o,c=vals[f]; ax.plot([c,o],[i,i],color='#bbb',lw=1.5,zorder=1)
    ax.scatter(c,i,facecolor='white',edgecolor=INK,s=42,zorder=3,label='Chance' if i==0 else None); ax.scatter(o,i,color=C[f],marker=MK[f],s=50,zorder=3,label=None)
    if f=='ResNet-18': ax.scatter(pf.nn_same_child_pct,[i]*len(pf),color=C[f],alpha=0.35,s=14,zorder=2)
ax.set_yticks(range(3)); ax.set_yticklabels(feats[::-1]); ax.set_xlabel('Nearest neighbor from the same child (%)'); ax.set_xlim(0,24)
ax.set_title('A  Same child',loc='left',fontsize=9,fontweight='bold')
ax=axs[1]
allr={'ResNet-18':pf.nn_same_diag_pct.mean(),'AST':idd[(idd.features=='AST')&(idd.relation=='same_diagnosis')].nn_pct.iloc[0],'MFCC':idd[(idd.features=='MFCC')&(idd.relation=='same_diagnosis')].nn_pct.iloc[0]}
for i,f in enumerate(feats[::-1]):
    row=nn[nn.features.str.startswith(f)].iloc[0]; o2=row.same_diagnosis_observed_pct; ch=row.same_diagnosis_chance_pct; o1=allr[f]
    ax.plot([ch,o1],[i,i],color='#bbb',lw=1.5,zorder=1)
    ax.scatter(ch,i,facecolor='white',edgecolor=INK,s=42,zorder=3,label='Chance (different children)' if i==0 else None)
    ax.scatter(o2,i,color=C[f],marker=MK[f],s=50,zorder=3,label='Same-child neighbors excluded' if i==0 else None)
    ax.scatter(o1,i,facecolor='white',edgecolor=C[f],marker=MK[f],s=50,linewidth=1.5,zorder=3,label='All neighbors' if i==0 else None)
ax.set_yticks(range(3)); ax.set_yticklabels([]); ax.set_xlabel('Nearest neighbor with the same diagnosis (%)'); ax.set_xlim(54,70); ax.set_xticks([55,60,65,70])
ax.set_title('B  Same diagnosis',loc='left',fontsize=9,fontweight='bold')
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([],[],marker='o',mfc='white',mec=INK,color='none',ms=7,label='Chance (neighbor from a different child)'),Line2D([],[],marker='o',color='#555',ls='',ms=7,label='Same-child neighbors excluded (panel B)'),Line2D([],[],marker='o',mfc='white',mec='#555',color='none',ms=7,mew=1.5,label='All neighbors (panel B)')],loc='lower center',ncol=3,frameon=False,fontsize=7.8,bbox_to_anchor=(0.5,-0.06))
fig.tight_layout(); save(fig,'Figure4')
print(rn,rn_ch,allr)
