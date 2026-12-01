"""Plot only completed, audited experimental data. No synthetic observations.

Source-data subsets are specified in the figure contract and captions. All
weather observations within each displayed comparison are retained. Panel
descriptions live in captions, following the user's persistent preference.
"""
from pathlib import Path
import json,os
os.environ.setdefault('MPLCONFIGDIR','/tmp/v20_experiments57_mpl')
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import MaxNLocator
HERE=Path(__file__).resolve().parents[1];R=HERE/'report';F=HERE/'figures'
F.mkdir(exist_ok=True)
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans'],
 'font.size':7.5,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,
 'legend.fontsize':7,'axes.spines.right':False,'axes.spines.top':False,
 'axes.linewidth':.7,'svg.fonttype':'none','pdf.fonttype':42,'savefig.dpi':300})
C=['#32678C','#459A92','#C68B49','#8D7CA5','#69747E']
qa=[]
def read(n):return pd.read_csv(R/(n+'.csv'))
def letter(ax,t):
    ax.annotate(t,xy=(0,1),xycoords='axes fraction',xytext=(-26,8),textcoords='offset points',
                weight='bold',fontsize=10,va='bottom',annotation_clip=False)
def export(fig,name,sources,note):
    fig.savefig(F/(name+'.pdf'))
    fig.savefig(F/(name+'.svg'))
    fig.savefig(F/(name+'.png'),dpi=300)
    qa.append(dict(figure=name,sources=sources,note=note,size_inches=list(fig.get_size_inches()),
       editable_pdf_fonttype=42,editable_svg_text=True,preview_dpi=300,backend='matplotlib',no_lollipop=True))
    plt.close(fig)

def heat_figure():
    h=read('heat_by_weather');cum=read('rollout_cumulative_by_weather')
    fig=plt.figure(figsize=(183/25.4,124/25.4),layout='constrained')
    gs=fig.add_gridspec(2,2,height_ratios=[1,1.05]);axs=[fig.add_subplot(gs[0,0]),fig.add_subplot(gs[0,1]),fig.add_subplot(gs[1,:])]
    modes=['legacy','self12','self15','hp12','hp15'];labels=['No added\nheat load','Fuel\n12%','Fuel\n15%','HP\n12%','HP\n15%']
    for ax,port,lab in zip(axs[:2],['Fleet','Central_gross'],['a','b']):
        sub=h[(h.year==2035)&(h.portfolio==port)&h.heat_mode.isin(modes)]
        site=sub[sub.heat_mode=='legacy'].sort_values('weather').site_A.to_numpy()
        data=[site]+[sub[sub.heat_mode==m].sort_values('weather').grid_A.to_numpy() for m in modes]
        means=[np.mean(z) for z in data]
        ax.bar(np.arange(6),means,color=[C[4]]+[C[0]]*3+[C[1]]*2,width=.68,alpha=.7)
        for j,z in enumerate(data):
            assert len(z)==8
            ax.scatter(j+np.linspace(-.16,.16,len(z)),z,s=8,facecolor='white',edgecolor='#273440',linewidth=.45,zorder=3)
        ax.axhline(0,color='#444444',lw=.6);ax.set_xticks(range(6),['Power']+labels)
        ax.set_ylabel('Net abatement (t CO$_2$e / MWh raw)');letter(ax,lab)
        ax.set_ylim(-.045,.215)
    ax=axs[2];ports=['Fleet','Ramp_gate','Ramp_gross'];plabs=['Existing fleet','Ramp: v20 raw basis','Ramp: common gross basis']
    width=.23
    for i,(port,plab) in enumerate(zip(ports,plabs)):
        for j,m in enumerate(modes):
            vals=cum[(cum.portfolio==port)&(cum.heat_mode==m)].sort_values('weather').gain_Mt.to_numpy()
            assert len(vals)==8
            xx=j+(i-1)*width
            ax.bar(xx,vals.mean(),width=.20,color=C[i],alpha=.8,label=plab if j==0 else None)
            ax.scatter(xx+np.linspace(-.055,.055,8),vals,s=7,facecolor='white',edgecolor='#28343F',lw=.4,zorder=3)
    ax.set_xticks(range(5),labels);ax.set_ylabel('2028–2035 extra abatement (Mt CO$_2$e)')
    ax.axhline(0,color='#444444',lw=.6);ax.legend(loc='upper left',bbox_to_anchor=(0,1.14),ncol=3,frameon=False);letter(ax,'c')
    export(fig,'ExpFig1_heat_and_rollout',['heat_by_weather.csv','rollout_cumulative_by_weather.csv'],
       'All 8 weather cases; bars are means and points are individual weather scenarios. Panels a,b show 2035. Panel c sums annual interpolated horizon outputs. Fleet, Central gross and the two ramp bases are explicitly different portfolios.')

def import_figure():
    d=read('import_pricing_by_weather');fig,axs=plt.subplots(1,2,figsize=(183/25.4,78/25.4),layout='constrained')
    for ax,metric,lab in zip(axs,['D','A'],['a','b']):
        for rep,marker,col in [(False,'o',C[4]),(True,'s',C[0])]:
            s=d[d.representative8==rep]
            ax.scatter(s['flat_'+metric],s['linked_'+metric],s=22,marker=marker,color=col,alpha=.85,label='Requested 8' if rep else 'Other 28')
        vals=np.r_[d['flat_'+metric],d['linked_'+metric]];pad=np.ptp(vals)*.13
        lo,hi=vals.min()-pad,vals.max()+pad
        ax.plot([lo,hi],[lo,hi],color='#888888',ls='--',lw=.8)
        ax.set_xlim(lo,hi);ax.set_ylim(lo,hi)
        unit='D (MWh fossil / MWh raw)' if metric=='D' else 'A (t CO$_2$e / MWh raw)'
        ax.set_xlabel('Fixed-price imports\n'+unit);ax.set_ylabel('Gas-linked imports\n'+unit);letter(ax,lab)
        ax.xaxis.set_major_locator(MaxNLocator(5));ax.yaxis.set_major_locator(MaxNLocator(5))
        if metric=='A':
            ax.axhline(0,color='#444444',lw=.65);ax.axvline(0,color='#444444',lw=.65)
            for r in d[(d.flat_A<0)&(d.linked_A>=0)].itertuples():
                offset={19:(7,5),25:(-31,7),32:(7,7)}.get(int(r.weather),(4,3))
                ax.annotate(f'WS{r.weather:02}',(r.flat_A,r.linked_A),xytext=offset,textcoords='offset points',fontsize=6,arrowprops={'arrowstyle':'-','lw':.4,'color':'#555555'})
        else:ax.legend(loc='upper left')
    export(fig,'ExpFig2_import_pricing',['import_pricing_by_weather.csv'],
       'All 36 matched weather years, with requested representative 8 distinguished by marker. Dashed line denotes equality. No confidence interval or random-sample interpretation.')

def economic_figure():
    a=read('dispatch_annual_by_weather');e=read('power_economics_summary')
    z=a[(a.portfolio=='Central_gate')&(a['mode']=='power')].groupby('year').mean(numeric_only=True)
    fig,axs=plt.subplots(1,2,figsize=(183/25.4,83/25.4),layout='constrained')
    x=np.arange(4);pos=np.zeros(4);neg=np.zeros(4)
    for c,lab,col in [('system_resource_cost_saving_ex_ets_per_raw','Resource costs',C[0]),
                      ('cost_saving_flex_utility_per_raw','Flexible-load utility',C[1]),
                      ('cost_saving_unserved_penalty_per_raw','Unserved-energy penalty',C[2])]:
        v=z[c].to_numpy();bottom=np.where(v>=0,pos,neg)
        axs[0].bar(x,v,bottom=bottom,label=lab,color=col,width=.65)
        pos+=np.maximum(v,0);neg+=np.minimum(v,0)
    axs[0].set_xticks(x,z.index.astype(str));axs[0].set_ylabel('System value, excluding ETS\n(EUR$_{2024}$/MWh raw)')
    axs[0].legend(loc='upper center',bbox_to_anchor=(.5,1.20),ncol=1);letter(axs[0],'a')
    z=e[(e.portfolio=='Central_gate')&(e.asset=='new_engine')]
    for v,label,col,marker in [('system_ex_ETS_ex_scarcity','System value, no scarcity penalty',C[0],'o'),
       ('system_ex_ETS_with_scarcity','System value, with scarcity penalty',C[2],'s'),
       ('wholesale_revenue_including_scarcity','Wholesale revenue',C[1],'^')]:
        s=z[z.valuation==v].sort_values('year');axs[1].plot(s.year,s.net_cost,label=label,color=col,marker=marker,ms=4,lw=1.3)
    old=z[z.valuation=='system_ex_ETS_ex_scarcity'].sort_values('year')
    axs[1].plot(old.year,old.matched_fuel_only_net_cost,label='Fuel-only credit, same 8 years',color=C[4],ls='--',lw=1.2)
    axs[1].set_xticks(old.year,old.year.astype(str));axs[1].set_ylabel('Power net cost\n(EUR$_{2024}$/MWh raw)')
    axs[1].axhline(0,color='#777777',lw=.6);axs[1].legend(loc='upper center',bbox_to_anchor=(.5,1.24),ncol=1);letter(axs[1],'b')
    export(fig,'ExpFig3_economic_accounting',['dispatch_annual_by_weather.csv','power_economics_summary.csv'],
       'Central gate portfolio, paired 8-weather means at each horizon. System-value cost removes domestic ETS but retains dispatch under original ETS. Scarcity is valued at the model VOLL, not assumed merchant revenue. Wholesale revenue includes scarcity-priced hours and embedded market carbon effects. Tiny tie-breaking costs omitted from stacked visualization only.')

def slow_figure():
    d=read('slow_vre_reanalysis_by_weather');sc=['2028_NationalTrends','2035_NationalTrends','2035_half_VRE_growth']
    labs=['2028\nNational Trends','2035\nNational Trends','2035\nHalf VRE growth']
    fig,axs=plt.subplots(1,2,figsize=(183/25.4,78/25.4),layout='constrained')
    for ax,metric,label,letter_ in [(axs[0],'D','Fossil displacement (MWh / MWh raw)','a'),(axs[1],'gap','Grid minus power (t CO$_2$e / MWh raw)','b')]:
        for i,s in enumerate(sc):
            vals=d[d.scenario==s].sort_values('weather')[metric].to_numpy();assert len(vals)==8
            ax.bar(i,vals.mean(),color=C[i],width=.58,alpha=.8)
            ax.scatter(i+np.linspace(-.13,.13,8),vals,s=17,edgecolor='#28343F',facecolor='white',lw=.6,zorder=3)
        ax.set_xticks(range(3),labs);ax.set_ylabel(label);ax.axhline(0,color='#444444',lw=.6);letter(ax,letter_)
    export(fig,'ExpFig4_slow_VRE_reanalysis',['slow_vre_reanalysis_by_weather.csv'],
       'Reanalysis of existing exact-dose v20 LP data; no new slower-VRE solve. All 8 weather values displayed. Slower-VRE pipeline upgrading emissions inherit the KpMEF proxy, while National Trends uses forward loads. It must not be described as 36 slow-VRE weather simulations.')

def methane_figure():
    d=read('methane_energy_balance_summary');d=d[(d['mode']=='self15')&(d.lambda_interpretation=='additional_to_lambda')];alphas=sorted(d.unburned_share_of_shrinkage.unique());rr=sorted(d.grid_retention.unique())
    a=d.pivot(index='grid_retention',columns='unburned_share_of_shrinkage',values='gap').loc[rr,alphas]
    b=d.pivot(index='grid_retention',columns='unburned_share_of_shrinkage',values='gap20').loc[rr,alphas]
    assert a.shape==(5,5) and b.shape==(5,5)
    vmin=min(a.min().min(),b.min().min(),-.001);vmax=max(a.max().max(),b.max().max(),.001)
    norm=TwoSlopeNorm(vcenter=0,vmin=vmin,vmax=vmax)
    fig,axs=plt.subplots(1,2,figsize=(183/25.4,83/25.4),layout='constrained')
    for ax,data,lab in zip(axs,[a,b],['a','b']):
        im=ax.imshow(data.to_numpy(),cmap='RdBu',norm=norm,aspect='auto')
        for i in range(5):
            for j in range(5):
                val=data.iloc[i,j];color='white' if abs(norm(val)-.5)>.32 else '#202020'
                ax.text(j,i,f'{val:+.3f}',ha='center',va='center',fontsize=7,color=color)
        ax.set_xticks(range(5),[f'{100*z:g}%' for z in alphas]);ax.set_yticks(range(5),[f'{100*z:g}%' for z in rr])
        ax.set_xlabel('Unburned methane share of shrinkage');ax.set_ylabel('Grid-delivery retention');letter(ax,lab)
    fig.colorbar(im,ax=axs,label='Grid minus power (t CO$_2$e / MWh raw)',shrink=.83,pad=.02)
    export(fig,'ExpFig5_methane_energy_boundary',['methane_energy_balance_summary.csv'],
       '2035 Central gate, 15% raw-gas self-consumption, all 8 weather years averaged in each of 25 cells. Panel a GWP100, b GWP20. This figure shows the ADDITIONAL-to-lambda upper-burden boundary; the maximum-overlap alternative is in the companion table. Energy delivery and forward upgrading loads are re-solved for all 5 retention values. Alpha allocations do not establish observed methane-loss attribution.')

if __name__=='__main__':
    assert json.loads((HERE/'qa/synthesis_qa.json').read_text())['all_expected_months_complete']
    heat_figure();import_figure();economic_figure();slow_figure();methane_figure()
    (HERE/'qa/figure_export_qa.json').write_text(json.dumps(qa,indent=2))
    (F/'captions.md').write_text('\n\n'.join('**'+r['figure']+'**\n\n'+r['note']+'\n\nSource data: '+', '.join(r['sources'])+'.' for r in qa))
    print('Exported',len(qa),'figures, each as PDF, SVG and PNG.')
