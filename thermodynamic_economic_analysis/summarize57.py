"""Audit and analyse completed simulations, without writing to manuscript v20."""
from __future__ import annotations
import argparse,json,hashlib,math
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parents[1];ROOT=HERE.parents[1]
SD=HERE/'inputs/source_data_v20';OUT=HERE/'report'
REP=[3,6,9,11,20,23,28,33];YEARS=[2028,2030,2033,2035]
K=.9408;G=.243023076;L=.025*.072*27

def save(df,name):
    df.to_csv(OUT/(name+'.csv'),index=False)

def safe_ratio(c,a):return c/a if a>1e-6 else np.nan

def load_annual(folder,pattern,expected,partial=False):
    rows=[];files=list((HERE/'results'/folder).glob(pattern));buckets={};residual=0.
    for p in files:
        d=json.loads(p.read_text());assert d['successful']
        key=(d['family'],d['year'],d['weather']);buckets.setdefault(key,[]).append(d['month'])
        for r in d['rows']:
            residual=max(residual,abs(r['balance_residual_MWh']))
            rows.append(dict(r,family=d['family'],year=d['year'],weather=d['weather'],month=d['month']))
    if not partial:
        assert len(files)==expected,(folder,pattern,len(files),expected)
        assert all(sorted(ms)==list(range(1,13)) for ms in buckets.values())
    complete={k for k,v in buckets.items() if sorted(v)==list(range(1,13))}
    rows=[r for r in rows if (r['family'],r['year'],r['weather']) in complete]
    if not rows:return pd.DataFrame(),dict(files=len(files),complete=0,max_balance_MWh=residual)
    df=pd.DataFrame(rows)
    meta=['family','year','weather','name','portfolio','mode']
    numeric=[c for c in df.select_dtypes(include='number').columns if c not in ['year','weather','month','grid_retention']]
    ann=df.groupby(meta,as_index=False)[numeric].sum()
    if 'grid_retention' in df:
        aux=df.groupby(meta,as_index=False).agg(grid_retention=('grid_retention','first'))
        ann=ann.merge(aux,on=meta)
    ann['D']=ann.fossil_displaced_MWh/ann.B_raw_MWh
    ann['A']=ann.net_abatement_GWP100_t/ann.B_raw_MWh
    ann['A20']=ann.net_abatement_GWP20_t/ann.B_raw_MWh
    ann['a_power']=ann.avoided_GWP100_t/ann.B_raw_MWh
    ann['k_delivered']=ann.delivered_CH4_MWh/ann.B_raw_MWh
    ann['heat_fraction']=ann.heat_need_MWh/ann.B_raw_MWh
    ann['raw_TWh']=ann.B_raw_MWh/1e6
    ann['delivered_TWh']=ann.delivered_CH4_MWh/1e6
    ann['electricity_TWh']=ann.electricity_MWh/1e6
    ann['grid_load_TWh']=ann.grid_load_MWh/1e6
    ann=ann.rename(columns={'exportable_CHP_heat_MWh':'gross_CHP_heat_MWh'})
    for c in ['system_net_value_saving_ex_ets_eur','system_net_value_saving_ex_ets_ex_eens_eur',
              'system_resource_cost_saving_ex_ets_eur','market_electricity_value_eur',
              'market_value_at_reference_prices_eur','market_load_cost_eur','ets_saving_eur',
              'cost_saving_unserved_penalty_eur','cost_saving_flex_utility_eur']:
        ann[c.replace('_eur','_per_raw')]=ann[c]/ann.B_raw_MWh
    return ann,dict(files=len(files),complete=len(complete),annual_rows=len(ann),max_balance_MWh=residual)

def upstream():
    r=pd.read_csv(SD/'resource_v39_pan_europe.csv');l=pd.read_csv(SD/'red_ii_part_d_lca_v40.csv').set_index('feedstock_key')
    cols={'manure':'manure_TWh','agri':'agri_residues_TWh','biowaste':'biowaste_sludge_TWh'}
    # Confirm the author-defined feedstock keys rather than silently guessing.
    keys=l.index.tolist();result={};ledger=[]
    for y in YEARS:
        d=r[(r.year==y)&(r.scenario=='Central')]
        vals={}
        for k,c in cols.items():
            match=k if k in keys else next(z for z in keys if k in z or (k=='agri' and 'crop' in z))
            energy=float(d[c].sum());total=float(d.sustainable_ad_TWh.sum())
            intensity=float(l.loc[match,'net_upstream_ex_leakage_t_per_MWh_CH4'])
            vals[k]=energy*intensity
            ledger.append(dict(year=y,feedstock=match,delivered_potential_TWh=energy,share=energy/total,
                inherited_upstream_t_per_MWh_CH4=intensity,
                contribution_t_per_MWh_raw=K*energy/total*intensity,
                statutory_ec_g_per_MJ=l.loc[match,'e_ec_statutory_g_MJ'],
                statutory_td_g_per_MJ=l.loc[match,'e_td_statutory_g_MJ'],
                statutory_manure_credit_g_per_MJ=l.loc[match,'e_sca_statutory_g_MJ'],
                engineering_transport_g_per_MJ=l.loc[match,'e_eng_td_g_MJ'],
                engineering_auxiliaries_g_per_MJ=l.loc[match,'e_eng_proc_ex_elec_leak_g_MJ']))
        result[y]=K*sum(vals.values())/float(d.sustainable_ad_TWh.sum())
    save(pd.DataFrame(ledger),'upstream_feedstock_accounting')
    return result

def paired_heat(df):
    powers=df[df['mode']=='power'].set_index(['year','weather','portfolio'])
    rows=[]
    for r in df[df['mode']!='power'].to_dict('records'):
        if r['name'].startswith('Central_K'):continue
        p=powers.loc[(r['year'],r['weather'],r['portfolio'])]
        if isinstance(p,pd.DataFrame):raise ValueError('Duplicate power reference')
        h=r['heat_fraction'];gap=r['A']-p.A
        export=max(0.,.488-h)
        rows.append(dict(year=r['year'],weather=r['weather'],portfolio=r['portfolio'],heat_mode=r['mode'],
              raw_TWh=r['raw_TWh'],gross_before_desulf_TWh=r['raw_TWh']/.995,
              delivered_TWh=r['delivered_TWh'],grid_load_TWh=r['grid_load_TWh'],
              site_D=p.D,site_A=p.A,grid_A=r['A'],gap=gap,
              site_A20=p.A20,grid_A20=r['A20'],gap20=r['A20']-p.A20,
              internal_heat_per_raw=h,exportable_heat_per_raw=export,
              h_star=gap/(export*G/.9),
              q_star=(p.A-r['a_power']+L)/(r['k_delivered']*G),
              gap_at_full_export_heat=gap-export*G/.9,
              site_abatement_Mt=p.net_abatement_GWP100_t/1e6,
              grid_abatement_Mt=r['net_abatement_GWP100_t']/1e6,
              gain_Mt=gap*r['raw_TWh']))
    out=pd.DataFrame(rows);save(out,'heat_by_weather')
    group=out.groupby(['year','portfolio','heat_mode'],as_index=False)
    summary=group.agg(n=('weather','size'),raw_TWh=('raw_TWh','mean'),delivered_TWh=('delivered_TWh','mean'),
        grid_load_TWh=('grid_load_TWh','mean'),site_D=('site_D','mean'),site_A=('site_A','mean'),grid_A=('grid_A','mean'),
        gap=('gap','mean'),gap_min=('gap','min'),gap_max=('gap','max'),
        h_star=('h_star','mean'),q_star=('q_star','mean'),gap_full_heat=('gap_at_full_export_heat','mean'),
        exportable_heat_per_raw=('exportable_heat_per_raw','mean'))
    save(summary,'heat_summary')
    cr=[];ay=[]
    for (port,mode,w),g in out.groupby(['portfolio','heat_mode','weather']):
        if sorted(g.year)!=YEARS:continue
        g=g.sort_values('year'); yy=np.arange(2028,2036)
        vals={k:np.interp(yy,g.year,g[k]) for k in ['site_abatement_Mt','grid_abatement_Mt','raw_TWh','delivered_TWh','grid_load_TWh']}
        for j,y in enumerate(yy):ay.append(dict(portfolio=port,heat_mode=mode,weather=w,year=y,**{k:v[j] for k,v in vals.items()},gain_Mt=vals['grid_abatement_Mt'][j]-vals['site_abatement_Mt'][j]))
        cr.append(dict(portfolio=port,heat_mode=mode,weather=w,site_Mt=sum(vals['site_abatement_Mt']),grid_Mt=sum(vals['grid_abatement_Mt']),gain_Mt=sum(vals['grid_abatement_Mt']-vals['site_abatement_Mt'])))
    save(pd.DataFrame(ay),'rollout_annual_interpolated')
    c=pd.DataFrame(cr);save(c,'rollout_cumulative_by_weather')
    if len(c):save(c.groupby(['portfolio','heat_mode'],as_index=False).agg(n=('weather','size'),site_Mt=('site_Mt','mean'),grid_Mt=('grid_Mt','mean'),gain_Mt=('gain_Mt','mean'),gain_min=('gain_Mt','min'),gain_max=('gain_Mt','max')),'rollout_cumulative_summary')
    return out,summary

def economics(df,u):
    costs=pd.read_csv(SD/'cost_components.csv');hc=pd.read_csv(ROOT/'dataset_one/49_use_value_v36/inputs/hicp_2020_2025.csv').set_index('time').value
    chp=json.loads((ROOT/'dataset_one/39_public_validation_system_comparison_v27/economics/cost_scenarios.json').read_text())['cases']['central']
    crf=lambda r,n:r/(1-(1+r)**(-n))
    cap=chp['engine_capex']*hc[2024]/hc[2020];fom=chp['engine_fom']*hc[2024]/hc[2020];vom=chp['engine_vom']*hc[2024]/hc[2020]
    capraw=cap*crf(.07,25)*.4/8000;operaw=fom*.4/8000+vom*.4
    powers=df[df['mode']=='power'];rows=[]
    for r in powers.to_dict('records'):
        if r['portfolio'] not in ['Fleet','Central_gate','Central_gross']:continue
        y=r['year'];old=costs[(costs.year==y)&(costs.use=='Site power')].iloc[0]
        prod=old.production*(.85 if r['portfolio']=='Central_gross' else 1)
        cg=costs[(costs.year==y)&(costs.use=='Grid injection')].iloc[0]
        gas_price=-cg.fuel_saving/K
        other=sum(r['delta_fuel_'+t+'_MWh'] for t in ['Lignite','Hard coal','Light oil','Heavy oil','Shale oil'])
        matched_fuel_credit=(r['delta_fuel_gas_MWh']*gas_price+other*gas_price*.72)/r['B_raw_MWh']
        for asset,engine in [('new_engine',capraw+operaw),('existing_sunk_engine',operaw),
                             ('retrofit_10pct_10yr',operaw+.1*cap*crf(.07,10)*.4/8000),
                             ('retrofit_25pct_10yr',operaw+.25*cap*crf(.07,10)*.4/8000),
                             ('retrofit_50pct_10yr',operaw+.5*cap*crf(.07,10)*.4/8000)]:
            ur=u[y]*(.85 if r['portfolio']=='Central_gross' else 1) if r['portfolio'].startswith('Central') else np.nan
            for val,col in [('system_ex_ETS_ex_scarcity','system_net_value_saving_ex_ets_ex_eens_per_raw'),
                            ('system_ex_ETS_with_scarcity','system_net_value_saving_ex_ets_per_raw'),
                            ('resource_cost_only_ex_ETS','system_resource_cost_saving_ex_ets_per_raw'),
                            ('wholesale_revenue_including_scarcity','market_electricity_value_per_raw')]:
                net=prod+engine-r[col];full=r['A']-ur
                rows.append(dict(year=y,weather=r['weather'],portfolio=r['portfolio'],asset=asset,valuation=val,
                    production=prod,engine=engine,electricity_value=r[col],net_cost=net,energy_abatement=r['A'],
                    upstream_intensity=ur,full_LCA_abatement=full,abatement_cost_energy=safe_ratio(net,r['A']),
                    abatement_cost_full_LCA=safe_ratio(net,full),
                    source_old_cost=old.net,ets_saving=r['ets_saving_per_raw'],
                    matched_fuel_only_net_cost=prod+engine-matched_fuel_credit,
                    scarcity_value=r['cost_saving_unserved_penalty_per_raw'],
                    flex_utility_gain=r['cost_saving_flex_utility_per_raw']))
    econ=pd.DataFrame(rows);save(econ,'power_economics_by_weather')
    es=econ.groupby(['year','portfolio','asset','valuation'],as_index=False).agg(n=('weather','size'),
        production=('production','mean'),engine=('engine','mean'),value=('electricity_value','mean'),net_cost=('net_cost','mean'),
        A=('energy_abatement','mean'),A_full=('full_LCA_abatement','mean'),scarcity_value=('scarcity_value','mean'),
        source_old_cost=('source_old_cost','mean'),ETS_saving=('ets_saving','mean'),flex_utility_gain=('flex_utility_gain','mean'))
    matched=econ.groupby(['year','portfolio','asset','valuation'],as_index=False).agg(matched_fuel_only_net_cost=('matched_fuel_only_net_cost','mean'))
    es=es.merge(matched,on=['year','portfolio','asset','valuation'])
    es['cost_energy']=[safe_ratio(c,a) for c,a in zip(es.net_cost,es.A)]
    es['cost_full_LCA']=[safe_ratio(c,a) for c,a in zip(es.net_cost,es.A_full)]
    save(es,'power_economics_summary')
    # Grid economics retain empirical all-in upgrading/injection costs. Add only
    # the INCREMENTAL HP electricity cost; otherwise the original upgrading power
    # would be counted twice. CHP and raw production costs remain separate.
    base=df[(df['mode']=='legacy')&~df.name.str.startswith('Central_K')].set_index(['year','weather','portfolio'])
    gridrows=[]
    for r in df[(df['mode']!='power')&~df.name.str.startswith('Central_K')].to_dict('records'):
        if r['portfolio'] not in ['Fleet','Central_gate','Central_gross']:continue
        y=r['year'];c=costs[(costs.year==y)&(costs.use=='Grid injection')].iloc[0];br=base.loc[(y,r['weather'],r['portfolio'])]
        prod=c.production*(.85 if r['portfolio']=='Central_gross' else 1)
        fraction=r['k_delivered']/K;h=r['heat_fraction'];inc_elec=0.;equipment=0.;hp_market=0.
        if r['mode'].startswith('hp'):
            # DEA 2026 sheet 1.1, costs in EUR2025. COP=3 is the reviewer scenario,
            # deliberately not the catalogue's source-temperature-specific COP.
            caphp=np.interp(y,[2025,2030,2035],[.95,.94,.91])*1e6
            fomhp=np.interp(y,[2025,2030,2035],[2127,2095,2032])
            vomhp=np.interp(y,[2025,2030,2035],[3.07,3.02,2.93])
            equipment=h*((caphp*crf(.07,25)+fomhp)/8000+vomhp)*hc[2024]/hc[2025]
            inc_elec=br.system_net_value_saving_ex_ets_ex_eens_per_raw-r['system_net_value_saving_ex_ets_ex_eens_per_raw']
            hp_market=(h/3)/(.03*K+h/3)*r['market_load_cost_per_raw']
        elif r['mode'].startswith('self'):
            equipment=h*((90000*crf(.07,25)+2000)/8000+1.23)*hc[2024]/hc[2025]
        gas_price=-c.fuel_saving/K
        net=prod+c.use_specific*fraction-r['k_delivered']*gas_price+equipment+inc_elec
        ur=u[y]*(.85 if r['portfolio']=='Central_gross' else 1) if r['portfolio'].startswith('Central') else np.nan
        af=r['A']-ur
        # Fixed installed upgrading CAPEX (10 EUR2021/MWh_CH4) alternative to resizing.
        fixed_cap_adder=max(0,1-fraction)*10*hc[2024]/hc[2021]*K
        for rural in [0.,5.,10.,20.,40.]:
            nn=net+rural*r['k_delivered']
            gridrows.append(dict(year=y,weather=r['weather'],portfolio=r['portfolio'],heat_mode=r['mode'],rural_fee_per_CH4=rural,
                net_cost=nn,net_cost_fixed_upgrader=nn+fixed_cap_adder,production=prod,processing=c.use_specific*fraction,
                displaced_gas_value=r['k_delivered']*gas_price,heat_equipment=equipment,incremental_HP_electricity=inc_elec,
                HP_market_electricity_including_scarcity=hp_market,
                net_cost_HP_market_including_scarcity=nn-inc_elec+hp_market,
                A=r['A'],A_full=af,cost_energy=safe_ratio(nn,r['A']),cost_full_LCA=safe_ratio(nn,af)))
    gr=pd.DataFrame(gridrows);save(gr,'grid_economics_by_weather')
    gs=gr.groupby(['year','portfolio','heat_mode','rural_fee_per_CH4'],as_index=False).agg(n=('weather','size'),
        net_cost=('net_cost','mean'),net_cost_fixed_upgrader=('net_cost_fixed_upgrader','mean'),A=('A','mean'),A_full=('A_full','mean'),
        heat_equipment=('heat_equipment','mean'),incremental_HP_electricity=('incremental_HP_electricity','mean'))
    gs['cost_energy']=[safe_ratio(c,a) for c,a in zip(gs.net_cost,gs.A)]
    gs['cost_full_LCA']=[safe_ratio(c,a) for c,a in zip(gs.net_cost,gs.A_full)]
    save(gs,'grid_economics_summary')
    # Incremental conversion: common digestion cost AND manure credit cancel.
    pr=econ[(econ.valuation=='system_ex_ETS_ex_scarcity') & (econ.asset.isin(['existing_sunk_engine','retrofit_10pct_10yr','retrofit_25pct_10yr','new_engine']))]
    tr=gr.merge(pr[['year','weather','portfolio','asset','net_cost','energy_abatement']],on=['year','weather','portfolio'],suffixes=('_grid','_power'))
    tr['delta_cost']=tr.net_cost_grid-tr.net_cost_power;tr['delta_abatement']=tr.A-tr.energy_abatement
    tr['incremental_cost_per_t']=[safe_ratio(c,a) for c,a in zip(tr.delta_cost,tr.delta_abatement)]
    save(tr,'incremental_route_choice_by_weather')
    ts=tr.groupby(['year','portfolio','heat_mode','rural_fee_per_CH4','asset'],as_index=False).agg(n=('weather','size'),delta_cost=('delta_cost','mean'),delta_abatement=('delta_abatement','mean'))
    ts['incremental_cost_per_t']=[safe_ratio(c,a) for c,a in zip(ts.delta_cost,ts.delta_abatement)]
    save(ts,'incremental_route_choice_summary')
    # Full-LCA addendum for all original S10 pathways (36-weather climate source).
    ps=pd.read_csv(SD/'portfolio_trajectory_summary.csv');ps=ps[ps.tag=='Central'].set_index('year');oldrows=[]
    for y in YEARS:
        for use,col in [('Grid injection','net_grid_GWP100_mean'),('CNG truck (vs diesel)','net_CNG_diesel_GWP100_mean')]:
            c=costs[(costs.year==y)&(costs.use==use)].iloc[0];a=float(ps.loc[y,col]);af=a-u[y]
            oldrows.append(dict(year=y,pathway=use,n_weather=36,net_cost=c.net,A=a,A_full=af,cost_energy=c.net/a,cost_full_LCA=c.net/af))
        c=costs[(costs.year==y)&(costs.use=='CNG truck (vs diesel)')].iloc[0]
        nc=c.production+19.8115+21.8627*K+c.fuel_saving*(.8299/.8303);a=float(ps.loc[y,'net_LNG_diesel_GWP100_mean']);af=a-u[y]
        oldrows.append(dict(year=y,pathway='LNG truck (vs diesel)',n_weather=36,net_cost=nc,A=a,A_full=af,cost_energy=nc/a,cost_full_LCA=nc/af))
    save(pd.DataFrame(oldrows),'original_S10_full_LCA_addendum')
    return es,gs

def imports(linked):
    dc=pd.read_csv(SD/'eraa_dispatch_costs.csv').set_index('year')
    linked_price=100*dc.loc[2035,'gas_CCGT_EUR_per_MWhe']/dc.loc[2028,'gas_CCGT_EUR_per_MWhe']
    b=pd.read_csv(SD/'portfolios_by_weather.csv');b=b[(b.tag=='Central')&(b.year==2035)].set_index('weather')
    p=linked[linked['mode']=='power'].set_index('weather');g=linked[linked['mode']=='legacy'].set_index('weather')
    rows=[]
    for w in p.index:
        a=p.loc[w];c=b.loc[w];gr=g.loc[w]
        rows.append(dict(weather=w,representative8=w in REP,flat_D=c.D,linked_D=a.D,delta_D=a.D-c.D,
            flat_A=c.net_site_GWP100_25,linked_A=a.A,linked_grid_A=gr.A,linked_gap=gr.A-a.A,
            flat_import_response=c.resp_imports,linked_import_response=a.balance_reduced_external_import_MWh/a.electricity_MWh,
            flat_external_price=100.,linked_external_price=linked_price))
    out=pd.DataFrame(rows);save(out,'import_pricing_by_weather');s=[]
    for label,sub in [('all36',out),('representative8',out[out.representative8])]:
        for mode in ['flat','linked']:
            s.append(dict(ensemble=label,price=mode,n=len(sub),D=sub[mode+'_D'].mean(),D_min=sub[mode+'_D'].min(),D_max=sub[mode+'_D'].max(),
                A=sub[mode+'_A'].mean(),A_min=sub[mode+'_A'].min(),A_max=sub[mode+'_A'].max(),n_warming=int((sub[mode+'_A']<0).sum())))
    save(pd.DataFrame(s),'import_pricing_summary')
    return out,pd.DataFrame(s)

def loss_audit(df):
    base=df[(df.year==2035)&(df.portfolio=='Central_gate')]
    powers=base[base['mode']=='power'].set_index('weather')
    grids=base[base['mode'].isin(['legacy','self15','hp15'])]
    rows=[]
    for r in grids.to_dict('records'):
        retention=r.get('grid_retention',np.nan)
        retention=.96 if not np.isfinite(retention) else retention
        fraction=.85 if r['mode']=='self15' else 1.
        loss=(1-.98*retention)*fraction
        for alpha in [0.,.1,.25,.5,1.]:
            escaped=alpha*loss;oxidized=(1-alpha)*loss
            # v20 lambda is TOTAL supply-chain loss, including upgrading/engine
            # slip; it is not a measured independent upstream component. Bound
            # possible overlap instead of silently counting it a second time.
            for regime,overlap in [('additional_to_lambda',0.),('maximum_overlap',min(.025,escaped))]:
                outside=.025-overlap;charged=escaped-overlap
                rows.append(dict(weather=r['weather'],mode=r['mode'],grid_retention=retention,unburned_share_of_shrinkage=alpha,
                    lambda_interpretation=regime,raw_inlet_including_common_loss=1+outside,
                    baseline_loss_outside_K=outside,overlap_with_baseline_lambda=overlap,
                    own_heat_burn=1-fraction,upgrading_tail=fraction*.02,network_shrinkage=fraction*.98*(1-retention),
                    delivered_CH4=r['k_delivered'],oxidized_shrinkage=oxidized,unburned_K_shrinkage=escaped,
                    charged_additional_CH4_loss=charged,total_route_loss=.025+charged,
                    fixed_2p5pct_total_can_contain_K_escape=escaped<=.025+1e-12,
                    mass_balance_error=1+outside-(outside+1-fraction+r['k_delivered']+oxidized+escaped),
                    grid_A=r['A']-charged*.072*27,grid_A20=r['A20']-charged*.072*79.7,
                    gap=r['A']-charged*.072*27-powers.loc[r['weather'],'A'],
                    gap20=r['A20']-charged*.072*79.7-powers.loc[r['weather'],'A20']))
    out=pd.DataFrame(rows);assert out.mass_balance_error.abs().max()<1e-12;save(out,'methane_energy_balance_sensitivity')
    summary=out.groupby(['mode','grid_retention','unburned_share_of_shrinkage','lambda_interpretation'],as_index=False).agg(n=('weather','size'),grid_A=('grid_A','mean'),gap=('gap','mean'),gap_min=('gap','min'),gap20=('gap20','mean'),gap20_min=('gap20','min'))
    save(summary,'methane_energy_balance_summary')
    return summary

def slow_vre():
    b=pd.read_csv(SD/'portfolios_by_weather.csv');slow=pd.read_csv(SD/'exp6_slow_vre_2035.csv');rows=[]
    for y in [2028,2035]:
        for r in b[(b.tag=='Central')&(b.year==y)&b.weather.isin(REP)].itertuples():
            rows.append(dict(scenario=f'{y}_NationalTrends',year=y,weather=r.weather,D=r.D,site_A=r.net_site_GWP100_25,grid_A=r.net_grid_GWP100_25,gap=r.grid_minus_site_GWP100,raw_TWh=r.biomethane_TWh,grid_accounting='explicit_forward_load'))
    for r in slow[slow.tag=='Central_SlowVRE_2035'].itertuples():
        rows.append(dict(scenario='2035_half_VRE_growth',year=2035,weather=r.weather,D=r.D,site_A=r.net_site_energy_25,grid_A=r.net_grid_equal_raw_25,gap=r.opp_cost_equal_raw_25,raw_TWh=r.biomethane_TWh,grid_accounting='inherited_KpMEF_proxy'))
    out=pd.DataFrame(rows);save(out,'slow_vre_reanalysis_by_weather')
    save(out.groupby('scenario',as_index=False).agg(n=('weather','size'),D=('D','mean'),site_A=('site_A','mean'),grid_A=('grid_A','mean'),gap=('gap','mean'),gap_min=('gap','min'),gap_max=('gap','max')),'slow_vre_reanalysis_summary')
    return out

def rural_costs():
    # The 4700 EUR/(Nm3/h) source is a historical investment threshold, not a
    # current tariff. Evaluate its engineering implication; do not relabel as +20.
    rows=[]
    for cap in [4700.,10000.,15000.,20000.]:
        for flh in [4000.,6000.,8000.]:
            r=.07;n=25;fom=.02;crf=r/(1-(1+r)**(-n));lhv=.0108
            rows.append(dict(capex_EUR_per_Nm3h=cap,annual_hours=flh,LHV_MWh_per_Nm3=lhv,life_years=n,WACC=r,FOM_fraction=fom,
              levelized_fee_EUR_per_MWh=cap*(crf+fom)/(flh*lhv),
              implied_capex_for_20EUR_per_MWh=20*flh*lhv/(crf+fom),
              provenance='4700: BIP TF4.4 2024 p14 historical threshold; other capex/FLH/WACC/FOM/LHV are declared engineering scenarios'))
    save(pd.DataFrame(rows),'rural_fee_engineering_sweep')

def q_sweep(df):
    powers=df[df['mode']=='power'].set_index(['year','weather','portfolio'])
    rows=[]
    for r in df[(df['mode']!='power')&~df.name.str.startswith('Central_K')].to_dict('records'):
        p=powers.loc[(r['year'],r['weather'],r['portfolio'])]
        for q in [0.,.1,.148,.25,.5,.75,1.]:
            aq=r['a_power']+q*r['k_delivered']*G-L
            rows.append(dict(year=r['year'],weather=r['weather'],portfolio=r['portfolio'],heat_mode=r['mode'],q=q,
                        grid_A=aq,site_A=p.A,gap=aq-p.A))
    save(pd.DataFrame(rows),'gas_substitution_q_sweep')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--partial',action='store_true');args=ap.parse_args();OUT.mkdir(exist_ok=True)
    heat,qh=load_annual('monthly','heat_econ_*.json',384,args.partial)
    bound,qb=load_annual('boundary','boundary_*.json',384,args.partial)
    linked,qi=load_annual('monthly','linked_*.json',432,args.partial)
    qa=dict(heat=qh,boundary=qb,linked=qi,partial=args.partial)
    if args.partial:
        print(json.dumps(qa,indent=2));return
    assert len(heat)==960 and len(bound)==336 and len(linked)==72
    heat=heat[heat.portfolio!='Ramp_gross']
    full=pd.concat([heat,bound],ignore_index=True)
    assert len(full)==1104
    save(full,'dispatch_annual_by_weather');save(linked,'linked_dispatch_annual_by_weather')
    old=pd.read_csv(SD/'portfolios_by_weather.csv')
    reg=[]
    for port,tag in [('Central_gate','Central'),('Fleet','Fleet')]:
        p=full[(full.portfolio==port)&(full['mode']=='power')]
        z=p.merge(old[old.tag==tag],on=['year','weather'],suffixes=('_new','_v20'))
        for r in z.itertuples():reg.append(dict(portfolio=port,year=r.year,weather=r.weather,delta_D=r.D_new-r.D_v20,delta_A=r.A-r.net_site_GWP100_25))
    reg=pd.DataFrame(reg);save(reg,'baseline_reproduction_checks')
    qa['max_baseline_delta_D']=float(reg.delta_D.abs().max());qa['max_baseline_delta_A']=float(reg.delta_A.abs().max())
    assert qa['max_baseline_delta_D']<1e-5
    u=upstream();(OUT/'upstream_intensity_by_year.json').write_text(json.dumps(u,indent=2))
    paired_heat(full);economics(full,u);imports(linked);loss_audit(full);slow_vre();rural_costs();q_sweep(full)
    cf=pd.read_csv(SD/'counterfactual_46zones.csv');audit=cf.groupby('year',as_index=False).agg(n=('weather','size'),mean_weather_curtail_fraction=('curtail_rate','mean'),curtail_TWh=('curtail_TWh','sum'),VRE_TWh=('vre_TWh','sum'))
    audit['ratio_of_ensemble_totals']=audit.curtail_TWh/audit.VRE_TWh;save(audit,'curtailment_rounding_audit')
    qa.update(final_annual_route_records=len(full)+len(linked),new_linked_hydro_anchors=36,all_expected_months_complete=True)
    (HERE/'qa/synthesis_qa.json').write_text(json.dumps(qa,indent=2))
    print(json.dumps(qa,indent=2))
if __name__=='__main__':main()
