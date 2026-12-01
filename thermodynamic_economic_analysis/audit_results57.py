"""Independent physical/accounting acceptance checks on the completed supplement."""
from pathlib import Path
import hashlib,json,math
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parents[1];ROOT=HERE.parents[1];R=HERE/'report'

def main():
    checks=[]
    def check(name,condition,details):
        checks.append(dict(name=name,passed=bool(condition),details=details))
        assert condition,(name,details)
    def close(name,left,right,atol=1e-6):
        err=float(np.max(np.abs(np.asarray(left)-np.asarray(right))))
        check(name,err<=atol,dict(max_absolute_difference=err,tolerance=atol))
    for manifest in ['protected_input_manifest','numerical_dependency_manifest']:
        m=json.loads((HERE/'inputs'/f'{manifest}.json').read_text());changed=[]
        for rel,meta in m.items():
            p=ROOT/rel
            if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=meta['sha256']:changed.append(rel)
        check(manifest,not changed,dict(files=len(m),changed=changed))
    s=json.loads((HERE/'qa/synthesis_qa.json').read_text())
    check('completed_synthesis',s['all_expected_months_complete'],s['final_annual_route_records'])
    anchors=sorted((HERE/'results/anchors').glob('linked_2035_WS*.npy'))
    check('36_finite_annual_hydro_anchors',len(anchors)==36 and all(np.load(p).shape[0]==13 and np.isfinite(np.load(p)).all() for p in anchors),dict(files=len(anchors),month_boundaries=13))
    d=pd.read_csv(R/'dispatch_annual_by_weather.csv');l=pd.read_csv(R/'linked_dispatch_annual_by_weather.csv')
    check('canonical_record_count',len(d)==1104 and len(l)==72,dict(main=len(d),imports=len(l)))
    all_d=pd.concat([d,l],ignore_index=True)
    check('unique_route_keys',not all_d.duplicated(['family','year','weather','name']).any(),len(all_d))
    check('monthly_balances',float(all_d.balance_residual_MWh.abs().max())<1e-4,float(all_d.balance_residual_MWh.abs().max()))
    for family,folder,prefix,count in [('heat_econ','monthly','heat_econ',384),('boundary','boundary','boundary',384),('linked','monthly','linked',432)]:
        files=list((HERE/'results'/folder).glob(prefix+'_*.json'));buckets={}
        for f in files:
            z=json.loads(f.read_text());assert z['successful']
            buckets.setdefault((z['year'],z['weather']),[]).append((z['month'],z['hours']))
        check(f'{family}_8760_hours',len(files)==count and all(sorted(m for m,h in v)==list(range(1,13)) and sum(h for m,h in v)==8760 for v in buckets.values()),dict(files=len(files),annual_states=len(buckets)))
    close('ETS_deduction',all_d.system_net_value_saving_ex_ets_eur,all_d.objective_saving_eur-all_d.ets_saving_eur,.05)
    close('scarcity_deduction',all_d.system_net_value_saving_ex_ets_ex_eens_eur,all_d.system_net_value_saving_ex_ets_eur-all_d.cost_saving_unserved_penalty_eur,.05)
    components=all_d.system_resource_cost_saving_ex_ets_eur+all_d.cost_saving_unserved_penalty_eur+all_d.cost_saving_flex_utility_eur+all_d.cost_saving_tie_break_eur
    difference=(all_d.system_net_value_saving_ex_ets_eur-components).abs()
    # Compare on the reported functional unit. Annual monetary totals are of
    # order billions of EUR; subtracting large objective values gives ~0.1 EUR
    # absolute roundoff, below 1e-9 EUR per MWh raw in the completed results.
    per_raw=float((difference/all_d.B_raw_MWh).max())
    check('objective_components',per_raw<1e-8,dict(max_difference_EUR=float(difference.max()),max_difference_EUR_per_MWh_raw=per_raw,tolerance_EUR_per_MWh_raw=1e-8))
    power=all_d[all_d['mode']=='power'];grid=all_d[all_d['mode']!='power']
    close('CHP_electrical_efficiency',power.electricity_MWh,.4*power.B_raw_MWh,.01)
    close('CHP_gross_heat',power.gross_CHP_heat_MWh,.488*power.B_raw_MWh,.01)
    close('upgrading_and_HP_electricity',grid.grid_load_MWh,.03*grid.delivered_CH4_MWh+np.where(grid['mode'].str.startswith('hp'),grid.heat_need_MWh/3,0),.01)
    retention=grid.grid_retention.fillna(.96)
    ownheat=np.where(grid['mode'].str.startswith('self'),grid.heat_need_MWh/.9,0)
    close('CH4_delivery_and_internal_heat',grid.delivered_CH4_MWh,.98*retention*(grid.B_raw_MWh-ownheat),.01)
    fleet=d[(d.portfolio=='Fleet')&(d.year==2028)].set_index(['weather','mode'])
    ramp=d[(d.portfolio=='Ramp_gross')&(d.year==2028)].set_index(['weather','mode'])
    for col in ['B_raw_MWh','A','D','delivered_CH4_MWh','grid_load_MWh']:
        close('gross_ramp_2028_equals_fleet_'+col,fleet[col].sort_index(),ramp[col].sort_index(),.001 if col.endswith('MWh') else 1e-7)
    rc=d[(d.portfolio=='Ramp_gross')&(d.year==2035)&(d['mode']=='power')].set_index('weather')
    cc=d[(d.portfolio=='Central_gross')&(d.year==2035)&(d['mode']=='power')].set_index('weather')
    close('gross_ramp_2035_supply_endpoint',rc.B_raw_MWh.sort_index(),cc.B_raw_MWh.sort_index(),.01)
    # A particularly useful independent boundary check: after 15% heat deduction,
    # gross Central grid has EXACTLY the old raw-gate gas/upgrade quantity. It has
    # the same dispatch, but different raw denominator and upstream-loss quantity.
    cg=d[(d.portfolio=='Central_gross')&(d['mode']=='self15')].set_index(['year','weather'])
    cl=d[(d.portfolio=='Central_gate')&(d['mode']=='legacy')&~d.name.str.startswith('Central_K')].set_index(['year','weather'])
    for col in ['delivered_CH4_MWh','grid_load_MWh','avoided_GWP100_t']:
        close('gross_self15_equals_gate_legacy_'+col,cg[col].sort_index(),cl[col].sort_index(),.01)
    h=pd.read_csv(R/'heat_by_weather.csv');gas=.243023076
    close('heat_threshold_reconstructs_gap',h.h_star*h.exportable_heat_per_raw*gas/.9,h.gap,1e-10)
    # For fixed dispatch, the extra gas-substitution share between q* and one
    # reproduces the reported route gap.
    gh=grid[~grid.name.str.startswith('Central_K')].merge(h[['year','weather','portfolio','heat_mode','q_star','gap']],left_on=['year','weather','portfolio','mode'],right_on=['year','weather','portfolio','heat_mode'])
    close('gas_substitution_threshold_reconstructs_gap',(1-gh.q_star)*gh.k_delivered*gas,gh.gap,1e-8)
    ml=pd.read_csv(R/'methane_energy_balance_sensitivity.csv')
    check('methane_mass_balance',len(ml)==1200 and ml.mass_balance_error.abs().max()<1e-12,dict(rows=len(ml),max_error=float(ml.mass_balance_error.abs().max())))
    gb=ml.groupby(['weather','mode','grid_retention','lambda_interpretation'])
    close('physical_escape_same_GWP_mass',(ml.grid_A-ml.grid_A20)-(gb.grid_A.transform('max')-gb.grid_A20.transform('max')),ml.charged_additional_CH4_loss*.072*(79.7-27),1e-10)
    mo=ml[ml.lambda_interpretation=='maximum_overlap']
    close('lambda_overlap_never_double_counted',mo.total_route_loss,np.maximum(.025,mo.unburned_K_shrinkage),1e-12)
    p=pd.read_csv(R/'power_economics_by_weather.csv');g=pd.read_csv(R/'grid_economics_by_weather.csv')
    c=p[p.portfolio.str.startswith('Central')]
    close('full_LCA_preserves_upstream_credit',c.full_LCA_abatement,c.energy_abatement-c.upstream_intensity,1e-10)
    check('fleet_upstream_not_invented',p[p.portfolio=='Fleet'].full_LCA_abatement.isna().all(),int((p.portfolio=='Fleet').sum()))
    check('nonpositive_abatement_not_priced',p.loc[p.energy_abatement<=0,'abatement_cost_energy'].isna().all(),int((p.energy_abatement<=0).sum()))
    close('rural_fee_charged_on_actual_delivery',g[g.rural_fee_per_CH4==20].net_cost.to_numpy()-g[g.rural_fee_per_CH4==0].net_cost.to_numpy(),
          g[g.rural_fee_per_CH4==20].merge(d[(d['mode']!='power')&~d.name.str.startswith('Central_K')][['year','weather','portfolio','mode','k_delivered']],left_on=['year','weather','portfolio','heat_mode'],right_on=['year','weather','portfolio','mode']).k_delivered.to_numpy()*20,1e-8)
    imp=pd.read_csv(R/'import_pricing_by_weather.csv')
    check('import_all36_and_requested8',sorted(imp.weather)==list(range(1,37)) and imp.representative8.sum()==8,dict(all=len(imp),representative=int(imp.representative8.sum())))
    check('import_positive_sign_count',int((imp.linked_A>=0).sum())==36-int((imp.linked_A<0).sum()),dict(warming=int((imp.linked_A<0).sum()),nonwarming=int((imp.linked_A>=0).sum())))
    out=dict(all_passed=all(x['passed'] for x in checks),checks=checks)
    (HERE/'qa/independent_results_audit.json').write_text(json.dumps(out,indent=2))
    print(json.dumps(dict(all_passed=out['all_passed'],checks=len(checks)),indent=2))
if __name__=='__main__':main()
