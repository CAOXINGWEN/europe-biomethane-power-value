"""Clean-room numerical, provenance, and open-source SciPy HiGHS LP replay verification (v26)."""
from __future__ import annotations
from pathlib import Path
import hashlib
import itertools
import json
import re
import subprocess
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
V = HERE.parent
SD = V / 'source_data'
Q = V / 'qa'
Q.mkdir(parents=True, exist_ok=True)
checks = []


def check(name, ok, detail=None):
    checks.append({'check': name, 'passed': bool(ok), 'detail': detail})


def close(name, a, b, tol=1e-9):
    e = float(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float))))
    check(name, np.isfinite(e) and e <= tol, {'max_abs_error': e, 'tolerance': tol})


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(n):
    p = SD / f'{n}.csv'
    if not p.is_file() and n.endswith('_v40'):
        p = SD / f"{n[:-4]}.csv"
    elif not p.is_file() and (SD / f'{n}_v40.csv').is_file():
        p = SD / f'{n}_v40.csv'
    return pd.read_csv(p)


# 1. Verify source_manifest SHA-256 integrity (100% self-contained inside source_data/)
manifest = json.loads((SD / 'source_manifest.json').read_text())
check('source_manifest_nonempty', len(manifest) >= 25, len(manifest))
for rel, r in manifest.items():
    p = SD / rel
    check('sha:' + rel, p.is_file() and sha(p) == r['sha256'])

# 2. Verify BOTH open-source SciPy HiGHS LP replay benchmarks (24-zone AND 46-zone continental + fleet repurposing)
replay24 = subprocess.run([sys.executable, str(V / 'example/replay.py')], capture_output=True, text=True)
check('open_lp_replay_24zone_passes', replay24.returncode == 0, replay24.stdout.strip()[:240])
replay46 = subprocess.run([sys.executable, str(V / 'example/replay_46zone.py')], capture_output=True, text=True)
check('open_lp_replay_46zone_passes', replay46.returncode == 0, replay46.stdout.strip()[:240])

# 4. Verify bundled solver QA summaries and 13-case monolithic 8,760-h accuracy
for qfn in ['analyze_v39_qa.json', 'v40_closure_run_qa.json', 'v41_closure_run_qa.json']:
    qp = SD / 'solver_qa' / qfn
    check(f'solver_qa_bundled:{qfn}', qp.is_file() and json.loads(qp.read_text()).get('passed', False))
if (SD / 'solver_qa' / 'v56_closure_run_qa.json').is_file():
    check('solver_qa_bundled:v56_closure_run_qa.json', json.loads((SD / 'solver_qa' / 'v56_closure_run_qa.json').read_text()).get('passed', False))

mono_path = SD / 'monolithic_vs_monthly_anchor_qa.json'
check('monolithic_vs_monthly_qa_exists', mono_path.is_file())
if mono_path.is_file():
    mq = json.loads(mono_path.read_text())
    diffs = [abs(float(r['diff'])) for r in mq['cases']]
    check('monolithic_13_cases', len(diffs) == 13, len(diffs))
    check('monolithic_vs_monthly_accuracy', max(diffs) <= 0.012, {'max_abs_diff_D': max(diffs), 'n_cases': len(diffs)})

# 5. Verify 7-portfolio x 4-year x 36-weather core matrix, retirement counterfactual, & unified plant-gate raw ledger
pbw = read('portfolios_by_weather')
check('portfolios_1008_unique', len(pbw) == 1008 and not pbw.duplicated(['tag', 'year', 'weather']).any(), len(pbw))
check('fleet_uses_retirement_counterfactual', (pbw[pbw.tag == 'Fleet']['counterfactual_basis'] == 'ERAA_100pct_retirement_reanchored').all())
RAW_2035 = 447.3297947505765 / 0.9408  # 475.4781 TWh_raw
close('central_2035_raw_475_48_TWh', pbw[(pbw.tag == 'Central') & (pbw.year == 2035)]['biomethane_TWh'].mean(), RAW_2035, 1e-2)
close('central_2035_site_el_190_19_TWhe', pbw[(pbw.tag == 'Central') & (pbw.year == 2035)]['site_generation_TWh'].mean(), 0.40 * RAW_2035, 1e-2)
for tag_m in ['Central', 'EU27_Central', 'Fleet', 'Legacy15_FoodWaste']:
    sub_m = pbw[pbw.tag == tag_m].pivot(index='weather', columns='year', values='D')
    check(f'{tag_m}_36_weathers_monotone_decline', (np.diff(sub_m[[2028, 2030, 2033, 2035]].to_numpy(), axis=1) < 0).all())

fu_df = read('functional_unit_ledger')
check('fu_ledger_route1_40pct_exact', np.allclose(fu_df['route1_onsite_electricity_TWh_e'], 0.40 * fu_df['plant_gate_raw_biogas_TWh'], atol=1e-3))
check('fu_ledger_route2_K09408_exact', np.allclose(fu_df['route2_deliverable_biomethane_TWh'], 0.9408 * fu_df['plant_gate_raw_biogas_TWh'], atol=1e-2))
check('fu_ledger_route2_upgload_exact', np.allclose(fu_df['route2_upgrading_electricity_load_TWh_e'], 0.03 * fu_df['route2_deliverable_biomethane_TWh'], atol=1e-3))

# Verify statutory RED II Part D vs engineering inventory separation
red_df = read('red_ii_part_d_lca').set_index('feedstock_key')
close('red_ii_manure_etd_0_9', red_df.loc['manure', 'e_td_statutory_g_MJ'], 0.9, 1e-9)
close('red_ii_biowaste_etd_0_5', red_df.loc['biowaste_sludge', 'e_td_statutory_g_MJ'], 0.5, 1e-9)
close('red_ii_manure_esca_111_9', red_df.loc['manure', 'e_sca_statutory_g_MJ'], -111.9, 1e-9)
close('red_ii_residue_statutory_etd_zero', [red_df.loc['agri_residues', 'e_td_statutory_g_MJ'], red_df.loc['woody_biosng', 'e_td_statutory_g_MJ']], [0.0, 0.0], 1e-9)
check('red_ii_upstream_formula_exact', np.allclose(
    red_df['e_ec_statutory_g_MJ'] + red_df['e_td_statutory_g_MJ'] + red_df['e_sca_statutory_g_MJ'] + red_df['e_eng_td_g_MJ'] + red_df['e_eng_proc_ex_elec_leak_g_MJ'],
    red_df['net_upstream_g_per_MJ_CH4'], atol=1e-9
))

# 6. Verify P0-3 Unified 471.1-475.5 TWh_raw closures, P0-4 Fixed-Nuclear audit & P1-1 Flex-CHP!
sup_chk = read('superposition_vs_saturation_30country')
close('p0_3_superposition_2035_unified_475_48_TWh', sup_chk[sup_chk.year == 2035]['joint_continental_TWh'].mean(), RAW_2035, 0.05)

sv_chk = read('exp6_slow_vre_2035')
close('p0_3_slow_vre_2035_unified_475_48_TWh', sv_chk[sv_chk.tag == 'Central_SlowVRE_2035']['biomethane_TWh'].mean(), RAW_2035, 0.05)

ctrl_chk = read('controls_by_weather')
check('p0_3_controls_96_rows', len(ctrl_chk) == 96, len(ctrl_chk))
close('p0_3_controls_2035_unified_475_48_TWh', ctrl_chk[ctrl_chk.year == 2035]['biomethane_TWh'].mean(), RAW_2035, 0.05)

fn_aud = read('fixed_nuclear_sink_audit')
check('p0_4_fixed_nuclear_zero_response', len(fn_aud) == 4 and (fn_aud['resp_nuclear_fixed_pct'].abs() < 1e-9).all(), fn_aud[['year', 'resp_nuclear_main_pct', 'resp_nuclear_fixed_pct']].to_dict('records'))
check('p0_4_fixed_nuclear_delta_D_lt_1e12', (fn_aud['max_abs_delta_D'] < 1e-12).all(), fn_aud['max_abs_delta_D'].tolist())

flx_bw = read('flex_chp_by_weather')
flx_sum = read('flex_chp_summary')
check('p1_1_flex_chp_144_rows', len(flx_bw) == 144 and flx_bw['tag'].nunique() == 9, {'rows': len(flx_bw), 'tags': int(flx_bw['tag'].nunique())})
check('p1_1_flex_chp_mass_balance', (flx_bw['balance_residual_rel'].abs() < 1e-6).all())
flx35 = flx_sum[flx_sum.year == 2035].set_index('tag')
check('p1_1_flex_chp_monotone_fleet', flx35.loc['Fleet_Flex_2x_24h', 'D'] <= flx35.loc['Fleet_Flex_3x_48h', 'D'] <= flx35.loc['Fleet_Flex_4x_168h', 'D'])
check('p1_1_flex_chp_monotone_central', flx35.loc['Central_Flex_2x_24h', 'D'] <= flx35.loc['Central_Flex_3x_48h', 'D'] <= flx35.loc['Central_Flex_4x_168h', 'D'])
check('p1_1_flex_chp_grid_leads_all_2035', (flx35['grid_minus_flex_25'] > 0.05).all(), flx35['grid_minus_flex_25'].to_dict())

# Verify 30-country unified raw coverage & Ramp fossil TWh
c30 = read('country_30_summary')
check('country_30_120_rows', len(c30) == 120 and c30.country.nunique() == 30, {'rows': len(c30), 'n_ctry': int(c30.country.nunique())})
close('p0_3_country30_2035_sum_475_48_TWh', c30[c30.year == 2035]['plant_gate_raw_ad_TWh'].sum(), RAW_2035, 0.05)

rc_chk = read('rollout_cumulative_2028_2035')
rmp_grd_f = float(rc_chk[(rc_chk.portfolio_basis == 'Gradual_Transition_Ramp') & (rc_chk.strategy == 'Immediate_Grid_Injection')]['fossil_displaced_TWh'].iloc[0])
close('ramp_grid_fossil_displaced_2345_51_TWh', rmp_grd_f, 2345.508323, 0.05)

# 7. Independently recompute exact 2^3 mechanism Shapley & Mobius (n=8) and 2x2 scale-vs-mix Shapley & Mobius (n=36)
stored_sh = read('shapley_by_weather')
stored_mob = read('mobius_by_weather')
m23 = read('mechanism_2x3_by_weather')
check('mechanism_2x3_64_rows', len(m23) == 64 and m23.weather.nunique() == 8)
close('p0_3_factorial_unified_475_48_TWh', m23['biomethane_TWh'].mean(), RAW_2035, 0.05)
names3 = ['background_year', 'vre_year', 'price_year']
for w, g in m23.groupby('weather'):
    for metric in ['D', 'avoided_GWP100']:
        cells = {(int(r.background_year == 2035), int(r.vre_year == 2035), int(r.price_year == 2035)): float(getattr(r, metric)) for r in g.itertuples()}
        effs = np.zeros(3)
        perms = list(itertools.permutations(range(3)))
        for perm in perms:
            st = [0, 0, 0]
            for i in perm:
                b0 = cells[tuple(st)]
                st[i] = 1
                effs[i] += (cells[tuple(st)] - b0) / len(perms)
        tgt = stored_sh[(stored_sh.kind == 'mechanism') & (stored_sh.weather == w) & (stored_sh.metric == metric)].set_index('factor')
        close(f'mech_w{w}_{metric}_shapley', effs, tgt.loc[names3, 'effect'])
        close(f'mech_w{w}_{metric}_sum', effs.sum(), cells[(1, 1, 1)] - cells[(0, 0, 0)])
        its = stored_mob[(stored_mob.kind == 'mechanism') & (stored_mob.weather == w) & (stored_mob.metric == metric)]
        for row in its.itertuples():
            idxs = [names3.index(nm) for nm in row.factors.split('+')]
            val = 0.0
            for bits in itertools.product([0, 1], repeat=len(idxs)):
                st = [0, 0, 0]
                for i, b in zip(idxs, bits):
                    st[i] = b
                val += ((-1) ** (len(idxs) - sum(bits))) * cells[tuple(st)]
            close(f'mech_w{w}_{metric}_mob_{row.factors}', val, row.effect)

s22 = read('scale_2x2_by_weather')
check('scale_2x2_all_36_weathers', s22.groupby('pair').weather.nunique().min() == 36, s22.groupby('pair').weather.nunique().to_dict())
close('scale_2x2_common_R0_fleet_D11', s22[s22.pair == 'scale_FW_to_Fleet']['D_11_both'].mean(), 0.144306357, 1e-5)
sh_s22 = read('shapley_summary')
close('scale_FW_to_Fleet_70_7_mix', sh_s22[(sh_s22.kind == 'scale_FW_to_Fleet') & (sh_s22.metric == 'D') & (sh_s22.factor == 'mix')]['share_of_change_pct'].iloc[0], 70.66064, 1e-2)
close('scale_Fleet_to_Central_83_8_vol', sh_s22[(sh_s22.kind == 'scale_Fleet_to_Central') & (sh_s22.metric == 'D') & (sh_s22.factor == 'total')]['share_of_change_pct'].iloc[0], 83.84473, 1e-2)
for r in s22.itertuples():
    phi_mix_chk = 0.5 * ((r.D_10_mix_only - r.D_00) + (r.D_11_both - r.D_01_vol_only))
    phi_tot_chk = 0.5 * ((r.D_01_vol_only - r.D_00) + (r.D_11_both - r.D_10_mix_only))
    if abs(phi_mix_chk - r.phi_mix) > 1e-10 or abs(phi_tot_chk - r.phi_total) > 1e-10:
        check(f'scale2x2_{r.pair}_w{r.weather}', False)
check('scale_2x2_exact_shapley_identity', True)

# 8. Verify site52 operational benchmarks (Berlin Ruhleben & Pinerolo)
sy = read('site52/site_year')
close('Pinerolo_annual_D', [round(sy[(sy.site == 'Pinerolo') & (sy.year == 2028)].D.mean(), 3),
                            round(sy[(sy.site == 'Pinerolo') & (sy.year == 2035)].D.mean(), 3)], [0.660, 0.464], 1e-6)
close('Ruhleben_annual_D', [round(sy[(sy.site == 'Ruhleben') & (sy.year == 2028)].D.mean(), 3),
                            round(sy[(sy.site == 'Ruhleben') & (sy.year == 2035)].D.mean(), 3)], [0.557, 0.095], 1e-6)
ruh35 = read('site52/ruhleben_thresholds')
ruh35 = ruh35[ruh35.year == 2035]
check('Ruhleben_2035_738_of_768_positive', len(ruh35) == 768 and int((ruh35.grid_minus_chp_at_q1 > 0).sum()) == 738)

# 8b. Verify Dataset 57 external-review closure CSVs (digester heat, 46z gas-linked imports, LP economics, methane mass balance)
R57 = SD / 'review57'
imp57 = pd.read_csv(R57 / 'import_pricing_summary.csv')
imp36_l = imp57[(imp57.ensemble == 'all36') & (imp57.price == 'linked')].iloc[0]
check('v22_46z_linked_imports_33_of_36_warming', int(imp36_l.n) == 36 and int(imp36_l.n_warming) == 33, {'D': float(imp36_l.D), 'A': float(imp36_l.A)})
pe57 = pd.read_csv(R57 / 'power_economics_summary.csv')
pe35 = pe57[(pe57.portfolio == 'Central_gate') & (pe57.asset == 'new_engine') & (pe57.valuation == 'system_ex_ETS_ex_scarcity') & (pe57.year == 2035)].iloc[0]
close('v22_power_2035_lp_ex_scarcity_net_cost', float(pe35.net_cost), 60.564625, 1e-3)
close('v22_power_2035_full_lca_aac', float(pe35.cost_full_LCA), 304.682135, 0.1)
inc57 = pd.read_csv(R57 / 'incremental_route_choice_summary.csv')
sunk_s15 = float(inc57[(inc57.portfolio == 'Fleet') & (inc57.year == 2035) & (inc57.rural_fee_per_CH4 == 0) & (inc57.heat_mode == 'self15') & (inc57.asset == 'existing_sunk_engine')]['incremental_cost_per_t'].iloc[0])
check('v22_sunk_chp_switch_below_100_eur_t', 70.0 <= sunk_s15 <= 85.0, sunk_s15)
meth57 = pd.read_csv(R57 / 'methane_energy_balance_sensitivity.csv')
check('v22_methane_balance_1200_rows', len(meth57) == 1200, len(meth57))
fp46 = read('flat_vs_profile_46z')
check('v22_flat_vs_profile_32_rows', len(fp46) == 32, len(fp46))
check('v22_flat_vs_profile_near_invariant',
      float(fp46['diff_D_flat_minus_profile'].abs().max()) < 0.005 and float(fp46['diff_A_flat_minus_profile'].abs().max()) < 0.0011,
      {'max_dD': float(fp46['diff_D_flat_minus_profile'].abs().max()), 'max_dA': float(fp46['diff_A_flat_minus_profile'].abs().max())})

# 8c. Verify v24 realistic CHP external heat-recovery cumulative rollout sensitivity
chp_ht = read('rollout_chp_heat_sensitivity')
check('v24_chp_heat_sensitivity_21_rows', len(chp_ht) == 21, len(chp_ht))
def _chp_gain(pb, h_ext, cf):
    return float(chp_ht[(chp_ht.portfolio_basis == pb) & (np.isclose(chp_ht.h_external, h_ext)) & (chp_ht.heat_counterfactual == cf)]['grid_minus_chp_MtCO2e'].iloc[0])
close('v24_fleet_chp_h25_gain_130_6_Mt', _chp_gain('Existing_Biogas_Fleet', 0.25, 'gas_boiler_90pct'), 130.6, 0.1)
close('v24_fleet_chp_h40_gain_105_0_Mt', _chp_gain('Existing_Biogas_Fleet', 0.40, 'gas_boiler_90pct'), 105.0, 0.1)
close('v24_ramp_chp_h25_gain_308_5_Mt', _chp_gain('Gradual_Transition_Ramp', 0.25, 'gas_boiler_90pct'), 308.5, 0.1)
close('v24_ramp_chp_h40_gain_258_2_Mt', _chp_gain('Gradual_Transition_Ramp', 0.40, 'gas_boiler_90pct'), 258.2, 0.1)
close('v24_central_chp_h25_gain_458_9_Mt', _chp_gain('PanEurope_Central_AD', 0.25, 'gas_boiler_90pct'), 458.9, 0.1)
close('v24_central_chp_h40_gain_384_0_Mt', _chp_gain('PanEurope_Central_AD', 0.40, 'gas_boiler_90pct'), 384.0, 0.1)

# Add v26 COP-3 heat-pump rollout check & continental VOLL physical biogas-share audit
close('v26_fleet_chp_h40_hp_gain_154_6_Mt', _chp_gain('Existing_Biogas_Fleet', 0.40, 'electric_heat_pump_COP3'), 154.6, 0.1)
pe_c_all = pe57[(pe57.portfolio == 'Central_gate') & (pe57.asset == 'new_engine') & (pe57.valuation == 'system_ex_ETS_with_scarcity')]
sc_vals = pe_c_all['scarcity_value'].to_numpy(dtype=float)
biogas_share_pct = (sc_vals / 100000.0) / 0.40 * 100.0
check('v26_voll_scarcity_physical_share_below_0_5_pct', float(biogas_share_pct.max()) < 0.5, {'min_pct': round(float(biogas_share_pct.min()), 4), 'max_pct': round(float(biogas_share_pct.max()), 4)})

result = {
    'mode': 'cleanroom_repo',
    'version': '2.6.0',
    'passed': all(c['passed'] for c in checks),
    'checks': len(checks),
    'failed': [c for c in checks if not c['passed']],
    'details': checks,
}
(Q / 'v26_en_verification.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps({k: v for k, v in result.items() if k != 'details'}, ensure_ascii=False, indent=2))
sys.exit(0 if result['passed'] else 1)
