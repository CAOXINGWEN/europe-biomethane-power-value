"""Update 2033 Zero-Crossing Triage (8 weather years) for unified V56 16-country positive set (BG flips to -2.3e-5 in 2033)
and refresh `rollout_annual_2028_2035.csv`, `rollout_cumulative_2028_2035.csv`, `rollout_error_decomposition.csv` & `source_manifest.json`."""
from __future__ import annotations
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys, os, time, json, gc, hashlib
import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
V39 = ROOT / 'dataset_one/53_pan_europe_biomethane_v39'
V41 = ROOT / 'dataset_one/55_pan_europe_closure_v41'
V20_SD = ROOT / 'manuscript/revision_v20_en/source_data'
OUT = HERE / 'results'
sys.path.insert(0, str(V39 / 'scripts'))
sys.path.insert(0, str(V41 / 'scripts'))
sys.path.insert(0, str(ROOT / 'dataset_one/39_public_validation_system_comparison_v27/validation/solver_vendor'))

from common39 import YEARS, REP_WEATHERS, COUNTRIES, now, dump
import lp_core39
import accounting39 as acc
import run_v39_suite as r39
import run_v41_closure as r41

K_RAW = 0.98 * 0.96
GAS_EF100 = float(acc.EF['GWP100']['gas'])
LEAK_25 = 0.025 * 0.072 * 27.0


def run_one_2033(weather: int):
    for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[k] = '1'
    out_p = OUT / f'triage2033_v20_WS{weather:02d}.json'
    if out_p.exists():
        return json.loads(out_p.read_text())['records']
    t0 = time.time()
    year = 2033
    d = r39.load_merged_input(year, weather)
    shape = r39.hourly_shape_for_zones(d['zones'], weather)
    anc = r39.get_or_solve_anchors(d, year, weather, flex=True, gas_cut=0.30, use_cache=True)

    c30 = pd.read_csv(V20_SD / 'country_30_summary.csv')
    pos_ctrys = set(c30[(c30.year == year) & (c30.net_site_GWP100_25 > 0.0)]['country'].tolist())
    assert len(pos_ctrys) == 16 and 'BG' not in pos_ctrys

    cmaps = r41.build_raw_country_maps(year)
    w_rmp = (year - 2028) / 7.0
    fl_c, ce_c, ce35_c = cmaps['Fleet'], cmaps['Central'], cmaps['Central_2035']
    rmp_c = {c: fl_c[c] + w_rmp * (ce35_c[c] - fl_c[c]) for c in COUNTRIES}
    new_rmp_c = {c: rmp_c[c] - fl_c[c] for c in COUNTRIES}

    q_fleet = r39.country_twh_to_zone_mw(fl_c, year)
    q_cent = r39.country_twh_to_zone_mw(ce_c, year)
    q_rmp_tot = r39.country_twh_to_zone_mw(rmp_c, year)

    q_fl_neg = r39.country_twh_to_zone_mw({c: (0.0 if c in pos_ctrys else fl_c[c]) for c in COUNTRIES}, year)
    q_fl_pos = r39.country_twh_to_zone_mw({c: (fl_c[c] if c in pos_ctrys else 0.0) for c in COUNTRIES}, year)
    q_rmp_pos_new = r39.country_twh_to_zone_mw({c: (new_rmp_c[c] if c in pos_ctrys else 0.0) for c in COUNTRIES}, year)
    q_rmp_neg_tot = r39.country_twh_to_zone_mw({c: (0.0 if c in pos_ctrys else rmp_c[c]) for c in COUNTRIES}, year)
    q_rmp_pos_tot = r39.country_twh_to_zone_mw({c: (rmp_c[c] if c in pos_ctrys else 0.0) for c in COUNTRIES}, year)
    q_ce_pos = r39.country_twh_to_zone_mw({c: (ce_c[c] if c in pos_ctrys else 0.0) for c in COUNTRIES}, year)
    q_ce_neg = r39.country_twh_to_zone_mw({c: (0.0 if c in pos_ctrys else ce_c[c]) for c in COUNTRIES}, year)

    pms = {'Fleet_ZeroCrossing_Triage': [], 'Ramp_ZeroCrossing_Triage': [], 'Central_ZeroCrossing_Triage': []}
    for m_idx, (s, e) in enumerate(lp_core39.MONTH_BOUNDS):
        shm = shape[s:e]
        dm = lp_core39.slice_month_data(d, s, e, anc[m_idx], anc[m_idx + 1])
        eng = lp_core39.WarmDispatchEngine(dm, year, flex=True, gas_cut=0.30, threads=1)
        r_0, _ = eng.solve_r0(include_dual=False)
        r_ret = r41.solve_custom_delta_on_engine(eng, -0.40 * (shm * q_fleet[None, :]), r_0)
        B_fl_m = float((shm * q_fleet[None, :]).sum())
        B_rmp_m = float((shm * q_rmp_tot[None, :]).sum())
        B_ce_m = float((shm * q_cent[None, :]).sum())

        u_tr_fl = r41.solve_custom_delta_on_engine(eng, shm * (-(0.40 + 0.03 * K_RAW) * q_fl_neg)[None, :], r_0)
        pms['Fleet_ZeroCrossing_Triage'].append(acc.pair_metrics(u_tr_fl, r_ret, B_MWh=B_fl_m))

        u_tr_rmp = r41.solve_custom_delta_on_engine(eng, shm * (0.40 * q_rmp_pos_new - 0.40 * q_fl_neg - (0.03 * K_RAW) * q_rmp_neg_tot)[None, :], r_0)
        pms['Ramp_ZeroCrossing_Triage'].append(acc.pair_metrics(u_tr_rmp, r_ret, B_MWh=B_rmp_m))

        u_tr_ce = r41.solve_custom_delta_on_engine(eng, shm * (0.40 * q_ce_pos - (0.03 * K_RAW) * q_ce_neg)[None, :], r_0)
        pms['Central_ZeroCrossing_Triage'].append(acc.pair_metrics(u_tr_ce, r_0, B_MWh=B_ce_m))
        del eng, dm, r_0, r_ret
        gc.collect()

    def _pack(st, pm_list, grid_raw, pwr_raw):
        pt = lp_core39.sum_pair_metrics(pm_list)
        pf = float(pt['fossil_fuel_displaced_MWh']) / 1e6
        pc = float(pt['avoided_GWP100_t']) / 1e6
        tot = grid_raw + pwr_raw
        deliv = grid_raw * K_RAW
        return dict(
            state=st, year=2033, weather=int(weather),
            total_raw_TWh=tot, power_raw_TWh=pwr_raw, grid_raw_TWh=grid_raw, grid_deliverable_TWh=deliv,
            power_sector_fossil_saved_TWh=pf, power_sector_co2_saved_Mt=pc,
            total_fossil_displaced_TWh=deliv + pf,
            total_net_abatement_MtCO2e=deliv * GAS_EF100 + pc - tot * LEAK_25,
        )

    recs = [
        _pack('Fleet_ZeroCrossing_Triage', pms['Fleet_ZeroCrossing_Triage'], float(q_fl_neg.sum() * 8760 / 1e6), float(q_fl_pos.sum() * 8760 / 1e6)),
        _pack('Ramp_ZeroCrossing_Triage', pms['Ramp_ZeroCrossing_Triage'], float(q_rmp_neg_tot.sum() * 8760 / 1e6), float(q_rmp_pos_tot.sum() * 8760 / 1e6)),
        _pack('Central_ZeroCrossing_Triage', pms['Central_ZeroCrossing_Triage'], float(q_ce_neg.sum() * 8760 / 1e6), float(q_ce_pos.sum() * 8760 / 1e6)),
    ]
    dump(out_p, dict(utc=now(), weather=int(weather), elapsed_s=time.time() - t0, records=recs))
    print(f'  [Triage2033] WS{weather:02d} done in {time.time()-t0:.1f}s', flush=True)
    return recs


def main():
    print('[Triage2033] Running 8 stratified weather years for 16-country 2033 Triage...', flush=True)
    new_recs = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for recs in ex.map(run_one_2033, REP_WEATHERS):
            new_recs.extend(recs)

    # Merge updated 2033 triage into V41 joint_rollout_by_weather and re-synthesize rollout CSVs cleanly!
    jc = pd.read_csv(V41 / 'report/v41_joint_coupled_by_weather.csv')
    upd = pd.DataFrame(new_recs)
    mask_rep = (jc.year == 2033) & (jc.state.isin(upd.state.unique()))
    jc_new = pd.concat([jc[~mask_rep], upd], ignore_index=True)
    jc_new.to_csv(HERE / 'report/joint_rollout_by_weather_v20.csv', index=False)
    jc_mean8 = jc_new.groupby(['state', 'year']).mean(numeric_only=True)

    df_port = pd.read_csv(V20_SD / 'portfolios_by_weather.csv')
    fl_36 = df_port[df_port.tag == 'Fleet'].groupby('year').mean(numeric_only=True)
    ce_36 = df_port[df_port.tag == 'Central'].groupby('year').mean(numeric_only=True)
    df_c30 = pd.read_csv(V20_SD / 'country_30_summary.csv')
    all_yrs = list(range(2028, 2036))

    ctry_ns = {}
    for c, g in df_c30.groupby('country'):
        g = g.sort_values('year')
        ctry_ns[c] = {y: float(np.interp(y, g['year'], g['net_site_GWP100_25'])) for y in all_yrs}

    def build_series(mode):
        rows_a = []
        for basis, pfx in [('Existing_Biogas_Fleet', 'Fleet'), ('Gradual_Transition_Ramp', 'Ramp'), ('PanEurope_Central_AD', 'Central')]:
            ty = {}
            for yr in YEARS:
                r_p8 = jc_mean8.loc[(f'{pfx}_LockIn_Power', yr)]
                r_g8 = jc_mean8.loc[(f'{pfx}_Immediate_Grid', yr)]
                r_t8 = jc_mean8.loc[(f'{pfx}_ZeroCrossing_Triage', yr)]
                B_raw = float(r_p8['total_raw_TWh'])
                B_deliv = B_raw * K_RAW
                if mode == 'direct_8w':
                    p_disp, p_ab = float(r_p8['total_fossil_displaced_TWh']), float(r_p8['total_net_abatement_MtCO2e'])
                    g_disp, g_ab = float(r_g8['total_fossil_displaced_TWh']), float(r_g8['total_net_abatement_MtCO2e'])
                    t_disp, t_ab = float(r_t8['total_fossil_displaced_TWh']), float(r_t8['total_net_abatement_MtCO2e'])
                else:
                    fl_p_disp36 = float(fl_36.loc[yr, 'fossil_displaced_TWh'])
                    fl_p_ab36 = float(fl_36.loc[yr, 'biomethane_TWh'] * fl_36.loc[yr, 'net_site_GWP100_25'])
                    fl_g_ab36 = float(fl_36.loc[yr, 'biomethane_TWh'] * fl_36.loc[yr, 'net_grid_GWP100_25'])
                    fl_g_disp36 = float(fl_36.loc[yr, 'deliverable_biomethane_TWh']) - float(
                        df_port[(df_port.tag == 'Fleet') & (df_port.year == yr)]['coupled_upg_fossil_per_MWh_raw'].mean() * fl_36.loc[yr, 'biomethane_TWh']
                    )
                    ce_p_disp36 = float(ce_36.loc[yr, 'fossil_displaced_TWh'])
                    ce_p_ab36 = float(ce_36.loc[yr, 'biomethane_TWh'] * ce_36.loc[yr, 'net_site_GWP100_25'])
                    ce_g_ab36 = float(ce_36.loc[yr, 'biomethane_TWh'] * ce_36.loc[yr, 'net_grid_GWP100_25'])
                    ce_g_disp36 = float(ce_36.loc[yr, 'deliverable_biomethane_TWh']) - float(
                        df_port[(df_port.tag == 'Central') & (df_port.year == yr)]['coupled_upg_fossil_per_MWh_raw'].mean() * ce_36.loc[yr, 'biomethane_TWh']
                    )
                    fl_8p, ce_8p = jc_mean8.loc[('Fleet_LockIn_Power', yr)], jc_mean8.loc[('Central_LockIn_Power', yr)]
                    fl_8g, ce_8g = jc_mean8.loc[('Fleet_Immediate_Grid', yr)], jc_mean8.loc[('Central_Immediate_Grid', yr)]
                    fl_p_co2_36 = fl_p_ab36 + float(fl_36.loc[yr, 'biomethane_TWh']) * LEAK_25
                    ce_p_co2_36 = ce_p_ab36 + float(ce_36.loc[yr, 'biomethane_TWh']) * LEAK_25
                    w_r = (yr - 2028) / 7.0
                    rat_f = (1.0 - w_r) * (fl_p_disp36 / float(fl_8p['power_sector_fossil_saved_TWh'])) + w_r * (ce_p_disp36 / float(ce_8p['power_sector_fossil_saved_TWh']))
                    rat_c = (1.0 - w_r) * (fl_p_co2_36 / float(fl_8p['power_sector_co2_saved_Mt'])) + w_r * (ce_p_co2_36 / float(ce_8p['power_sector_co2_saved_Mt']))
                    if basis == 'Existing_Biogas_Fleet':
                        p_disp, p_ab, g_disp, g_ab = fl_p_disp36, fl_p_ab36, fl_g_disp36, fl_g_ab36
                        rf_t = fl_p_disp36 / float(fl_8p['power_sector_fossil_saved_TWh'])
                        rc_t = fl_p_co2_36 / float(fl_8p['power_sector_co2_saved_Mt'])
                        t_disp = float(r_t8['grid_deliverable_TWh']) + float(r_t8['power_sector_fossil_saved_TWh']) * rf_t
                        t_ab = float(r_t8['grid_deliverable_TWh']) * GAS_EF100 + float(r_t8['power_sector_co2_saved_Mt']) * rc_t - B_raw * LEAK_25
                    elif basis == 'PanEurope_Central_AD':
                        p_disp, p_ab, g_disp, g_ab = ce_p_disp36, ce_p_ab36, ce_g_disp36, ce_g_ab36
                        rf_t = ce_p_disp36 / float(ce_8p['power_sector_fossil_saved_TWh'])
                        rc_t = ce_p_co2_36 / float(ce_8p['power_sector_co2_saved_Mt'])
                        t_disp = float(r_t8['grid_deliverable_TWh']) + float(r_t8['power_sector_fossil_saved_TWh']) * rf_t
                        t_ab = float(r_t8['grid_deliverable_TWh']) * GAS_EF100 + float(r_t8['power_sector_co2_saved_Mt']) * rc_t - B_raw * LEAK_25
                    else:
                        p_disp = float(r_p8['power_sector_fossil_saved_TWh']) * rat_f
                        p_ab = float(r_p8['power_sector_co2_saved_Mt']) * rat_c - B_raw * LEAK_25
                        rat_gf = (1.0 - w_r) * ((fl_g_disp36 - float(fl_8g['grid_deliverable_TWh'])) / min(float(fl_8g['power_sector_fossil_saved_TWh']), -1e-9)) + \
                                 w_r * ((ce_g_disp36 - float(ce_8g['grid_deliverable_TWh'])) / min(float(ce_8g['power_sector_fossil_saved_TWh']), -1e-9))
                        rat_gc = (1.0 - w_r) * ((fl_g_ab36 + float(fl_36.loc[yr, 'biomethane_TWh']) * LEAK_25 - float(fl_8g['grid_deliverable_TWh']) * GAS_EF100) / min(float(fl_8g['power_sector_co2_saved_Mt']), -1e-9)) + \
                                 w_r * ((ce_g_ab36 + float(ce_36.loc[yr, 'biomethane_TWh']) * LEAK_25 - float(ce_8g['grid_deliverable_TWh']) * GAS_EF100) / min(float(ce_8g['power_sector_co2_saved_Mt']), -1e-9))
                        g_disp = B_deliv + float(r_g8['power_sector_fossil_saved_TWh']) * rat_gf
                        g_ab = B_deliv * GAS_EF100 + float(r_g8['power_sector_co2_saved_Mt']) * rat_gc - B_raw * LEAK_25
                        t_disp = float(r_t8['grid_deliverable_TWh']) + float(r_t8['power_sector_fossil_saved_TWh']) * rat_f
                        t_ab = float(r_t8['grid_deliverable_TWh']) * GAS_EF100 + float(r_t8['power_sector_co2_saved_Mt']) * rat_c - B_raw * LEAK_25
                ty[yr] = dict(B_raw=B_raw, B_deliv=B_deliv, p_disp=p_disp, p_ab=p_ab, g_disp=g_disp, g_ab=g_ab, t_disp=t_disp, t_ab=t_ab)

            for y in all_yrs:
                Br = float(np.interp(y, YEARS, [ty[yr]['B_raw'] for yr in YEARS]))
                Bd = float(np.interp(y, YEARS, [ty[yr]['B_deliv'] for yr in YEARS]))
                pd_v = float(np.interp(y, YEARS, [ty[yr]['p_disp'] for yr in YEARS]))
                pa_v = float(np.interp(y, YEARS, [ty[yr]['p_ab'] for yr in YEARS]))
                gd_v = float(np.interp(y, YEARS, [ty[yr]['g_disp'] for yr in YEARS]))
                ga_v = float(np.interp(y, YEARS, [ty[yr]['g_ab'] for yr in YEARS]))
                td_v = float(np.interp(y, YEARS, [ty[yr]['t_disp'] for yr in YEARS]))
                ta_v = float(np.interp(y, YEARS, [ty[yr]['t_ab'] for yr in YEARS]))
                n_act = sum(1 for c in ctry_ns if ctry_ns[c][y] > 0.0 and (
                    (df_c30[(df_c30.country == c) & (df_c30.year == 2035)]['fleet_fuel_TWh'].iloc[0] > 0.01) if basis == 'Existing_Biogas_Fleet' else True
                ))
                for strat, dv, av, ac in [
                    ('Lock_in_Power', pd_v, pa_v, 28 if basis == 'Existing_Biogas_Fleet' else 30),
                    ('Switch_2033', pd_v if y < 2033 else gd_v, pa_v if y < 2033 else ga_v, (28 if basis == 'Existing_Biogas_Fleet' else 30) if y < 2033 else 0),
                    ('Zero_Crossing_Triage', td_v, ta_v, n_act),
                    ('Immediate_Grid_Injection', gd_v, ga_v, 0),
                ]:
                    rows_a.append(dict(
                        portfolio_basis=basis, strategy=strat, year=int(y),
                        total_fuel_TWh=Br, deliverable_biomethane_TWh=Bd,
                        fossil_displaced_TWh=dv, net_abatement_MtCO2e=av, active_power_countries=ac,
                    ))
        return pd.DataFrame(rows_a)

    df_ann = build_series('calibrated_36w')
    df_ann_8w = build_series('direct_8w')
    df_ann.to_csv(V20_SD / 'rollout_annual_2028_2035.csv', index=False)
    df_cum = df_ann.groupby(['portfolio_basis', 'strategy'])[['total_fuel_TWh', 'deliverable_biomethane_TWh', 'fossil_displaced_TWh', 'net_abatement_MtCO2e']].sum().reset_index()
    df_cum_8w = df_ann_8w.groupby(['portfolio_basis', 'strategy'])[['total_fuel_TWh', 'deliverable_biomethane_TWh', 'fossil_displaced_TWh', 'net_abatement_MtCO2e']].sum().reset_index()
    df_cum.to_csv(V20_SD / 'rollout_cumulative_2028_2035.csv', index=False)
    df_cum_8w.to_csv(V20_SD / 'rollout_cumulative_direct8w_2028_2035.csv', index=False)

    old_rd = pd.read_csv(V20_SD / 'rollout_error_decomposition.csv').set_index('portfolio_basis')
    decomp_rows = []
    for basis in ['Existing_Biogas_Fleet', 'Gradual_Transition_Ramp', 'PanEurope_Central_AD']:
        s36 = df_cum[df_cum.portfolio_basis == basis].set_index('strategy')
        s08 = df_cum_8w[df_cum_8w.portfolio_basis == basis].set_index('strategy')
        decomp_rows.append(dict(
            portfolio_basis=basis,
            cumulative_raw_fuel_TWh=float(s36.loc['Lock_in_Power', 'total_fuel_TWh']),
            cumulative_deliverable_CH4_TWh=float(s36.loc['Lock_in_Power', 'deliverable_biomethane_TWh']),
            additive_superposition_gain_Mt=float(old_rd.loc[basis, 'additive_superposition_gain_Mt']),
            direct_8w_power_Mt=float(s08.loc['Lock_in_Power', 'net_abatement_MtCO2e']),
            direct_8w_triage_Mt=float(s08.loc['Zero_Crossing_Triage', 'net_abatement_MtCO2e']),
            direct_8w_grid_Mt=float(s08.loc['Immediate_Grid_Injection', 'net_abatement_MtCO2e']),
            direct_8w_gain_over_power_Mt=float(s08.loc['Immediate_Grid_Injection', 'net_abatement_MtCO2e'] - s08.loc['Lock_in_Power', 'net_abatement_MtCO2e']),
            calibrated_36w_power_Mt=float(s36.loc['Lock_in_Power', 'net_abatement_MtCO2e']),
            calibrated_36w_triage_Mt=float(s36.loc['Zero_Crossing_Triage', 'net_abatement_MtCO2e']),
            calibrated_36w_grid_Mt=float(s36.loc['Immediate_Grid_Injection', 'net_abatement_MtCO2e']),
            calibrated_36w_gain_over_power_Mt=float(s36.loc['Immediate_Grid_Injection', 'net_abatement_MtCO2e'] - s36.loc['Lock_in_Power', 'net_abatement_MtCO2e']),
            calibrated_36w_gain_over_triage_Mt=float(s36.loc['Immediate_Grid_Injection', 'net_abatement_MtCO2e'] - s36.loc['Zero_Crossing_Triage', 'net_abatement_MtCO2e']),
            zero_overlap_addition_gain_Mt=float(old_rd.loc[basis, 'zero_overlap_addition_gain_Mt']),
        ))
    df_rd = pd.DataFrame(decomp_rows)
    df_rd.to_csv(V20_SD / 'rollout_error_decomposition.csv', index=False)

    # Refresh SHA-256 source_manifest.json
    manifest = {}
    for p in sorted(V20_SD.rglob('*')):
        if p.is_file() and p.name != 'source_manifest.json':
            rel = str(p.relative_to(V20_SD))
            manifest[rel] = {'sha256': hashlib.sha256(p.read_bytes()).hexdigest(), 'bytes': p.stat().st_size}
    (V20_SD / 'source_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    print('[Triage2033 COMPLETE] Updated 2033 Triage (16 active countries) & refreshed manifest!')
    print(df_rd[['portfolio_basis', 'calibrated_36w_power_Mt', 'calibrated_36w_triage_Mt', 'calibrated_36w_grid_Mt', 'calibrated_36w_gain_over_power_Mt', 'calibrated_36w_gain_over_triage_Mt']].to_string(index=False))


if __name__ == '__main__':
    main()
