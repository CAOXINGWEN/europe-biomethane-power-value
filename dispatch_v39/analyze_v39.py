"""Synthesize all V39 Pan-European LP outputs into publication-ready CSV tables, exact Shapley/Mobius decompositions,
multi-feedstock RED II/III LCA tables, and 30-country transition rollout benchmarks.
"""
from __future__ import annotations
from pathlib import Path
import sys, json, math, itertools
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / '49_use_value_v36/scripts'))

import numpy as np
import pandas as pd
from common39 import (
    HERE, V36, YEARS, WEATHERS, REP_WEATHERS, COUNTRIES, COUNTRY_NAMES,
    EU27_COUNTRIES, EU28_COUNTRIES, LEGACY15_COUNTRIES, now, sha, dump
)
import accounting39 as acc
import nonpower

P36 = acc.P36
RHO = P36['methane_mass_t_per_MWh']           # 0.072 t CH4 / MWh
GWP100_BIO = P36['GWP100']['bio_CH4']         # 27.0
GWP20_BIO = P36['GWP20']['bio_CH4']           # 79.7
GAS_EF100 = acc.EF['GWP100']['gas']           # ~0.24302 t CO2e / MWh
GAS_EF20 = acc.EF['GWP20']['gas']
ETA_TH = 0.488
ETA_BOILER = 0.90
HEAT_CREDIT_MAX = GAS_EF100 * ETA_TH / ETA_BOILER


def exact_shapley(values: dict[tuple[int, ...], float], n: int) -> np.ndarray:
    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        for bits in itertools.product([0, 1], repeat=n):
            if bits[i]:
                continue
            k = sum(bits)
            oth = list(bits); oth[i] = 1
            out[i] += math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n) * (values[tuple(oth)] - values[bits])
    return out


def mobius_interactions(values: dict[tuple[int, ...], float], factor_names: list[str]) -> list[dict]:
    n = len(factor_names)
    rows = []
    for subset in itertools.product([0, 1], repeat=n):
        if sum(subset) < 2:
            continue
        members = [b for b in values if all(x <= y for x, y in zip(b, subset))]
        val = sum(((-1) ** (sum(subset) - sum(b))) * values[b] for b in members)
        rows.append(dict(factors='+'.join(k for k, b in zip(factor_names, subset) if b), order=int(sum(subset)), effect=float(val)))
    return rows


def main():
    res_dir = HERE / 'results'
    rep_dir = HERE / 'report'
    qa_dir = HERE / 'qa'
    rep_dir.mkdir(parents=True, exist_ok=True)
    qa_dir.mkdir(parents=True, exist_ok=True)

    # Known-answer test for exact Shapley
    syn = {b: 2 * b[0] + 3 * b[1] + 4 * b[0] * b[1] for b in itertools.product([0, 1], repeat=2)}
    assert np.allclose(exact_shapley(syn, 2), [4.0, 5.0])

    # 1. Load all 144 Phase-1 core files
    r0_rows = []
    u1_rows = []
    for y in YEARS:
        for w in WEATHERS:
            j = json.loads((res_dir / f'core_{y}_WS{w:02d}.json').read_text())
            r0_rows.append(j['r0'])
            u1_rows.extend(j['u1_records'])

    # Load all Phase-2A country shards
    country_map_2035 = {}   # (country, weather) -> dict of destination fossil displaced MWh
    for p in sorted(res_dir.glob('ctry_*.json')):
        j = json.loads(p.read_text())
        for rec in j['u1_records']:
            cmap = rec.pop('country_fossil_displaced_MWh', None)
            if cmap is not None and rec.get('family') == 'country':
                country_map_2035[(rec['country'], rec['weather'])] = cmap
            u1_rows.append(rec)

    # Load all Phase-2B scale & feedstock & 2x2 shards
    for p in sorted(res_dir.glob('sc_*.json')):
        j = json.loads(p.read_text())
        u1_rows.extend(j['u1_records'])

    # Load all Phase-2C factorial & control files
    fact_rows = []
    for p in sorted(res_dir.glob('fact_*.json')):
        fact_rows.append(json.loads(p.read_text())['record'])
    ctrl_rows = []
    for p in sorted(res_dir.glob('ctrl_*.json')):
        ctrl_rows.append(json.loads(p.read_text())['record'])

    df_r0 = pd.DataFrame(r0_rows)
    df_u1 = pd.DataFrame(u1_rows)
    df_fact = pd.DataFrame(fact_rows)
    df_ctrl = pd.DataFrame(ctrl_rows)

    max_resid = float(pd.concat([df_u1['balance_residual_rel'], df_fact['balance_residual_rel'], df_ctrl['balance_residual_rel']]).abs().max())
    assert max_resid < 1e-6, f'Energy balance closure residual exceeded 1e-6: {max_resid}'

    # =========================================================================
    # A. Portfolio Trajectories, Pathways, Multi-Feedstock LCA, & Break-Even Cliffs
    # =========================================================================
    df_port = df_u1[df_u1['family'] == 'portfolio'].copy()
    # Attach pathway net abatement (energy-stage at 2.5% slip + full-LCA with RED II/III upstream)
    lca_meta = json.loads((HERE / 'inputs/feedstock_lca_parameters_v39.json').read_text())
    res_pan = pd.read_csv(HERE / 'inputs/resource_v39_pan_europe.csv')
    # Portfolio-weighted upstream non-leakage intensity (t CO2e/MWh) for Central in each year
    up_central_yr = {}
    for y in YEARS:
        sy = res_pan[(res_pan.scenario == 'Central') & (res_pan.year == y)]
        up_central_yr[y] = float((sy.sustainable_ad_TWh * sy.upstream_net_ex_leakage_tCO2_per_MWh).sum() / sy.sustainable_ad_TWh.sum())

    leak_25_100 = 0.025 * RHO * GWP100_BIO
    leak_25_20 = 0.025 * RHO * GWP20_BIO
    df_port['net_site_GWP100_25'] = df_port['avoided_GWP100'] - leak_25_100
    df_port['net_site_GWP20_25'] = df_port['avoided_GWP20'] - leak_25_20
    df_port['net_grid_GWP100_25'] = GAS_EF100 - 0.03 * df_port['MEF'] - leak_25_100
    df_port['net_grid_GWP20_25'] = GAS_EF20 - 0.03 * df_port['MEF'] - leak_25_20
    df_port['grid_minus_site_GWP100'] = df_port['net_grid_GWP100_25'] - df_port['net_site_GWP100_25']
    df_port['lambda_zero_GWP100'] = df_port['avoided_GWP100'] / (RHO * GWP100_BIO)
    df_port['lambda_zero_GWP20'] = df_port['avoided_GWP20'] / (RHO * GWP20_BIO)
    df_port['lambda_zero_grid_GWP100'] = (GAS_EF100 - 0.03 * df_port['MEF']) / (RHO * GWP100_BIO)
    df_port['h_zero'] = np.maximum(0.0, -df_port['net_site_GWP100_25'] / HEAT_CREDIT_MAX)
    df_port['h_match_grid'] = (df_port['net_grid_GWP100_25'] - df_port['net_site_GWP100_25']) / HEAT_CREDIT_MAX
    df_port['fossil_displaced_TWh'] = df_port['biomethane_TWh'] * df_port['D']
    df_port['unrealized_displacement_TWh'] = df_port['biomethane_TWh'] * (1.0 - df_port['D'])
    df_port['annual_opp_cost_MtCO2e'] = df_port['biomethane_TWh'] * df_port['grid_minus_site_GWP100']
    df_port.to_csv(rep_dir / 'portfolios_by_weather.csv', index=False)

    # Summary by (tag, year)
    port_sum_rows = []
    rng = np.random.default_rng(20261128)
    boots_36 = rng.integers(0, 36, size=(2000, 36))
    for (tag, y), grp in df_port.groupby(['tag', 'year']):
        grp = grp.sort_values('weather')
        d_vals = grp['D'].to_numpy()
        nw_g = len(d_vals)
        b_idx = boots_36 if nw_g == 36 else rng.integers(0, nw_g, size=(2000, nw_g))
        d_ci = np.quantile(d_vals[b_idx].mean(axis=1), [0.025, 0.975])
        ns_vals = grp['net_site_GWP100_25'].to_numpy()
        mef_mean = float(grp['MEF'].mean())
        cng_d = nonpower.calculate('U5_CNG_diesel', mef_mean, 'central', 0.025, 'GWP100', P36)['net_abatement_t_per_MWh']
        lng_d = nonpower.calculate('U5_LNG_diesel', mef_mean, 'central', 0.025, 'GWP100', P36)['net_abatement_t_per_MWh']
        cng_g = nonpower.calculate('U5_CNG_fossil_CNG', mef_mean, 'central', 0.025, 'GWP100', P36)['net_abatement_t_per_MWh']
        port_sum_rows.append(dict(
            tag=tag, year=int(y), n_weathers=len(grp),
            biomethane_TWh=float(grp['biomethane_TWh'].mean()),
            D_mean=float(d_vals.mean()), D_ci025=float(d_ci[0]), D_ci975=float(d_ci[1]),
            D_min=float(d_vals.min()), D_q25=float(np.quantile(d_vals, 0.25)), D_median=float(np.median(d_vals)), D_q75=float(np.quantile(d_vals, 0.75)), D_max=float(d_vals.max()),
            fossil_displaced_TWh_mean=float(grp['fossil_displaced_TWh'].mean()),
            fossil_displaced_TWh_min=float(grp['fossil_displaced_TWh'].min()),
            fossil_displaced_TWh_max=float(grp['fossil_displaced_TWh'].max()),
            unrealized_displacement_TWh_mean=float(grp['unrealized_displacement_TWh'].mean()),
            avoided_GWP100_mean=float(grp['avoided_GWP100'].mean()),
            s_f_mean=float(grp['s_f'].mean()),
            intensity_I_mean=float(grp['intensity_I'].mean()),
            MEF_mean=mef_mean,
            delta_gas_mean=float(grp['delta_gas_per_MWh'].mean()),
            delta_lignite_mean=float(grp['delta_lignite_per_MWh'].mean()),
            delta_hard_coal_mean=float(grp['delta_hard_coal_per_MWh'].mean()),
            delta_oil_shale_mean=float(grp['delta_oil_shale_per_MWh'].mean()),
            net_site_GWP100_mean=float(ns_vals.mean()),
            net_site_GWP100_min=float(ns_vals.min()),
            net_site_GWP100_max=float(ns_vals.max()),
            weathers_below_zero_25=int((ns_vals < 0).sum()),
            net_grid_GWP100_mean=float(grp['net_grid_GWP100_25'].mean()),
            net_CNG_diesel_GWP100_mean=float(cng_d),
            net_LNG_diesel_GWP100_mean=float(lng_d),
            net_CNG_gas_GWP100_mean=float(cng_g),
            grid_minus_site_GWP100_mean=float(grp['grid_minus_site_GWP100'].mean()),
            annual_opp_cost_MtCO2e_mean=float(grp['annual_opp_cost_MtCO2e'].mean()),
            lambda_zero_GWP100_mean=float(grp['avoided_GWP100'].mean() / (RHO * GWP100_BIO)),
            lambda_zero_GWP100_min=float(grp['lambda_zero_GWP100'].min()),
            lambda_zero_GWP100_max=float(grp['lambda_zero_GWP100'].max()),
            lambda_zero_GWP20_mean=float(grp['avoided_GWP20'].mean() / (RHO * GWP20_BIO)),
            lambda_zero_GWP20_min=float(grp['lambda_zero_GWP20'].min()),
            lambda_zero_GWP20_max=float(grp['lambda_zero_GWP20'].max()),
            lambda_zero_grid_GWP100_mean=float(grp['lambda_zero_grid_GWP100'].mean()),
            h_zero_mean_flows=float(max(0.0, -grp['net_site_GWP100_25'].mean() / HEAT_CREDIT_MAX)),
            h_match_grid_mean_flows=float(grp['grid_minus_site_GWP100'].mean() / HEAT_CREDIT_MAX),
            resp_gas=float(grp['resp_gas'].mean()),
            resp_coal_oil=float(grp['resp_coal_oil'].mean()),
            resp_nuclear=float(grp['resp_nuclear'].mean()),
            resp_biofuel=float(grp['resp_biofuel'].mean()),
            resp_imports=float(grp['resp_imports'].mean()),
            resp_curtailment=float(grp['resp_curtailment'].mean()),
            resp_electrolysis=float(grp['resp_electrolysis'].mean()),
            resp_p2h=float(grp['resp_p2h'].mean()),
            resp_h2_power=float(grp['resp_h2_power'].mean()),
            resp_storage_dsr=float(grp['resp_storage_dsr'].mean()),
            extra_H2_MWh_per_MWh=float(grp['extra_H2_MWh_per_MWh'].mean()),
            avoided_import_MWhe_per_MWh=float(grp['avoided_import_MWhe_per_MWh'].mean()),
            extra_P2H_MWhe_per_MWh=float(grp['extra_P2H_MWhe_per_MWh'].mean()),
        ))
    df_port_sum = pd.DataFrame(port_sum_rows)
    df_port_sum.to_csv(rep_dir / 'portfolio_trajectory_summary.csv', index=False)

    # Paired interval changes on Central across 36 weather years
    cent_piv = df_port[df_port.tag == 'Central'].pivot(index='weather', columns='year', values='D')
    int_rows = []
    for y0, y1 in [(2028, 2030), (2030, 2033), (2033, 2035), (2028, 2035)]:
        dd = (cent_piv[y1] - cent_piv[y0]).to_numpy()
        ci = np.quantile(dd[boots_36].mean(axis=1), [0.025, 0.975])
        int_rows.append(dict(
            interval=f'{y0}-{y1}', delta_D_mean=float(dd.mean()), delta_D_ci025=float(ci[0]), delta_D_ci975=float(ci[1]),
            delta_D_min=float(dd.min()), delta_D_max=float(dd.max()),
            rel_change_pct=float(100.0 * dd.mean() / cent_piv[y0].mean()),
            weathers_negative=int((dd < 0).sum()),
        ))
    pd.DataFrame(int_rows).to_csv(rep_dir / 'central_paired_intervals.csv', index=False)

    # Nodal PDC & R0 summary by year
    pdc_rows = []
    q_grid = np.linspace(0.0, 100.0, 201)
    for y, grp in df_r0.groupby('year'):
        mat = np.array(grp['pdc_quantiles_201'].tolist(), dtype=np.float64)
        mean_pdc = mat.mean(axis=0)
        pdc_rows.append(dict(
            year=int(y),
            gas_mc_EUR_per_MWh=float(grp['gas_mc_EUR_per_MWh'].mean()),
            share_priced_at_or_above_gas_pct=float(100.0 * grp['share_priced_at_or_above_gas'].mean()),
            EENS_MWh_mean=float(grp['EENS_MWh'].mean()),
            gas_TWh_e_mean=float(grp['gas_TWh_e'].mean()),
            curtailment_TWh_e_mean=float(grp['curtailment_TWh_e'].mean()),
            **{f'q_{i:03d}': float(mean_pdc[i]) for i in range(201)}
        ))
    pd.DataFrame(pdc_rows).to_csv(rep_dir / 'nodal_pdc_summary.csv', index=False)

    # Multiplicative LMDI of avoided_GWP100 = 0.40 * s_f * I between 2028 and 2035 on Central
    c28 = df_port_sum[(df_port_sum.tag == 'Central') & (df_port_sum.year == 2028)].iloc[0]
    c35 = df_port_sum[(df_port_sum.tag == 'Central') & (df_port_sum.year == 2035)].iloc[0]
    a28, a35 = c28['avoided_GWP100_mean'], c35['avoided_GWP100_mean']
    L_a = (a35 - a28) / math.log(a35 / a28)
    eff_sf = L_a * math.log(c35['s_f_mean'] / c28['s_f_mean'])
    eff_I = L_a * math.log((a35 / (0.40 * c35['s_f_mean'])) / (a28 / (0.40 * c28['s_f_mean'])))
    pd.DataFrame([dict(
        a_2028=a28, a_2035=a35, delta_a=a35 - a28,
        sf_effect=eff_sf, intensity_effect=eff_I,
        sf_share_pct=100.0 * eff_sf / (a35 - a28),
        intensity_share_pct=100.0 * eff_I / (a35 - a28),
    )]).to_csv(rep_dir / 'kaya_lmdi_summary.csv', index=False)

    # =========================================================================
    # B. Exact 2^3 Mechanism Shapley & Mobius + Dispatch Controls
    # =========================================================================
    df_fact.to_csv(rep_dir / 'mechanism_2x3_by_weather.csv', index=False)
    sh_rows, mob_rows = [], []
    factors_3 = ['background_year', 'vre_year', 'price_year']
    for w, grp in df_fact.groupby('weather'):
        if len(grp) != 8:
            continue
        for metric in ['D', 'avoided_GWP100']:
            vals = {(int(r.background_year == 2035), int(r.vre_year == 2035), int(r.price_year == 2035)): float(getattr(r, metric))
                    for r in grp.itertuples()}
            effs = exact_shapley(vals, 3)
            tot_chg = vals[(1, 1, 1)] - vals[(0, 0, 0)]
            assert abs(effs.sum() - tot_chg) < 1e-10
            for fn, ef in zip(factors_3, effs):
                sh_rows.append(dict(kind='mechanism', weather=int(w), metric=metric, factor=fn, effect=float(ef), total_change=float(tot_chg)))
            for m_it in mobius_interactions(vals, factors_3):
                mob_rows.append(dict(kind='mechanism', weather=int(w), metric=metric, **m_it))

    # Also compute exact 2x2 Spatial-Mix vs Volume-Scale Shapley across ALL 36 weather years in 2035!
    # Pair 1: Legacy15_FoodWaste (7.30 TWh) -> Fleet (161.91 TWh)
    # Pair 2: Legacy15_FoodWaste (7.30 TWh) -> Central (447.33 TWh)
    # Pair 3: Fleet (161.91 TWh) -> Central (447.33 TWh)
    df_2035_all = df_u1[df_u1.year == 2035].set_index(['tag', 'weather'])
    scale_pairs = [
        ('scale_FW_to_Fleet',   'Legacy15_FoodWaste', 'MixFW_VolFleet',     'MixFleet_VolFW',     'Fleet'),
        ('scale_FW_to_Central', 'Legacy15_FoodWaste', 'MixFW_VolCentral',   'MixCentral_VolFW',   'Central'),
        ('scale_Fleet_to_Central', 'Fleet',           'MixFleet_VolCentral','MixCentral_VolFleet','Central'),
    ]
    scale_2x2_table = []
    for kind_name, c00, c01, c10, c11 in scale_pairs:
        for w in WEATHERS:
            if not all((t, w) in df_2035_all.index for t in (c00, c01, c10, c11)):
                continue
            for metric in ['D', 'avoided_GWP100']:
                vals = {
                    (0, 0): float(df_2035_all.loc[(c00, w), metric]),
                    (0, 1): float(df_2035_all.loc[(c01, w), metric]),
                    (1, 0): float(df_2035_all.loc[(c10, w), metric]),
                    (1, 1): float(df_2035_all.loc[(c11, w), metric]),
                }
                effs = exact_shapley(vals, 2)  # [mix, total]
                tot_chg = vals[(1, 1)] - vals[(0, 0)]
                for fn, ef in zip(['mix', 'total'], effs):
                    sh_rows.append(dict(kind=kind_name, weather=int(w), metric=metric, factor=fn, effect=float(ef), total_change=float(tot_chg)))
                for m_it in mobius_interactions(vals, ['mix', 'total']):
                    mob_rows.append(dict(kind=kind_name, weather=int(w), metric=metric, **m_it))
                if metric == 'D':
                    scale_2x2_table.append(dict(
                        pair=kind_name, weather=int(w),
                        D_00=vals[(0, 0)], D_01_vol_only=vals[(0, 1)], D_10_mix_only=vals[(1, 0)], D_11_both=vals[(1, 1)],
                        phi_mix=float(effs[0]), phi_total=float(effs[1]), total_change=float(tot_chg),
                    ))

    df_sh = pd.DataFrame(sh_rows)
    df_mob = pd.DataFrame(mob_rows)
    df_sh.to_csv(rep_dir / 'shapley_by_weather.csv', index=False)
    df_mob.to_csv(rep_dir / 'mobius_by_weather.csv', index=False)
    pd.DataFrame(scale_2x2_table).to_csv(rep_dir / 'scale_2x2_by_weather.csv', index=False)

    sh_sum = df_sh.groupby(['kind', 'metric', 'factor'])['effect'].agg(['mean', 'min', 'max', 'count']).reset_index()
    tot_sum = df_sh.groupby(['kind', 'metric'])['total_change'].mean().rename('mean_total_change').reset_index()
    sh_sum = sh_sum.merge(tot_sum, on=['kind', 'metric'])
    sh_sum['share_of_change_pct'] = 100.0 * sh_sum['mean'] / sh_sum['mean_total_change']
    sh_sum.to_csv(rep_dir / 'shapley_summary.csv', index=False)

    # Controls comparison against Central on the exact same (year, weather) pairs
    base_rep = df_port[df_port.tag == 'Central'].set_index(['year', 'weather'])[['D', 'avoided_GWP100', 'resp_curtailment', 'resp_electrolysis', 'resp_nuclear']]
    df_ctrl_m = df_ctrl.merge(base_rep, on=['year', 'weather'], suffixes=('', '_main'))
    df_ctrl_m['delta_D_vs_main'] = df_ctrl_m['D'] - df_ctrl_m['D_main']
    df_ctrl_m['delta_D_kWh_per_MWh'] = 1000.0 * df_ctrl_m['delta_D_vs_main']
    df_ctrl_m.to_csv(rep_dir / 'controls_by_weather.csv', index=False)
    df_ctrl_m.groupby(['control_kind', 'year'])[['D', 'D_main', 'delta_D_vs_main', 'delta_D_kWh_per_MWh']].agg(['mean', 'min', 'max']).reset_index().to_csv(rep_dir / 'controls_summary.csv', index=False)

    # =========================================================================
    # C. Scale-Saturation Curve & Feedstock-Pure Spatial Runs
    # =========================================================================
    df_sc = df_u1[df_u1['family'] == 'scale_curve'].copy()
    df_sc.to_csv(rep_dir / 'scale_curve_by_weather.csv', index=False)
    sc_sum = df_sc.groupby(['year', 'target_TWh'])[['D', 'avoided_GWP100', 's_f', 'resp_curtailment', 'resp_electrolysis']].agg(['mean', 'min', 'max']).reset_index()
    sc_sum.columns = ['_'.join(x).strip('_') for x in sc_sum.columns]
    sc_sum['displaced_fossil_TWh_mean'] = sc_sum['target_TWh'] * sc_sum['D_mean']
    sc_sum['unrealized_gap_TWh_mean'] = sc_sum['target_TWh'] * (1.0 - sc_sum['D_mean'])
    sc_sum.to_csv(rep_dir / 'scale_curve_summary.csv', index=False)

    df_fs = df_u1[df_u1['family'] == 'feedstock_spatial'].copy()
    fs_key_map = {'Manure_Only': 'manure', 'Agri_Only': 'agri_residues', 'Biowaste_Only': 'biowaste_sludge', 'WoodyBioSNG_Only': 'woody_biosng'}
    df_fs['upstream_ex_leakage_t_per_MWh'] = df_fs['tag'].map(lambda t: lca_meta['feedstocks'][fs_key_map[t]]['net_upstream_ex_leakage_t_per_MWh'])
    # Note: Woody Bio-SNG has negligible anaerobic-digester slip (~0.5% methanation/grid fugitive vs 2.5% AD slip); evaluate both common 2.5% and technology-typical slip!
    df_fs['energy_stage_site_net_25'] = df_fs['avoided_GWP100'] - leak_25_100
    df_fs['energy_stage_grid_net_25'] = GAS_EF100 - 0.03 * df_fs['MEF'] - leak_25_100
    df_fs['full_lca_site_net_25'] = df_fs['energy_stage_site_net_25'] - df_fs['upstream_ex_leakage_t_per_MWh']
    df_fs['full_lca_grid_net_25'] = df_fs['energy_stage_grid_net_25'] - df_fs['upstream_ex_leakage_t_per_MWh']
    df_fs['opp_cost_grid_minus_site'] = df_fs['full_lca_grid_net_25'] - df_fs['full_lca_site_net_25']
    df_fs.to_csv(rep_dir / 'feedstock_spatial_by_weather.csv', index=False)
    df_fs.groupby(['tag', 'year'])[['biomethane_TWh', 'D', 'avoided_GWP100', 'energy_stage_site_net_25', 'energy_stage_grid_net_25',
                                    'full_lca_site_net_25', 'full_lca_grid_net_25', 'opp_cost_grid_minus_site']].mean().reset_index().to_csv(rep_dir / 'feedstock_spatial_summary.csv', index=False)

    # =========================================================================
    # D. 30-Country Triage, Superposition vs Saturation, & Cross-Border Flows
    # =========================================================================
    df_ctry = df_u1[df_u1['family'] == 'country'].copy()
    df_ctry['net_site_GWP100_25'] = df_ctry['avoided_GWP100'] - leak_25_100
    df_ctry['net_grid_GWP100_25'] = GAS_EF100 - 0.03 * df_ctry['MEF'] - leak_25_100
    df_ctry['h_zero'] = np.maximum(0.0, -df_ctry['net_site_GWP100_25'] / HEAT_CREDIT_MAX)
    df_ctry['h_match_grid'] = (df_ctry['net_grid_GWP100_25'] - df_ctry['net_site_GWP100_25']) / HEAT_CREDIT_MAX
    df_ctry.to_csv(rep_dir / 'country_30_by_weather.csv', index=False)

    ctry_sum_rows = []
    for (ctry, y), grp in df_ctry.groupby(['country', 'year']):
        tot_d_mwh = (grp['biomethane_TWh'] * 1e6 * grp['D']).sum()
        dom_d_mwh = grp['domestic_fossil_MWh'].sum()
        dom_sh = 100.0 * dom_d_mwh / tot_d_mwh if abs(tot_d_mwh) > 1.0 else np.nan
        r_row = res_pan[(res_pan.country_code == ctry) & (res_pan.scenario == 'Central') & (res_pan.year == y)].iloc[0]
        ctry_sum_rows.append(dict(
            country=ctry, country_name=COUNTRY_NAMES[ctry],
            eu27=bool(r_row.eu27), eu28=bool(r_row.eu28), legacy15=bool(r_row.legacy15),
            year=int(y),
            sustainable_ad_TWh=float(r_row.sustainable_ad_TWh),
            manure_TWh=float(r_row.manure_TWh),
            agri_residues_TWh=float(r_row.agri_residues_TWh),
            biowaste_sludge_TWh=float(r_row.biowaste_sludge_TWh),
            fleet_fuel_TWh=float(r_row.fleet_fuel_TWh),
            natgas_2023_TWh=float(r_row.observed_natgas_consumption_2023_TWh),
            D=float(grp['D'].mean()), D_min=float(grp['D'].min()), D_max=float(grp['D'].max()),
            avoided_GWP100=float(grp['avoided_GWP100'].mean()),
            net_site_GWP100_25=float(grp['net_site_GWP100_25'].mean()),
            net_grid_GWP100_25=float(grp['net_grid_GWP100_25'].mean()),
            h_zero_pct=100.0 * max(0.0, -float(grp['net_site_GWP100_25'].mean()) / HEAT_CREDIT_MAX),
            h_match_grid_pct=100.0 * float((grp['net_grid_GWP100_25'].mean() - grp['net_site_GWP100_25'].mean()) / HEAT_CREDIT_MAX),
            domestic_share_pct=dom_sh,
            resp_gas=float(grp['resp_gas'].mean()),
            resp_coal_oil=float(grp['resp_coal_oil'].mean()),
            resp_nuclear=float(grp['resp_nuclear'].mean()),
            resp_imports=float(grp['resp_imports'].mean()),
            resp_curtailment=float(grp['resp_curtailment'].mean()),
            resp_flex=float((grp['resp_electrolysis'] + grp['resp_p2h']).mean()),
            resp_other=float((grp['resp_biofuel'] + grp['resp_h2_power'] + grp['resp_storage_dsr']).mean()),
        ))
    df_ctry_sum = pd.DataFrame(ctry_sum_rows)
    df_ctry_sum.to_csv(rep_dir / 'country_30_summary.csv', index=False)

    # Country zero-crossing intervals (energy-stage net_site_GWP100_25 <= 0)
    cross_rows = []
    piv_net = df_ctry_sum.pivot(index='country', columns='year', values='net_site_GWP100_25')
    piv_D = df_ctry_sum.pivot(index='country', columns='year', values='D')
    for ctry in COUNTRIES:
        n28, n30, n33, n35 = piv_net.loc[ctry, 2028], piv_net.loc[ctry, 2030], piv_net.loc[ctry, 2033], piv_net.loc[ctry, 2035]
        if n28 <= 0: iv = 'before 2028'
        elif n30 <= 0: iv = '2028–2030'
        elif n33 <= 0: iv = '2030–2033'
        elif n35 <= 0: iv = '2033–2035'
        else: iv = 'after 2035'
        cross_rows.append(dict(
            country=ctry, country_name=COUNTRY_NAMES[ctry], interval=iv,
            D_2028=float(piv_D.loc[ctry, 2028]), D_2035=float(piv_D.loc[ctry, 2035]),
            rel_drop_pct=float(100.0 * (piv_D.loc[ctry, 2035] - piv_D.loc[ctry, 2028]) / max(piv_D.loc[ctry, 2028], 1e-6)),
            net_2028=float(n28), net_2035=float(n35),
        ))
    df_cross = pd.DataFrame(cross_rows)
    df_cross.to_csv(rep_dir / 'country_30_crossing.csv', index=False)

    # 30-Country Superposition vs Joint Continental Saturation across REP_WEATHERS & all 4 years
    sup_rows = []
    for y in YEARS:
        r_y = res_pan[(res_pan.scenario == 'Central') & (res_pan.year == y)].set_index('country_code')['sustainable_ad_TWh']
        tot_b = float(r_y.sum())
        for w in REP_WEATHERS:
            joint_row = df_port[(df_port.tag == 'Central') & (df_port.year == y) & (df_port.weather == w)].iloc[0]
            sub_c = df_ctry[(df_ctry.year == y) & (df_ctry.weather == w)].set_index('country')
            # Weight each country's unit D by its true Central sustainable_ad_TWh share!
            sup_D = float(sum(r_y[c] * sub_c.loc[c, 'D'] for c in COUNTRIES) / tot_b)
            joint_D = float(joint_row['D'])
            sup_rows.append(dict(
                year=int(y), weather=int(w),
                joint_continental_TWh=tot_b,
                superposition_D=sup_D,
                joint_continental_D=joint_D,
                saturation_ratio=joint_D / sup_D,
                saturation_pct=100.0 * (joint_D - sup_D) / sup_D,
            ))
    pd.DataFrame(sup_rows).to_csv(rep_dir / 'superposition_vs_saturation_30country.csv', index=False)

    # Top-6 5x country scaling checks in 2035
    df_5x = df_u1[df_u1['family'] == 'country_5x'].copy()
    if len(df_5x):
        base_1x = df_ctry[df_ctry.year == 2035].set_index(['country', 'weather'])[['D', 'biomethane_TWh']]
        df_5x = df_5x.merge(base_1x, on=['country', 'weather'], suffixes=('_5x', '_1x'))
        df_5x['rel_change_pct'] = 100.0 * (df_5x['D_5x'] - df_5x['D_1x']) / df_5x['D_1x']
        df_5x.to_csv(rep_dir / 'country_5x_checks_2035.csv', index=False)

    # =========================================================================
    # E. Boundaries (Heat Counterfactuals, Co-Credits) & 2028-2035 Cumulative Transition Rollout
    # =========================================================================
    df_cent = df_port[df_port.tag == 'Central'].copy()
    heat_rows = []
    for r in df_cent.itertuples():
        for h_name, ef_th in [('gas_boiler_90pct', GAS_EF100 / 0.90), ('electric_heat_pump_COP3', r.MEF / 3.0), ('zero_carbon_heat', 0.0)]:
            for h_val in [0.0, 0.25, 0.50, 0.75, 1.00]:
                net_u = r.net_site_GWP100_25 + h_val * ETA_TH * ef_th
                heat_rows.append(dict(
                    year=int(r.year), weather=int(r.weather), heat_counterfactual=h_name, h=h_val,
                    site_net_t_per_MWh=net_u, grid_net_t_per_MWh=r.net_grid_GWP100_25,
                    grid_minus_site_t_per_MWh=r.net_grid_GWP100_25 - net_u,
                ))
    pd.DataFrame(heat_rows).to_csv(rep_dir / 'chp_heat_counterfactuals_v39.csv', index=False)

    # Joint co-credit packages in 2035 (H2 SMR 10-12 kgCO2/kg + external import 0.1-0.5 tCO2/MWhe + heat tiers)
    c35_w = df_cent[df_cent.year == 2035]
    credit_rows = []
    for r in c35_w.itertuples():
        for h_val in [0.0, 0.25, 0.50, 1.00]:
            for pkg, h2_ef, imp_ef in [
                ('Primary (0 co-credit)', 0.0, 0.0),
                ('H2 credit only (11 kg/kg LHV)', 11.0 / 33.33, 0.0),
                ('Import credit only (0.3 t/MWhe)', 0.0, 0.30),
                ('Combined central (11 kg/kg + 0.3 t)', 11.0 / 33.33, 0.30),
                ('Maximal credits (12 kg/kg + 0.5 t)', 12.0 / 33.33, 0.50),
            ]:
                cred = r.extra_H2_MWh_per_MWh * h2_ef + r.avoided_import_MWhe_per_MWh * imp_ef + h_val * HEAT_CREDIT_MAX
                site_tot = r.net_site_GWP100_25 + cred
                credit_rows.append(dict(
                    weather=int(r.weather), h=h_val, package=pkg,
                    site_net=site_tot, grid_net=r.net_grid_GWP100_25,
                    grid_lead=r.net_grid_GWP100_25 - site_tot,
                ))
    pd.DataFrame(credit_rows).to_csv(rep_dir / 'joint_cocredit_2035_by_weather.csv', index=False)

    # 8-year Annual Interpolated (2028..2035) Continental Transition Rollout Strategies
    # Three transparent continental baselines:
    # 1) Existing_Biogas_Fleet: already-built Europe-30 biogas power fleet (161.9 TWh/yr constant)
    # 2) Gradual_Transition_Ramp: realistic 2028->2035 ramp transitioning each country linearly from 2023 observed fleet (161.9 TWh) to 2035 zero-ILUC Central AD (447.3 TWh)
    # 3) PanEurope_Central_AD: full technical potential ceiling (443.2->447.3 TWh/yr across 2028-2035)
    all_yrs = list(range(2028, 2036))
    ctry_ann = []
    for ctry in COUNTRIES:
        sc = df_ctry_sum[df_ctry_sum.country == ctry].set_index('year')
        fl_c = float(sc.loc[2035, 'fleet_fuel_TWh'])
        ad35_c = float(sc.loc[2035, 'sustainable_ad_TWh'])
        for y in all_yrs:
            D_y = float(np.interp(y, YEARS, [sc.loc[yr, 'D'] for yr in YEARS]))
            ns_y = float(np.interp(y, YEARS, [sc.loc[yr, 'net_site_GWP100_25'] for yr in YEARS]))
            ng_y = float(np.interp(y, YEARS, [sc.loc[yr, 'net_grid_GWP100_25'] for yr in YEARS]))
            b_y = float(np.interp(y, YEARS, [sc.loc[yr, 'sustainable_ad_TWh'] for yr in YEARS]))
            mef_y = float(np.interp(y, YEARS, [sc.loc[yr, 'avoided_GWP100'] / 0.40 for yr in YEARS]))
            w_ramp = (y - 2028) / 7.0
            ramp_y = fl_c + w_ramp * (ad35_c - fl_c)
            ctry_ann.append(dict(
                country=ctry, year=y, biomethane_TWh=b_y, fleet_TWh=fl_c, ramp_TWh=ramp_y,
                D=D_y, net_site=ns_y, net_grid=ng_y, MEF=mef_y,
            ))
    df_ca = pd.DataFrame(ctry_ann)

    rollout_rows = []
    for portfolio_basis, col_b in [
        ('Existing_Biogas_Fleet', 'fleet_TWh'),
        ('Gradual_Transition_Ramp', 'ramp_TWh'),
        ('PanEurope_Central_AD', 'biomethane_TWh'),
    ]:
        for y in all_yrs:
            sub = df_ca[df_ca.year == y]
            for strat in ['Lock_in_Power', 'Switch_2033', 'Zero_Crossing_Triage', 'Immediate_Grid_Injection']:
                if strat == 'Lock_in_Power':
                    in_power = np.ones(len(sub), dtype=bool)
                elif strat == 'Switch_2033':
                    in_power = np.full(len(sub), y < 2033, dtype=bool)
                elif strat == 'Zero_Crossing_Triage':
                    in_power = (sub['net_site'] > 0.0).to_numpy()
                else:
                    in_power = np.zeros(len(sub), dtype=bool)

                b_vec = sub[col_b].to_numpy()
                disp_twh = float(np.where(in_power, b_vec * sub['D'], b_vec * 1.0).sum())
                abat_mt = float(np.where(in_power, b_vec * sub['net_site'], b_vec * sub['net_grid']).sum())
                active_power_countries = int((in_power & (b_vec > 0.01)).sum())
                rollout_rows.append(dict(
                    portfolio_basis=portfolio_basis, strategy=strat, year=y,
                    total_fuel_TWh=float(b_vec.sum()),
                    fossil_displaced_TWh=disp_twh,
                    net_abatement_MtCO2e=abat_mt,
                    active_power_countries=active_power_countries,
                ))
    df_roll = pd.DataFrame(rollout_rows)
    df_roll.to_csv(rep_dir / 'rollout_annual_2028_2035.csv', index=False)
    df_roll_cum = df_roll.groupby(['portfolio_basis', 'strategy'])[['total_fuel_TWh', 'fossil_displaced_TWh', 'net_abatement_MtCO2e']].sum().reset_index()
    df_roll_cum.to_csv(rep_dir / 'rollout_cumulative_2028_2035.csv', index=False)

    # =========================================================================
    # F. 46-Zone V39 Equal-Raw-Biogas 270-Cell Asymmetric-Leakage Scan,
    #    Shared Upstream Credit Sensitivity & Rural Pipeline-Access Rollouts
    # =========================================================================
    K_RAW = 0.9408  # deliverable biomethane per MWh raw biogas
    KG = K_RAW * GAS_EF100
    th_rows = []
    for y in YEARS:
        sy_c = df_cent[df_cent.year == y]
        a_v = sy_c['avoided_GWP100'].to_numpy()
        mu_dom = sy_c['MEF'].to_numpy()
        h2_v = sy_c['extra_H2_MWh_per_MWh'].to_numpy()
        imp_v = sy_c['avoided_import_MWhe_per_MWh'].to_numpy()
        for sl in [0.01, 0.025, 0.042]:
            for gl in [0.01, 0.025, 0.042]:
                for cred_k, h2_ef, imp_ef in [
                    ('domestic', 0.0, 0.0),
                    ('extended_HHV', 11.0 / 39.41, 0.30),
                    ('extended_LHV', 11.0 / 33.33, 0.30),
                ]:
                    co_v = h2_v * h2_ef + imp_v * imp_ef
                    for comp_k in ['domestic', 'symmetric']:
                        mu_c = mu_dom if comp_k == 'domestic' else (a_v + co_v) / 0.40
                        for h_val in [0.0, 0.25, 0.50, 0.75, 1.0]:
                            site_n = a_v + h_val * HEAT_CREDIT_MAX + co_v - sl * RHO * GWP100_BIO
                            grid_n_q1 = KG - K_RAW * 0.03 * mu_c - gl * RHO * GWP100_BIO
                            diff_q1 = grid_n_q1 - site_n
                            qs_vec = (site_n + gl * RHO * GWP100_BIO + K_RAW * 0.03 * mu_c) / KG
                            th_rows.append(dict(
                                year=int(y), site_leak=sl, grid_leak=gl, credits=cred_k, compression=comp_k, h=h_val,
                                n=len(a_v), qstar=float(qs_vec.mean()), qstar_min=float(qs_vec.min()), qstar_max=float(qs_vec.max()),
                                grid_minus_site_q1=float(diff_q1.mean()), n_grid_wins_q1=int((diff_q1 > 0.0).sum()),
                            ))
    pd.DataFrame(th_rows).to_csv(rep_dir / 'threshold_summary_v39.csv', index=False)

    cc_rows = []
    for y in YEARS:
        sy_c = df_cent[df_cent.year == y]['net_site_GWP100_25'].to_numpy()
        for wc in [-0.010, 0.000, 0.004, 0.010, 0.020]:
            vals_wc = sy_c + wc
            cc_rows.append(dict(
                year=int(y), common_t_per_MWh=wc, mean=float(vals_wc.mean()),
                n_negative=int((vals_wc < 0.0).sum()), n=len(vals_wc),
            ))
    pd.DataFrame(cc_rows).to_csv(rep_dir / 'common_credit_v39.csv', index=False)

    # Constrained rural/dispersed gas-grid access & delayed transition start across Europe-30 portfolios
    acc_rows = []
    for portfolio_basis, col_b in [
        ('Existing_Biogas_Fleet', 'fleet_TWh'),
        ('Gradual_Transition_Ramp', 'ramp_TWh'),
        ('PanEurope_Central_AD', 'biomethane_TWh'),
    ]:
        keep_mt = float((df_ca[col_b] * df_ca['net_site']).sum())
        for es in [0.25, 0.50, 0.75, 1.00]:
            for qv in [0.50, 0.75, 1.00]:
                # Grid net abatement at effective fossil-gas replacement qv (deliverable basis)
                ng_q = qv * GAS_EF100 - 0.03 * df_ca['MEF'] - leak_25_100
                for sy in [2028, 2030, 2032]:
                    switched = (df_ca['year'] >= sy).to_numpy()
                    b_v = df_ca[col_b].to_numpy()
                    # Only fraction es of plants are pipeline-accessible; remaining (1 - es) stay in on-site power
                    ab_vec = np.where(
                        switched,
                        b_v * (es * ng_q.to_numpy() + (1.0 - es) * df_ca['net_site'].to_numpy()),
                        b_v * df_ca['net_site'].to_numpy(),
                    )
                    ab_mt = float(ab_vec.sum())
                    acc_rows.append(dict(
                        portfolio_basis=portfolio_basis, eligible_share=es, fossil_share=qv, start_year=sy,
                        abatement_Mt=ab_mt, increment_over_keep_Mt=ab_mt - keep_mt,
                    ))
    pd.DataFrame(acc_rows).to_csv(rep_dir / 'access_and_timing_v39.csv', index=False)

    # Print headline numbers for verification!
    print('=== V39 PAN-EUROPEAN HEADLINE SUMMARY ===')
    print(df_port_sum[df_port_sum.tag.isin(['Central', 'Fleet', 'EU27_Central', 'Legacy15_FoodWaste'])][
        ['tag', 'year', 'biomethane_TWh', 'D_mean', 'fossil_displaced_TWh_mean', 'net_site_GWP100_mean', 'net_grid_GWP100_mean', 'annual_opp_cost_MtCO2e_mean', 'weathers_below_zero_25']
    ].round(3).to_string(index=False))
    print('\n--- Shapley Summary ---')
    print(sh_sum[sh_sum.metric == 'D'].round(4).to_string(index=False))
    print('\n--- 2028-2035 Cumulative Rollout (Mt CO2e & TWh displaced) ---')
    print(df_roll_cum.round(2).to_string(index=False))
    print('\n--- Top 10 Countries in 2035 (D & net_site) ---')
    print(df_ctry_sum[df_ctry_sum.year == 2035].sort_values('sustainable_ad_TWh', ascending=False)[
        ['country', 'sustainable_ad_TWh', 'fleet_fuel_TWh', 'D', 'net_site_GWP100_25', 'domestic_share_pct', 'h_match_grid_pct']
    ].head(12).round(3).to_string(index=False))

    dump(qa_dir / 'analyze_v39_qa.json', dict(
        passed=True, utc=now(), max_energy_balance_residual_rel=max_resid,
        total_u1_records=len(df_u1), factorial_records=len(df_fact), control_records=len(df_ctrl),
    ))


if __name__ == '__main__':
    main()
