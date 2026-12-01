"""Synthesize V56 closure runs (P1-1 Flex-CHP + P0-3 Unified 475.5 TWh raw-dose modules)
and synchronize all CSVs + TEA provenance + SHA-256 manifest into `manuscript/revision_v20_en/source_data/`.

Strictly non-destructive: leaves `dataset_one/01..55` and `manuscript/revision_v14..v19_en` untouched.
"""
from __future__ import annotations
from pathlib import Path
import sys, json, hashlib, itertools, shutil
import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
V39 = ROOT / 'dataset_one/53_pan_europe_biomethane_v39'
V56_OUT = HERE / 'results'
V56_REP = HERE / 'report'
V56_QA = HERE / 'qa'
V19_SD = ROOT / 'manuscript/revision_v19_en/source_data'
V20_SD = ROOT / 'manuscript/revision_v20_en/source_data'
sys.path.insert(0, str(V39 / 'scripts'))

from common39 import YEARS, REP_WEATHERS, COUNTRIES, COUNTRY_NAMES, now, dump
import accounting39 as acc

K_RAW = 0.98 * 0.96   # 0.9408
RHO = 0.072
GWP100_BIO = 27.0
GWP20_BIO = 79.7
GAS_EF100 = float(acc.EF['GWP100']['gas'])
GAS_EF20 = float(acc.EF['GWP20']['gas'])
LEAK_25_100 = 0.025 * RHO * GWP100_BIO
LEAK_25_20 = 0.025 * RHO * GWP20_BIO
ETA_TH = 0.488
BOILER_ETA = 0.90
HEAT_CREDIT_MAX = ETA_TH * GAS_EF100 / BOILER_ETA


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def exact_shapley(vals: dict, n: int) -> np.ndarray:
    eff = np.zeros(n, dtype=np.float64)
    perms = list(itertools.permutations(range(n)))
    for perm in perms:
        st = [0] * n
        for i in perm:
            b0 = vals[tuple(st)]
            st[i] = 1
            eff[i] += (vals[tuple(st)] - b0) / len(perms)
    return eff


def mobius_interactions(vals: dict, names: list[str]) -> list[dict]:
    n = len(names)
    out = []
    for k in range(2, n + 1):
        for comb in itertools.combinations(range(n), k):
            val = 0.0
            for bits in itertools.product([0, 1], repeat=k):
                st = [0] * n
                for i, b in zip(comb, bits):
                    st[i] = b
                val += ((-1) ** (k - sum(bits))) * vals[tuple(st)]
            out.append(dict(order=k, factors='+'.join(names[i] for i in comb), effect=float(val)))
    return out


def build_tea_parameters_table() -> pd.DataFrame:
    """Compile exact verified TEA engineering assumptions, price years, HICP factors & sources (P0-2)."""
    p36 = json.loads((ROOT / 'dataset_one/49_use_value_v36/inputs/nonpower_parameters.json').read_text())
    cs = json.loads((ROOT / 'dataset_one/39_public_validation_system_comparison_v27/economics/cost_scenarios.json').read_text())['cases']['central']
    h20 = p36['HICP_factors_to_2024']['2020']
    h21 = p36['HICP_factors_to_2024']['2021']
    h19 = p36['HICP_factors_to_2024']['2019']
    h16 = p36['HICP_factors_to_2024']['2016']
    rows = [
        ('Discount rate (WACC) and lifetimes', '7.0% (4--10%); 25 yr CHP, 20 yr stations', 'Real EUR2024', 'EA20 HICP indexation', 'Eurostat HICP (2016: 1.258; 2019: 1.203; 2020: 1.200; 2021: 1.170)'),
        ('Biomethane gate production cost', f"84 EUR2021 ({84*h21:.2f} EUR2024/MWh_CH4; {84*h21*K_RAW:.2f}/MWh_raw)", 'EUR/MWh', 'Low 54, High 91 EUR2021', 'BIP Task Force 4 (2023), p. 14'),
        ('On-site biogas CHP CAPEX and FOM', f"{cs['engine_capex']*h20/1e3:.1f} kEUR/MW_e; {cs['engine_fom']*h20/1e3:.2f} kEUR/MW_e-yr", 'EUR2024', '11.33 EUR/MWh_raw peak-rated', 'Danish Energy Agency (2026), Sheet 06'),
        ('On-site biogas CHP variable O&M', f"{cs['engine_vom']*h20:.2f} EUR/MWh_e ({cs['engine_vom']*h20*0.40:.2f} EUR/MWh_raw)", 'EUR2024', 'eta_e = 0.40; pre-fuel 112.18', 'Danish Energy Agency (2026), Sheet 06'),
        ('Grid-injection all-in fee', f"5.0 EUR2019 ({5*h19:.2f} EUR2024/MWh_CH4; {5*h19*K_RAW:.2f}/MWh_raw)", 'EUR/MWh', 'Range 3--7 EUR2019; incl. elec.', 'BIP Task Force 4 (2023) citing Navigant (2019)'),
        ('Rural gathering surcharge (sensitivity)', f"+20.0 EUR/MWh_CH4 (+{20*K_RAW:.2f} EUR/MWh_raw)", 'EUR2024/MWh', 'Dispersed rural clusters', 'Engineering sensitivity boundary'),
        ('CNG refuelling station CAPEX + FOM', f"94.34 EUR/annual-MWh (11.74 fixed + 3.00 comp.)", 'EUR2024/MWh_CH4', '20 yr, 3% FOM, 100 EUR/MWh_e', 'IEA Bioenergy Task 37 (2021) / Borjesson (2016)'),
        ('LNG liquefaction and station', f"14.04 liq. + 7.82 station (21.86/MWh_CH4)", 'EUR2024/MWh_CH4', 'Liq. 9--15 EUR2021; 62.90/ann-MWh', 'BIP TF4 (2023) / DNV (2021); IEA Task 37 (2021)'),
        ('Displaced natural gas commodity price', '32.43, 34.62, 36.75, 38.17 (2028--2035)', 'EUR/MWh_LHV', 'Pre-tax, excl. ETS carbon', 'ENTSO-E ERAA 2025 Commodity Prices'),
        ('Displaced diesel proxy (Light oil)', '63.92, 65.72, 68.41, 70.21 (2028--2035)', 'EUR/MWh_LHV', '0.7956 MWh_diesel/MWh_CNG TTW', 'ENTSO-E ERAA 2025; JEC TTW v5 (2020)'),
        ('Benchmark adequacy scarcity cost (VOLL)', '12,240 (German adequacy benchmark; ED Fig. 3c)', 'EUR/MWh', 'Unserved energy valuation only', 'ACER (2023), Annex I Table 10'),
    ]
    return pd.DataFrame(rows, columns=['Parameter', 'Central_value', 'Unit', 'Basis_and_range', 'Source'])


def main():
    V56_REP.mkdir(parents=True, exist_ok=True)
    V20_SD.mkdir(parents=True, exist_ok=True)

    pbw = pd.read_csv(V20_SD / 'portfolios_by_weather.csv')
    res_pan = pd.read_csv(V20_SD / 'resource_v39_pan_europe.csv')

    # =========================================================================
    # 1. P1-1: ENDOGENOUS PRICE-RESPONSIVE FLEXIBLE BIOGAS CHP
    # =========================================================================
    flex_files = sorted(V56_OUT.glob('flex_chp_*.json'))
    assert len(flex_files) == 16, f'Expected 16 flex_chp files, found {len(flex_files)}'
    flex_rows = []
    for p in flex_files:
        j = json.loads(p.read_text())
        flex_rows.extend(j['records'])
    df_flex = pd.DataFrame(flex_rows)

    # Attach exact paired baseload D and net abatement for Fleet & Central (8 REP_WEATHERS)
    base_lookup = pbw[pbw.tag.isin(['Fleet', 'Central']) & pbw.year.isin([2028, 2035]) & pbw.weather.isin(REP_WEATHERS)].set_index(['tag', 'year', 'weather'])
    de_base = df_flex[df_flex.tag == 'DE_Fleet_Base_1x'].set_index(['year', 'weather'])

    # Compute exact grid benchmark on same (portfolio, year, weather)
    df_flex['net_grid_GWP100_25'] = K_RAW * GAS_EF100 - K_RAW * 0.03 * df_flex['MEF'] - LEAK_25_100
    base_d_list, base_net_list, grid_net_list = [], [], []
    for r in df_flex.itertuples():
        if r.portfolio in ('Fleet', 'Central'):
            br = base_lookup.loc[(r.portfolio, r.year, r.weather)]
            base_d_list.append(float(br['D']))
            base_net_list.append(float(br['net_site_GWP100_25']))
            grid_net_list.append(float(br['net_grid_GWP100_25']))
        else:
            br = de_base.loc[(r.year, r.weather)]
            base_d_list.append(float(br['D']))
            base_net_list.append(float(br['net_site_GWP100_25']))
            grid_net_list.append(float(K_RAW * GAS_EF100 - K_RAW * 0.03 * br['MEF'] - LEAK_25_100))
    df_flex['D_baseload'] = base_d_list
    df_flex['delta_D_vs_baseload'] = df_flex['D'] - df_flex['D_baseload']
    df_flex['rel_D_gain_pct'] = 100.0 * df_flex['delta_D_vs_baseload'] / df_flex['D_baseload']
    df_flex['net_site_baseload_25'] = base_net_list
    df_flex['net_grid_ref_25'] = grid_net_list
    df_flex['grid_minus_flex_25'] = df_flex['net_grid_ref_25'] - df_flex['net_site_GWP100_25']
    df_flex['weathers_negative'] = (df_flex['net_site_GWP100_25'] < 0.0).astype(int)
    df_flex.to_csv(V56_REP / 'flex_chp_by_weather.csv', index=False)
    df_flex.to_csv(V20_SD / 'flex_chp_by_weather.csv', index=False)

    flex_sum = df_flex.groupby(['portfolio', 'tag', 'year', 'cap_mult', 'stor_hours']).agg(
        biomethane_TWh=('biomethane_TWh', 'mean'),
        D_baseload=('D_baseload', 'mean'),
        D=('D', 'mean'),
        D_min=('D', 'min'),
        D_max=('D', 'max'),
        delta_D=('delta_D_vs_baseload', 'mean'),
        rel_D_gain_pct=('rel_D_gain_pct', 'mean'),
        s_f=('s_f', 'mean'),
        resp_curtailment=('resp_curtailment', 'mean'),
        resp_electrolysis=('resp_electrolysis', 'mean'),
        resp_nuclear=('resp_nuclear', 'mean'),
        D_winter_NDJF=('D_winter_NDJF', 'mean'),
        D_summer_MJJA=('D_summer_MJJA', 'mean'),
        frac_shifted_gas=('frac_shifted_gas', 'mean'),
        net_site_baseload_25=('net_site_baseload_25', 'mean'),
        net_site_flex_25=('net_site_GWP100_25', 'mean'),
        net_site_flex_min=('net_site_GWP100_25', 'min'),
        net_site_flex_max=('net_site_GWP100_25', 'max'),
        n_neg_weathers=('weathers_negative', 'sum'),
        net_grid_ref_25=('net_grid_ref_25', 'mean'),
        grid_minus_flex_25=('grid_minus_flex_25', 'mean'),
        n_weathers=('weather', 'count'),
    ).reset_index()
    flex_sum['rel_D_gain_pct'] = 100.0 * (flex_sum['D'] - flex_sum['D_baseload']) / flex_sum['D_baseload']
    flex_sum.to_csv(V56_REP / 'flex_chp_summary.csv', index=False)
    flex_sum.to_csv(V20_SD / 'flex_chp_summary.csv', index=False)

    print('\n=== P1-1 FLEX-CHP 2035 SUMMARY (n=8 weathers) ===')
    print(flex_sum[flex_sum.year == 2035][['tag', 'biomethane_TWh', 'D_baseload', 'D', 'rel_D_gain_pct', 'D_winter_NDJF', 'D_summer_MJJA', 'net_site_flex_25', 'n_neg_weathers', 'grid_minus_flex_25']].to_string(index=False))

    # =========================================================================
    # 2. P0-3: SLOWER 2035 VRE AT EXACT 475.5 TWh_raw (+ 161.9 TWh Fleet Ret & Inc)
    # =========================================================================
    sv_files = sorted(V56_OUT.glob('slow_vre_raw_2035_*.json'))
    assert len(sv_files) == 8, f'Expected 8 slow_vre_raw files, found {len(sv_files)}'
    sv_rows = []
    for p in sv_files:
        j = json.loads(p.read_text())
        sv_rows.extend(j['records'])
    df_sv = pd.DataFrame(sv_rows)

    base_c35 = pbw[(pbw.tag == 'Central') & (pbw.year == 2035)].set_index('weather')['D'].to_dict()
    base_f35 = pbw[(pbw.tag == 'Fleet') & (pbw.year == 2035)].set_index('weather')['D'].to_dict()
    df_sv['D_same_dose_base_2035'] = [
        base_c35[int(r.weather)] if 'Central' in r.tag else base_f35[int(r.weather)]
        for r in df_sv.itertuples()
    ]
    df_sv['net_grid_equal_raw_25'] = K_RAW * GAS_EF100 - K_RAW * 0.03 * df_sv['MEF'] - LEAK_25_100
    df_sv['opp_cost_equal_raw_25'] = df_sv['net_grid_equal_raw_25'] - df_sv['net_site_energy_25']
    df_sv['opp_cost_per_MWh_CH4_25'] = df_sv['opp_cost_equal_raw_25'] / K_RAW
    df_sv.to_csv(V56_REP / 'exp6_slow_vre_2035.csv', index=False)
    df_sv.to_csv(V20_SD / 'exp6_slow_vre_2035.csv', index=False)

    print('\n=== P0-3 SLOWER 2035 VRE (475.5 TWh_raw Central & 161.9 TWh_raw Fleet) ===')
    print(df_sv.groupby('tag')[['biomethane_TWh', 'D_same_dose_base_2035', 'D', 'net_site_energy_25', 'opp_cost_equal_raw_25']].mean().round(4).to_string())

    # =========================================================================
    # 3. P0-3 & P0-4: OPERATIONAL CONTROLS AT EXACT 471.1-475.5 TWh_raw + FIXED-NUCLEAR AUDIT
    # =========================================================================
    ctrl_files = sorted(V56_OUT.glob('ctrl_raw_*.json'))
    assert len(ctrl_files) == 96, f'Expected 96 ctrl_raw files, found {len(ctrl_files)}'
    df_ctrl = pd.DataFrame([json.loads(p.read_text())['record'] for p in ctrl_files])

    base_rep = pbw[(pbw.tag == 'Central') & (pbw.weather.isin(REP_WEATHERS))].set_index(['year', 'weather'])[
        ['D', 'avoided_GWP100', 'resp_gas', 'resp_coal_oil', 'resp_nuclear', 'resp_biofuel',
         'resp_imports', 'resp_curtailment', 'resp_electrolysis', 'resp_p2h', 'resp_h2_power', 'resp_storage_dsr']
    ]
    df_ctrl_m = df_ctrl.merge(base_rep, on=['year', 'weather'], suffixes=('', '_main'))
    df_ctrl_m['delta_D_vs_main'] = df_ctrl_m['D'] - df_ctrl_m['D_main']
    df_ctrl_m['delta_D_kWh_per_MWh'] = 1000.0 * df_ctrl_m['delta_D_vs_main']
    df_ctrl_m.to_csv(V56_REP / 'controls_by_weather.csv', index=False)
    df_ctrl_m.to_csv(V20_SD / 'controls_by_weather.csv', index=False)
    df_ctrl_m.groupby(['control_kind', 'year'])[['D', 'D_main', 'delta_D_vs_main', 'delta_D_kWh_per_MWh']].agg(['mean', 'min', 'max']).reset_index().to_csv(V20_SD / 'controls_summary.csv', index=False)

    # Fixed-nuclear sink transfer audit (P0-4)
    fn = df_ctrl_m[df_ctrl_m.control_kind == 'fixed_nuclear']
    audit_rows = []
    for y, g in fn.groupby('year'):
        audit_rows.append(dict(
            year=int(y), n_weathers=len(g),
            max_abs_delta_D=float(g['delta_D_vs_main'].abs().max()),
            max_abs_resp_nuclear=float(g['resp_nuclear'].abs().max()),
            resp_nuclear_main_pct=100.0 * float(g['resp_nuclear_main'].mean()),
            resp_nuclear_fixed_pct=100.0 * float(g['resp_nuclear'].mean()),
            resp_curtail_main_pct=100.0 * float(g['resp_curtailment_main'].mean()),
            resp_curtail_fixed_pct=100.0 * float(g['resp_curtailment'].mean()),
            delta_curtail_pp=100.0 * float((g['resp_curtailment'] - g['resp_curtailment_main']).mean()),
            delta_p2h_pp=100.0 * float((g['resp_p2h'] - g['resp_p2h_main']).mean()),
            delta_storage_dsr_pp=100.0 * float((g['resp_storage_dsr'] - g['resp_storage_dsr_main']).mean()),
            delta_electrolysis_pp=100.0 * float((g['resp_electrolysis'] - g['resp_electrolysis_main']).mean()),
            delta_fossil_pp=100.0 * float(((g['resp_gas'] + g['resp_coal_oil']) - (g['resp_gas_main'] + g['resp_coal_oil_main'])).mean()),
        ))
    df_fn_audit = pd.DataFrame(audit_rows)
    df_fn_audit.to_csv(V56_REP / 'fixed_nuclear_sink_audit.csv', index=False)
    df_fn_audit.to_csv(V20_SD / 'fixed_nuclear_sink_audit.csv', index=False)

    print('\n=== P0-4 FIXED-NUCLEAR SINK AUDIT (471.1-475.5 TWh_raw) ===')
    print(df_fn_audit[['year', 'max_abs_delta_D', 'resp_nuclear_main_pct', 'resp_nuclear_fixed_pct', 'delta_curtail_pp', 'delta_p2h_pp', 'delta_storage_dsr_pp', 'delta_electrolysis_pp']].to_string(index=False))

    # =========================================================================
    # 4. P0-3: FIXED-SUPPLY 2^3 FACTORIAL AT EXACT 475.5 TWh_raw
    # =========================================================================
    fact_files = sorted(V56_OUT.glob('fact_raw_*.json'))
    assert len(fact_files) == 64, f'Expected 64 fact_raw files, found {len(fact_files)}'
    df_fact = pd.DataFrame([json.loads(p.read_text())['record'] for p in fact_files])
    df_fact.to_csv(V56_REP / 'mechanism_2x3_by_weather.csv', index=False)
    df_fact.to_csv(V20_SD / 'mechanism_2x3_by_weather.csv', index=False)

    # Recompute exact 2^3 mechanism Shapley & Mobius, preserving 36-weather 2x2 scale rows from v19!
    sh_old = pd.read_csv(V19_SD / 'shapley_by_weather.csv')
    mob_old = pd.read_csv(V19_SD / 'mobius_by_weather.csv')
    sh_rows = sh_old[sh_old.kind != 'mechanism'].to_dict('records')
    mob_rows = mob_old[mob_old.kind != 'mechanism'].to_dict('records')

    factors_3 = ['background_year', 'vre_year', 'price_year']
    for w, grp in df_fact.groupby('weather'):
        assert len(grp) == 8
        for metric in ['D', 'avoided_GWP100']:
            vals = {(int(r.background_year == 2035), int(r.vre_year == 2035), int(r.price_year == 2035)): float(getattr(r, metric))
                    for r in grp.itertuples()}
            effs = exact_shapley(vals, 3)
            tot_chg = vals[(1, 1, 1)] - vals[(0, 0, 0)]
            assert abs(effs.sum() - tot_chg) < 1e-10
            for fn_k, ef in zip(factors_3, effs):
                sh_rows.append(dict(kind='mechanism', weather=int(w), metric=metric, factor=fn_k, effect=float(ef), total_change=float(tot_chg)))
            for m_it in mobius_interactions(vals, factors_3):
                mob_rows.append(dict(kind='mechanism', weather=int(w), metric=metric, **m_it))

    df_sh = pd.DataFrame(sh_rows)
    df_mob = pd.DataFrame(mob_rows)
    df_sh.to_csv(V20_SD / 'shapley_by_weather.csv', index=False)
    df_mob.to_csv(V20_SD / 'mobius_by_weather.csv', index=False)

    sh_sum = df_sh.groupby(['kind', 'metric', 'factor'])['effect'].agg(['mean', 'min', 'max', 'count']).reset_index()
    tot_sum = df_sh.groupby(['kind', 'metric'])['total_change'].mean().rename('mean_total_change').reset_index()
    sh_sum = sh_sum.merge(tot_sum, on=['kind', 'metric'])
    sh_sum['share_of_change_pct'] = 100.0 * sh_sum['mean'] / sh_sum['mean_total_change']
    sh_sum.to_csv(V20_SD / 'shapley_summary.csv', index=False)

    print('\n=== P0-3 FACTORIAL 2^3 SHAPLEY (475.5 TWh_raw) ===')
    print(sh_sum[(sh_sum.kind == 'mechanism') & (sh_sum.metric == 'D')][['factor', 'mean', 'share_of_change_pct', 'mean_total_change']].to_string(index=False))

    # =========================================================================
    # 5. P0-3: 30 SINGLE-COUNTRY PERTURBATIONS (+ TOP-6 5X + SUPERPOSITION + 30x30 SPILLOVER) AT EXACT RAW BIOGAS
    # =========================================================================
    ctry_files = sorted(V56_OUT.glob('ctry_raw_*.json'))
    assert len(ctry_files) == 32, f'Expected 32 ctry_raw files, found {len(ctry_files)}'
    c_recs, c5_recs = [], []
    sp_accum = {c_inj: {c_dst: [] for c_dst in COUNTRIES} for c_inj in COUNTRIES}
    for p in ctry_files:
        j = json.loads(p.read_text())
        for rec in j['u1_records']:
            if rec['family'] == 'country_raw':
                if 'country_fossil_displaced_MWh' in rec:
                    cmap = rec.pop('country_fossil_displaced_MWh')
                    for cdst in COUNTRIES:
                        sp_accum[rec['country']][cdst].append(float(cmap.get(cdst, 0.0)))
                c_recs.append(rec)
            elif rec['family'] == 'country_5x_raw':
                c5_recs.append(rec)

    df_ctry = pd.DataFrame(c_recs)
    df_ctry['simulated_power_fuel_TWh'] = df_ctry['biomethane_TWh']
    df_ctry['net_site_GWP100_25'] = df_ctry['avoided_GWP100'] - LEAK_25_100
    df_ctry['net_grid_GWP100_25'] = K_RAW * GAS_EF100 - K_RAW * 0.03 * df_ctry['MEF'] - LEAK_25_100
    df_ctry['h_zero'] = np.maximum(0.0, -df_ctry['net_site_GWP100_25'] / HEAT_CREDIT_MAX)
    df_ctry['h_match_grid'] = (df_ctry['net_grid_GWP100_25'] - df_ctry['net_site_GWP100_25']) / HEAT_CREDIT_MAX
    df_ctry.to_csv(V56_REP / 'country_30_by_weather.csv', index=False)
    df_ctry.to_csv(V20_SD / 'country_30_by_weather.csv', index=False)

    ctry_sum_rows = []
    for (ctry, y), grp in df_ctry.groupby(['country', 'year']):
        tot_d_mwh = (grp['biomethane_TWh'] * 1e6 * grp['D']).sum()
        dom_d_mwh = grp['domestic_fossil_MWh'].sum()
        dom_sh = 100.0 * dom_d_mwh / tot_d_mwh if abs(tot_d_mwh) > 1.0 else np.nan
        r_row = res_pan[(res_pan.country_code == ctry) & (res_pan.scenario == 'Central') & (res_pan.year == y)].iloc[0]
        raw_ad = float(r_row.sustainable_ad_TWh) / K_RAW
        mef_c = float(grp['avoided_GWP100'].mean()) / 0.40
        net_s = float(grp['net_site_GWP100_25'].mean())
        net_g = float(K_RAW * GAS_EF100 - K_RAW * 0.03 * mef_c - LEAK_25_100)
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
            net_site_GWP100_25=net_s,
            net_grid_GWP100_25=net_g,
            h_zero_pct=100.0 * max(0.0, -net_s / HEAT_CREDIT_MAX),
            h_match_grid_pct=100.0 * (net_g - net_s) / HEAT_CREDIT_MAX,
            domestic_share_pct=dom_sh,
            resp_gas=float(grp['resp_gas'].mean()),
            resp_coal_oil=float(grp['resp_coal_oil'].mean()),
            resp_nuclear=float(grp['resp_nuclear'].mean()),
            resp_imports=float(grp['resp_imports'].mean()),
            resp_curtailment=float(grp['resp_curtailment'].mean()),
            resp_flex=float((grp['resp_electrolysis'] + grp['resp_p2h']).mean()),
            resp_other=float((grp['resp_biofuel'] + grp['resp_h2_power'] + grp['resp_storage_dsr']).mean()),
            simulated_power_fuel_TWh=raw_ad,
            plant_gate_raw_ad_TWh=raw_ad,
        ))
    df_ctry_sum = pd.DataFrame(ctry_sum_rows)
    df_ctry_sum.to_csv(V56_REP / 'country_30_summary.csv', index=False)
    df_ctry_sum.to_csv(V20_SD / 'country_30_summary.csv', index=False)

    # Check if ANY country's energy-stage sign flipped vs v19 (critical for Triage consistency!)
    old_c30 = pd.read_csv(V19_SD / 'country_30_summary.csv').set_index(['year', 'country'])
    new_c30 = df_ctry_sum.set_index(['year', 'country'])
    flips = []
    for (y, c) in new_c30.index:
        s_old = bool(old_c30.loc[(y, c), 'net_site_GWP100_25'] > 0.0)
        s_new = bool(new_c30.loc[(y, c), 'net_site_GWP100_25'] > 0.0)
        if s_old != s_new:
            flips.append(dict(year=int(y), country=c,
                              old_net=float(old_c30.loc[(y, c), 'net_site_GWP100_25']),
                              new_net=float(new_c30.loc[(y, c), 'net_site_GWP100_25'])))
    print(f'\n=== COUNTRY ZERO-CROSSING SIGN FLIPS VS V19: {len(flips)} ===')
    for fl in flips:
        print(' ', fl)

    # Country zero-crossing intervals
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
    pd.DataFrame(cross_rows).to_csv(V20_SD / 'country_30_crossing.csv', index=False)

    # 30x30 spillover matrix in 2035
    sp_rows = []
    for cinj in COUNTRIES:
        row_d = {'injecting_country': cinj}
        for cdst in COUNTRIES:
            vals = sp_accum[cinj][cdst]
            row_d[cdst] = float(np.mean(vals)) if vals else 0.0
        sp_rows.append(row_d)
    pd.DataFrame(sp_rows).to_csv(V20_SD / 'spillover_30x30_2035.csv', index=False)

    # Matched-dose 471.1-475.5 TWh_raw Superposition vs Joint Continental Saturation!
    sup_rows = []
    for y in YEARS:
        r_y = res_pan[(res_pan.scenario == 'Central') & (res_pan.year == y)].set_index('country_code')['sustainable_ad_TWh'] / K_RAW
        tot_b = float(r_y.sum())
        for w in REP_WEATHERS:
            joint_row = pbw[(pbw.tag == 'Central') & (pbw.year == y) & (pbw.weather == w)].iloc[0]
            sub_c = df_ctry[(df_ctry.year == y) & (df_ctry.weather == w)].set_index('country')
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
    df_sup = pd.DataFrame(sup_rows)
    df_sup.to_csv(V20_SD / 'superposition_vs_saturation_30country.csv', index=False)
    print('\n=== P0-3 MATCHED-DOSE 471-475 TWh SUPERPOSITION SATURATION ===')
    print(df_sup.groupby('year')[['joint_continental_TWh', 'superposition_D', 'joint_continental_D', 'saturation_pct']].mean().round(4).to_string())

    # Top-6 5x checks in 2035
    df_5x = pd.DataFrame(c5_recs)
    base_1x = df_ctry[df_ctry.year == 2035].set_index(['country', 'weather'])[['D', 'biomethane_TWh']]
    df_5x = df_5x.merge(base_1x, on=['country', 'weather'], suffixes=('_5x', '_1x'))
    df_5x['rel_change_pct'] = 100.0 * (df_5x['D_5x'] - df_5x['D_1x']) / df_5x['D_1x']
    df_5x.to_csv(V20_SD / 'country_5x_checks_2035.csv', index=False)

    # =========================================================================
    # 6. TEA PARAMETERS TABLE (P0-2) & UPDATED EXPERIMENT COVERAGE MATRIX (Table S12)
    # =========================================================================
    df_tea = build_tea_parameters_table()
    df_tea.to_csv(V20_SD / 'tea_parameters_v20.csv', index=False)

    cov_df = pd.read_csv(V19_SD / 'experiment_coverage_matrix.csv')
    # Update rows reflecting unified 471.1-475.5 TWh_raw basis & add Flex-CHP module
    updates = {
        'Single-country perturbations and Top-6 5x checks': ('471.1-475.5 TWh raw sum (20 MW floor); spillover and 5x checks'),
        'Fixed-supply 2^3 mechanism factorial (B, V, C)': ('Fixed 475.5 TWh raw input; exact Shapley and Mobius attribution'),
        'Operational sink-locking dispatch controls': ('471.1-475.5 TWh raw input; no flex load, no 72-h gas cut, fixed nuclear'),
        'Forward upgrading/HP load and slower-VRE 2035': ('Forward load (2028-35) and 2035 50% slower VRE (475.5 and 161.9 TWh raw)'),
        'VOLL vs explicit 2-stage lexicographic LP': ('Solver check (443.2-447.3 TWh); compares EENS, D and nodal prices'),
    }
    for idx_r, r in cov_df.iterrows():
        if r['Experiment_module'] in updates:
            cov_df.at[idx_r, 'Accounting_and_role'] = updates[r['Experiment_module']]
    # Append Price-responsive Flexible Biogas CHP module (144 annual pairs = 16 states x 9 configs)
    flex_cov_row = pd.DataFrame([dict(
        Experiment_module='Price-responsive flexible biogas CHP (on-site storage)',
        Network_scope='46 zones (30 countries)',
        Weather_sample='8 stratified',
        Horizons='2028, 2035',
        Run_count='48 baselines (R0, Rret, Rret_DE); 144 annual pairs',
        Accounting_and_role='Endogenous 2x/24h, 3x/48h and 4x/168h dispatch on Fleet, Central and DE00',
    )])
    cov_df = pd.concat([cov_df, flex_cov_row], ignore_index=True)
    cov_df.to_csv(V20_SD / 'experiment_coverage_matrix.csv', index=False)

    # Copy V56 QA receipt into solver_qa/
    if (V56_QA / 'v56_closure_run_qa.json').is_file():
        shutil.copy2(V56_QA / 'v56_closure_run_qa.json', V20_SD / 'solver_qa/v56_closure_run_qa.json')

    # Clean semantic copy of RED II LCA CSV for clean release (P2-1) alongside backwards-compatible filename
    if (V20_SD / 'red_ii_part_d_lca_v40.csv').is_file():
        shutil.copy2(V20_SD / 'red_ii_part_d_lca_v40.csv', V20_SD / 'red_ii_part_d_lca.csv')

    # Rebuild SHA-256 source_manifest.json
    manifest = {}
    for p in sorted(V20_SD.rglob('*')):
        if p.is_file() and p.name != 'source_manifest.json':
            rel = str(p.relative_to(V20_SD))
            manifest[rel] = {'sha256': sha256(p), 'bytes': p.stat().st_size}
    (V20_SD / 'source_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')

    dump(V56_QA / 'v56_synthesis_qa.json', dict(
        passed=True, utc=now(), n_source_files=len(manifest), country_sign_flips=flips,
    ))
    print(f'\n[V56 SYNTHESIS COMPLETE] Synchronized {len(manifest)} source_data files into {V20_SD}')


if __name__ == '__main__':
    main()
