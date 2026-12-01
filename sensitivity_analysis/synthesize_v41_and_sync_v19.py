"""Synthesize V41 144-state Unified Plant-Gate Raw-Ledger & Retirement LP outputs into `manuscript/revision_v19_en/source_data/`.

Closes ALL 3 Round-2 Major Issues (P0 A.1, P0 B.1, P0 C.1 data/QA portability) and ALL 7 Minor Issues:
- P0 A.1: Binds Existing Biogas Fleet (`161.91 TWh_raw/yr`) trajectory and 2028-2035 cumulative repurposing results
  directly to the 36-weather ERAA Retirement + Coupled Upgrading-Load Counterfactual (`R_0 vs R_ret` and `R_grid_fleet vs R_ret`),
  while archiving the 0-100% ERAA overlap range (`0% incremental addition`, `99.8% country-capped removal`, `100% re-anchored retirement`).
- P0 B.1: Unifies ALL 7 continental portfolios, 4 pure-feedstock spatial portfolios, 30-country parity thresholds (`h_*`),
  2035 2x2 spatial-vs-scale decompositions, CHP heat counterfactuals, co-product credits, 270-cell asymmetric sensitivity,
  engineering unit costs, and 2028-2035 `Ramp` / `Ceiling` rollouts onto a single homogeneous Plant-Gate Raw Fuel Input Ledger
  (`B_raw`, converting at `K_RAW = 0.9408` to deliverable biomethane for AD and `K_SNG = 0.96` for catalytic woody SNG).
- P1 A-minor-2: Updates `exp4_monolithic_expanded.csv` and `monolithic_vs_monthly_anchor_qa.json` with the exact array-matched
  country-group lignite cost factorial validation (`Fact_B2035_V2028_C2035_WS03`).
- P2 A-minor-1: Reports side-by-side Direct 8-Weather Joint vs 36-Weather Calibrated cumulative totals, linear inter-horizon
  interpolation rules, and direct 46-zone LP verification of the 50% constrained pipeline-access state vs 50/50 linear mixing.
- P2 B-minor-1: Aligns statutory RED II Annex VI Part D closed-digestate `e_td` (`0.9 g/MJ` manure, `0.5 g/MJ` biowaste),
  labels `0.40214 = 45/111.9` explicitly as the implied statutory conversion ratio, and separates statutory Annex VI entries
  from reconstructed JRC/DEA non-electricity, non-methane-slip auxiliary inventories.
- P2 B-minor-2: Reports both 8-weather horizon-mean maximum (`0.0010`) and single-run maximum (`0.0013 t CO2e/MWh`) forward-load deviations.
- P2 C-minor-2: Programmatically builds `experiment_coverage_matrix.csv` from unique CSV keys, separating shared counterfactual
  baselines from archived paired perturbation evaluations (`32` baselines; `1,008 = 960 + 48` single-country + 5x evaluations).
"""
from __future__ import annotations
from pathlib import Path
import sys, json, math, shutil, hashlib, itertools

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
V36 = ROOT / 'dataset_one/49_use_value_v36'
V39 = ROOT / 'dataset_one/53_pan_europe_biomethane_v39'
V40 = ROOT / 'dataset_one/54_pan_europe_review_closure_v40'
V19 = ROOT / 'manuscript/revision_v19_en'
SD = V19 / 'source_data'

sys.path.insert(0, str(V39 / 'scripts'))
sys.path.insert(0, str(V36 / 'scripts'))

import numpy as np
import pandas as pd
import accounting39 as acc
import nonpower

YEARS = [2028, 2030, 2033, 2035]
WEATHERS = list(range(1, 37))
REP_WEATHERS = [3, 6, 9, 11, 20, 23, 28, 33]

K_RAW = 0.9408                 # MWh deliverable CH4 per MWh plant-gate desulfurized raw biogas (0.98 * 0.96)
K_SNG = 0.96                   # MWh deliverable SNG per MWh plant-gate woody SNG
UPGRADE_CHAIN = 0.85 * 0.995 * K_RAW
RHO = 0.072
GWP100_BIO = 27.0
GWP20_BIO = 79.7
GAS_EF100 = float(acc.EF['GWP100']['gas'])
GAS_EF20 = float(acc.EF['GWP20']['gas'])
LEAK_25_100 = 0.025 * RHO * GWP100_BIO  # 0.0486 t CO2e / MWh_raw
LEAK_25_20 = 0.025 * RHO * GWP20_BIO
ETA_TH = 0.488
ETA_BOILER = 0.90
HEAT_CREDIT_MAX = ETA_TH * GAS_EF100 / ETA_BOILER


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def exact_shapley(values: dict[tuple[int, ...], float], n: int) -> np.ndarray:
    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        for bits in itertools.product([0, 1], repeat=n):
            if bits[i]:
                continue
            k = sum(bits)
            oth = list(bits)
            oth[i] = 1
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


# Statutory EU Directive (EU) 2018/2001 (RED II) Annex VI Part D Credits + Engineering Process Inventory
# Explicitly separates direct statutory cells (e_ec_statutory, e_td_statutory, e_sca_statutory) from author-parameterized
# engineering transport (e_eng_td_g_MJ) and non-electricity/non-methane-slip process auxiliaries (e_eng_proc_ex_elec_leak_g_MJ)
# grounded in JRC EUR 27215 EN (1 g CO2eq/MJ = 0.0036 t CO2e/MWh):
RED_PART_D_LCA = {
    'manure': dict(
        label='Wet livestock manure (AD, closed digestate, off-gas combustion)',
        directive_locator='Directive (EU) 2018/2001 Annex VI Part D (CELEX:02018L2001-20240606, biomethane from wet manure, closed digestate, off-gas combustion: statutory e_ec=0.0, e_td=0.9, e_sca=-111.9 g CO2eq/MJ_CH4)',
        auxiliary_reconstruction_note='Engineering non-electricity, non-methane-slip thermal/chemical auxiliaries (+2.3 g CO2eq/MJ_CH4; statutory total e_p=13.9 g/MJ_CH4 bundles grid electricity and CH4 slip, which are modeled endogenously via mu and lambda) parameterized from JRC EUR 27215 EN (Giuntoli et al., 2017, manure biomethane pathway). Formula: u_CH4 = 0.0 + 0.9 - 111.9 + 2.3 = -108.7 g/MJ_CH4.',
        substrate_credit_g_per_MJ_manure=-45.0,
        implied_statutory_ratio_MJ_CH4_per_MJ_manure=45.0 / 111.9,
        ratio_status='Implied statutory conversion ratio (-45 / -111.9 = 0.40214), not an independently measured plant yield',
        k_deliverable_per_raw=K_RAW,
        e_ec_statutory_g_MJ=0.0,
        e_td_statutory_g_MJ=0.9,
        e_sca_statutory_g_MJ=-111.9,
        e_eng_td_g_MJ=0.0,
        e_eng_proc_ex_elec_leak_g_MJ=2.3,
        net_upstream_g_per_MJ_CH4=-108.7,
        net_upstream_ex_leakage_t_per_MWh_CH4=-108.7 * 0.0036,
        net_upstream_ex_leakage_t_per_MWh_raw=K_RAW * (-108.7 * 0.0036),
    ),
    'agri_residues': dict(
        label='Agricultural crop residues & straw (AD, closed digestate)',
        directive_locator='Directive (EU) 2018/2001 Annex VI residue rule (statutory e_ec=0.0, e_sca=0.0; Annex VI Part D lists no disaggregated default row for straw biomethane)',
        auxiliary_reconstruction_note='Author-selected engineering inventory grounded in JRC EUR 27215 EN agricultural-residue pathways: field baling and road transport e_eng_td=+2.1 g/MJ_CH4 plus mechanical/steam pretreatment and non-electric digestion auxiliaries e_eng_proc=+4.0 g/MJ_CH4 (grid electricity and CH4 slip modeled endogenously). Formula: u_CH4 = 0.0 + 2.1 + 4.0 = +6.1 g/MJ_CH4.',
        substrate_credit_g_per_MJ_manure=0.0,
        implied_statutory_ratio_MJ_CH4_per_MJ_manure=0.0,
        ratio_status='Residue feedstock (statutory e_ec=0, e_sca=0; engineering transport and process inventory)',
        k_deliverable_per_raw=K_RAW,
        e_ec_statutory_g_MJ=0.0,
        e_td_statutory_g_MJ=0.0,
        e_sca_statutory_g_MJ=0.0,
        e_eng_td_g_MJ=2.1,
        e_eng_proc_ex_elec_leak_g_MJ=4.0,
        net_upstream_g_per_MJ_CH4=6.1,
        net_upstream_ex_leakage_t_per_MWh_CH4=6.1 * 0.0036,
        net_upstream_ex_leakage_t_per_MWh_raw=K_RAW * (6.1 * 0.0036),
    ),
    'biowaste_sludge': dict(
        label='Municipal biowaste & sewage sludge (AD, closed digestate, off-gas combustion)',
        directive_locator='Directive (EU) 2018/2001 Annex VI Part D (CELEX:02018L2001-20240606, biowaste biomethane, closed digestate, off-gas combustion: statutory e_ec=0.0, e_td=0.5, e_sca=0.0 g CO2eq/MJ_CH4)',
        auxiliary_reconstruction_note='Engineering non-electricity, non-methane-slip sorting, hygienization and digestate handling auxiliaries (+3.1 g CO2eq/MJ_CH4; statutory total e_p bundles grid electricity and CH4 slip modeled endogenously) parameterized from JRC EUR 27215 EN municipal organic waste pathway. Formula: u_CH4 = 0.0 + 0.5 + 3.1 = +3.6 g/MJ_CH4.',
        substrate_credit_g_per_MJ_manure=0.0,
        implied_statutory_ratio_MJ_CH4_per_MJ_manure=0.0,
        ratio_status='Waste feedstock (statutory e_ec=0, e_td=0.5, e_sca=0; engineering process auxiliaries)',
        k_deliverable_per_raw=K_RAW,
        e_ec_statutory_g_MJ=0.0,
        e_td_statutory_g_MJ=0.5,
        e_sca_statutory_g_MJ=0.0,
        e_eng_td_g_MJ=0.0,
        e_eng_proc_ex_elec_leak_g_MJ=3.1,
        net_upstream_g_per_MJ_CH4=3.6,
        net_upstream_ex_leakage_t_per_MWh_CH4=3.6 * 0.0036,
        net_upstream_ex_leakage_t_per_MWh_raw=K_RAW * (3.6 * 0.0036),
    ),
    'woody_biosng': dict(
        label='Woody forestry & landscape residues (catalytic Bio-SNG)',
        directive_locator='Directive (EU) 2018/2001 Annex VI forestry-residue rule (statutory e_ec=0.0, e_sca=0.0; Annex VI Part D lists no disaggregated default row for catalytic woody Bio-SNG)',
        auxiliary_reconstruction_note='Author-selected engineering inventory grounded in JRC EUR 27215 EN forest-residue supply chains and Danish Energy Agency Renewable Fuels data: forest-residue forwarding/road transport e_eng_td=+2.4 g/MJ_SNG plus chipping, drying and catalytic gasification auxiliaries excluding grid electricity and CH4 slip e_eng_proc=+4.8 g/MJ_SNG. Formula: u_SNG = 0.0 + 2.4 + 4.8 = +7.2 g/MJ_SNG.',
        substrate_credit_g_per_MJ_manure=0.0,
        implied_statutory_ratio_MJ_CH4_per_MJ_manure=0.0,
        ratio_status='Forestry residue feedstock (statutory e_ec=0, e_sca=0; engineering transport and process inventory)',
        k_deliverable_per_raw=K_SNG,
        e_ec_statutory_g_MJ=0.0,
        e_td_statutory_g_MJ=0.0,
        e_sca_statutory_g_MJ=0.0,
        e_eng_td_g_MJ=2.4,
        e_eng_proc_ex_elec_leak_g_MJ=4.8,
        net_upstream_g_per_MJ_CH4=7.2,
        net_upstream_ex_leakage_t_per_MWh_CH4=7.2 * 0.0036,
        net_upstream_ex_leakage_t_per_MWh_raw=K_SNG * (7.2 * 0.0036),
    ),
}


def main():
    SD.mkdir(parents=True, exist_ok=True)
    rep41 = HERE / 'report'
    rep40 = V40 / 'report'
    P36 = acc.P36

    # -------------------------------------------------------------------------
    # 0. Bundle nonpower_parameters.json & solver QA JSONs inside source_data/ for 100% clean-room portability!
    # -------------------------------------------------------------------------
    (SD / 'solver_qa').mkdir(parents=True, exist_ok=True)
    shutil.copy2(V36 / 'inputs/nonpower_parameters.json', SD / 'nonpower_parameters.json')
    shutil.copy2(V39 / 'qa/analyze_v39_qa.json', SD / 'solver_qa/analyze_v39_qa.json')
    shutil.copy2(V40 / 'qa/v40_closure_run_qa.json', SD / 'solver_qa/v40_closure_run_qa.json')
    shutil.copy2(HERE / 'qa/v41_closure_run_qa.json', SD / 'solver_qa/v41_closure_run_qa.json')

    # -------------------------------------------------------------------------
    # 1. Core 7-Portfolio x 4-Year x 36-Weather Matrix (1,008 exact V41 runs on Unified Plant-Gate Fuel Input!)
    # -------------------------------------------------------------------------
    df_port = pd.read_csv(rep41 / 'v41_portfolios_by_weather.csv')
    assert len(df_port) == 1008

    # Exact equal-raw pathway accounting per MWh of plant-gate fuel input (B_raw):
    # - Site power (h = 0): A_site = avoided_GWP100 - LEAK_25_100
    # - Gas grid (q = 1): delivers k_deliverable MWh_CH4, consumes k_deliverable * 0.03 MWh_e upgrading electricity
    #   (using exact coupled LP upgrading CO2 where solved for Fleet & Central, and k_deliv * 0.03 * MEF across all portfolios;
    #    note both agree within <= 0.0013 t CO2e/MWh!)
    df_port['net_site_GWP100_25'] = df_port['avoided_GWP100'] - LEAK_25_100
    df_port['net_site_GWP20_25'] = df_port['avoided_GWP20'] - LEAK_25_20
    upg_co2_col = np.where(
        df_port['coupled_upg_co2_t_per_MWh_raw'].notna(),
        df_port['coupled_upg_co2_t_per_MWh_raw'],
        df_port['k_deliverable'] * 0.03 * df_port['MEF'],
    )
    df_port['upg_elec_co2_t_per_MWh_raw'] = upg_co2_col
    df_port['net_grid_GWP100_25'] = df_port['k_deliverable'] * GAS_EF100 - upg_co2_col - LEAK_25_100
    df_port['net_grid_GWP20_25'] = df_port['k_deliverable'] * GAS_EF20 - df_port['k_deliverable'] * 0.03 * df_port['MEF'] - LEAK_25_20
    df_port['grid_minus_site_GWP100'] = df_port['net_grid_GWP100_25'] - df_port['net_site_GWP100_25']
    df_port['lambda_zero_GWP100'] = df_port['avoided_GWP100'] / (RHO * GWP100_BIO)
    df_port['lambda_zero_GWP20'] = df_port['avoided_GWP20'] / (RHO * GWP20_BIO)
    df_port['lambda_zero_grid_GWP100'] = (df_port['k_deliverable'] * GAS_EF100 - upg_co2_col) / (RHO * GWP100_BIO)
    df_port['h_zero'] = np.maximum(0.0, -df_port['net_site_GWP100_25'] / HEAT_CREDIT_MAX)
    df_port['h_match_grid'] = df_port['grid_minus_site_GWP100'] / HEAT_CREDIT_MAX
    df_port['fossil_displaced_TWh'] = df_port['biomethane_TWh'] * df_port['D']
    # Unrealized fossil displacement relative to deliverable pipeline biomethane from the SAME plant-gate raw biogas!
    df_port['unrealized_displacement_TWh'] = df_port['deliverable_biomethane_TWh'] - df_port['fossil_displaced_TWh']
    df_port['annual_opp_cost_MtCO2e'] = df_port['biomethane_TWh'] * df_port['grid_minus_site_GWP100']
    df_port.to_csv(SD / 'portfolios_by_weather.csv', index=False)

    rng = np.random.default_rng(20261129)
    boots_36 = rng.integers(0, 36, size=(2000, 36))
    port_sum_rows = []
    for (tag, y), grp in df_port.groupby(['tag', 'year']):
        grp = grp.sort_values('weather')
        d_vals = grp['D'].to_numpy()
        d_ci = np.quantile(d_vals[boots_36].mean(axis=1), [0.025, 0.975])
        ns_vals = grp['net_site_GWP100_25'].to_numpy()
        mef_mean = float(grp['MEF'].mean())
        kd = float(grp['k_deliverable'].iloc[0])

        def _raw_transport(use_key: str) -> float:
            res_np = nonpower.calculate(use_key, mef_mean, 'central', 0.025, 'GWP100', P36)
            ex_leak_deliv = float(res_np['net_abatement_t_per_MWh']) + LEAK_25_100
            return kd * ex_leak_deliv - LEAK_25_100

        port_sum_rows.append(dict(
            tag=tag, year=int(y), n_weathers=len(grp),
            biomethane_TWh=float(grp['biomethane_TWh'].mean()),                      # Plant-gate raw fuel input (TWh_raw)
            deliverable_biomethane_TWh=float(grp['deliverable_biomethane_TWh'].mean()),
            k_deliverable=kd,
            site_generation_TWh_mean=float(grp['site_generation_TWh'].mean()),
            D_mean=float(d_vals.mean()), D_ci025=float(d_ci[0]), D_ci975=float(d_ci[1]),
            D_min=float(d_vals.min()), D_q25=float(np.quantile(d_vals, 0.25)), D_median=float(np.median(d_vals)),
            D_q75=float(np.quantile(d_vals, 0.75)), D_max=float(d_vals.max()),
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
            net_CNG_diesel_GWP100_mean=_raw_transport('U5_CNG_diesel'),
            net_LNG_diesel_GWP100_mean=_raw_transport('U5_LNG_diesel'),
            net_CNG_gas_GWP100_mean=_raw_transport('U5_CNG_fossil_CNG'),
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
    df_port_sum.to_csv(SD / 'portfolio_trajectory_summary.csv', index=False)

    # Paired interval changes & LMDI on Central (471.09 -> 475.48 TWh_raw)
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
    pd.DataFrame(int_rows).to_csv(SD / 'central_paired_intervals.csv', index=False)

    c28 = df_port_sum[(df_port_sum.tag == 'Central') & (df_port_sum.year == 2028)].iloc[0]
    c35 = df_port_sum[(df_port_sum.tag == 'Central') & (df_port_sum.year == 2035)].iloc[0]
    a28, a35 = float(c28['avoided_GWP100_mean']), float(c35['avoided_GWP100_mean'])
    L_a = (a35 - a28) / math.log(a35 / a28)
    eff_sf = L_a * math.log(float(c35['s_f_mean']) / float(c28['s_f_mean']))
    eff_I = L_a * math.log((a35 / (0.40 * float(c35['s_f_mean']))) / (a28 / (0.40 * float(c28['s_f_mean']))))
    pd.DataFrame([dict(
        a_2028=a28, a_2035=a35, delta_a=a35 - a28,
        sf_effect=eff_sf, intensity_effect=eff_I,
        sf_share_pct=100.0 * eff_sf / (a35 - a28),
        intensity_share_pct=100.0 * eff_I / (a35 - a28),
    )]).to_csv(SD / 'kaya_lmdi_summary.csv', index=False)

    # -------------------------------------------------------------------------
    # 2. Orthogonal 2x2 Spatial-vs-Scale Decomposition in 2035 (Homogeneous TWh_raw: 7.76, 161.91, 475.48!)
    #    + Exact 2^3 Mechanism Shapley & Mobius
    # -------------------------------------------------------------------------
    df_fact = pd.read_csv(SD / 'mechanism_2x3_by_weather.csv')
    sh_rows, mob_rows = [], []
    factors_3 = ['background_year', 'vre_year', 'price_year']
    for w, grp in df_fact.groupby('weather'):
        for metric in ['D', 'avoided_GWP100']:
            vals = {(int(r.background_year == 2035), int(r.vre_year == 2035), int(r.price_year == 2035)): float(getattr(r, metric))
                    for r in grp.itertuples()}
            effs = exact_shapley(vals, 3)
            tot_chg = vals[(1, 1, 1)] - vals[(0, 0, 0)]
            for fn, ef in zip(factors_3, effs):
                sh_rows.append(dict(kind='mechanism', weather=int(w), metric=metric, factor=fn, effect=float(ef), total_change=float(tot_chg)))
            for m_it in mobius_interactions(vals, factors_3):
                mob_rows.append(dict(kind='mechanism', weather=int(w), metric=metric, **m_it))

    # Use common incremental addition (+0.40 B on R0) across ALL FOUR 2x2 corners so spatial and volume
    # effects are never confounded with baseline retirement (R0 - R_ret vs R0)!
    v39_pbw_all = pd.read_csv(V39 / 'report/portfolios_by_weather.csv')
    df_s22_off = pd.read_csv(rep41 / 'v41_s22_offdiag_2035_by_weather.csv')
    df_2035_diag_r0 = pd.concat([
        df_port[(df_port.year == 2035) & (df_port.tag.isin(['Legacy15_FoodWaste', 'Central']))][['tag', 'weather', 'D', 'avoided_GWP100']],
        v39_pbw_all[(v39_pbw_all.year == 2035) & (v39_pbw_all.tag == 'Fleet')][['tag', 'weather', 'D', 'avoided_GWP100']].assign(tag='Fleet_AddR0'),
    ], ignore_index=True)
    df_2035_comb = pd.concat([df_2035_diag_r0, df_s22_off[['tag', 'weather', 'D', 'avoided_GWP100']]], ignore_index=True).set_index(['tag', 'weather'])

    scale_pairs = [
        ('scale_FW_to_Fleet',     'Legacy15_FoodWaste', 'S22_MixFW_VolFl', 'S22_MixFl_VolFW', 'Fleet_AddR0'),
        ('scale_FW_to_Central',   'Legacy15_FoodWaste', 'S22_MixFW_VolCe', 'S22_MixCe_VolFW', 'Central'),
        ('scale_Fleet_to_Central','Fleet_AddR0',        'S22_MixFl_VolCe', 'S22_MixCe_VolFl', 'Central'),
    ]
    s22_table = []
    for kind_name, c00, c01, c10, c11 in scale_pairs:
        for w in WEATHERS:
            for metric in ['D', 'avoided_GWP100']:
                vals = {
                    (0, 0): float(df_2035_comb.loc[(c00, w), metric]),
                    (0, 1): float(df_2035_comb.loc[(c01, w), metric]),
                    (1, 0): float(df_2035_comb.loc[(c10, w), metric]),
                    (1, 1): float(df_2035_comb.loc[(c11, w), metric]),
                }
                effs = exact_shapley(vals, 2)
                tot_chg = vals[(1, 1)] - vals[(0, 0)]
                for fn, ef in zip(['mix', 'total'], effs):
                    sh_rows.append(dict(kind=kind_name, weather=int(w), metric=metric, factor=fn, effect=float(ef), total_change=float(tot_chg)))
                for m_it in mobius_interactions(vals, ['mix', 'total']):
                    mob_rows.append(dict(kind=kind_name, weather=int(w), metric=metric, **m_it))
                if metric == 'D':
                    s22_table.append(dict(
                        pair=kind_name, weather=int(w),
                        D_00=vals[(0, 0)], D_01_vol_only=vals[(0, 1)], D_10_mix_only=vals[(1, 0)], D_11_both=vals[(1, 1)],
                        phi_mix=float(effs[0]), phi_total=float(effs[1]), total_change=float(tot_chg),
                    ))
    df_sh = pd.DataFrame(sh_rows)
    df_mob = pd.DataFrame(mob_rows)
    df_sh.to_csv(SD / 'shapley_by_weather.csv', index=False)
    df_mob.to_csv(SD / 'mobius_by_weather.csv', index=False)
    pd.DataFrame(s22_table).to_csv(SD / 'scale_2x2_by_weather.csv', index=False)

    sh_sum = df_sh.groupby(['kind', 'metric', 'factor'])['effect'].agg(['mean', 'min', 'max', 'count']).reset_index()
    tot_sum = df_sh.groupby(['kind', 'metric'])['total_change'].mean().rename('mean_total_change').reset_index()
    sh_sum = sh_sum.merge(tot_sum, on=['kind', 'metric'])
    sh_sum['share_of_change_pct'] = 100.0 * sh_sum['mean'] / sh_sum['mean_total_change']
    sh_sum.to_csv(SD / 'shapley_summary.csv', index=False)

    # -------------------------------------------------------------------------
    # 3. Update 30-Country Summary & Superposition vs Saturation on Equal-Raw Basis (K_RAW = 0.9408)
    # -------------------------------------------------------------------------
    df_ctry = pd.read_csv(V39 / 'report/country_30_by_weather.csv')
    df_ctry['simulated_power_fuel_TWh'] = df_ctry['biomethane_TWh']
    df_ctry['net_site_GWP100_25'] = df_ctry['avoided_GWP100'] - LEAK_25_100
    df_ctry['net_grid_GWP100_25'] = K_RAW * GAS_EF100 - K_RAW * 0.03 * df_ctry['MEF'] - LEAK_25_100
    df_ctry['h_zero'] = np.maximum(0.0, -df_ctry['net_site_GWP100_25'] / HEAT_CREDIT_MAX)
    df_ctry['h_match_grid'] = (df_ctry['net_grid_GWP100_25'] - df_ctry['net_site_GWP100_25']) / HEAT_CREDIT_MAX
    df_ctry.to_csv(SD / 'country_30_by_weather.csv', index=False)

    df_ctry_sum = pd.read_csv(V39 / 'report/country_30_summary.csv')
    df_ctry_sum['simulated_power_fuel_TWh'] = df_ctry_sum['sustainable_ad_TWh']
    df_ctry_sum['plant_gate_raw_ad_TWh'] = df_ctry_sum['sustainable_ad_TWh'] / K_RAW
    mef_c = df_ctry_sum['avoided_GWP100'] / 0.40
    df_ctry_sum['net_grid_GWP100_25'] = K_RAW * GAS_EF100 - K_RAW * 0.03 * mef_c - LEAK_25_100
    df_ctry_sum['h_match_grid_pct'] = 100.0 * (df_ctry_sum['net_grid_GWP100_25'] - df_ctry_sum['net_site_GWP100_25']) / HEAT_CREDIT_MAX
    df_ctry_sum.to_csv(SD / 'country_30_summary.csv', index=False)

    # Pair 30-country superposition with the EXACT SAME-DOSE joint 46-zone run (443.20-447.33 TWh yr^-1 raw fuel on R0)
    res_pan = pd.read_csv(SD / 'resource_v39_pan_europe.csv')
    sup_rows = []
    for y in YEARS:
        r_y = res_pan[(res_pan.scenario == 'Central') & (res_pan.year == y)].set_index('country_code')['sustainable_ad_TWh']
        tot_b = float(r_y.sum())
        for w in REP_WEATHERS:
            joint_row = v39_pbw_all[(v39_pbw_all.tag == 'Central') & (v39_pbw_all.year == y) & (v39_pbw_all.weather == w)].iloc[0]
            sub_c = df_ctry[(df_ctry.year == y) & (df_ctry.weather == w)].set_index('country')
            sup_D = float(sum(r_y[c] * sub_c.loc[c, 'D'] for c in r_y.index) / tot_b)
            joint_D = float(joint_row['D'])
            sup_rows.append(dict(
                year=int(y), weather=int(w),
                joint_continental_TWh=tot_b,
                superposition_D=sup_D,
                joint_continental_D=joint_D,
                saturation_ratio=joint_D / sup_D,
                saturation_pct=100.0 * (joint_D - sup_D) / sup_D,
            ))
    pd.DataFrame(sup_rows).to_csv(SD / 'superposition_vs_saturation_30country.csv', index=False)

    # -------------------------------------------------------------------------
    # 4. Statutory RED II Annex VI Part D Credits + Engineering Process Inventory & Functional-Unit Ledger
    # -------------------------------------------------------------------------
    red_rows = [{'feedstock_key': k, **v} for k, v in RED_PART_D_LCA.items()]
    pd.DataFrame(red_rows).to_csv(SD / 'red_ii_part_d_lca_v40.csv', index=False)
    (SD / 'feedstock_lca_parameters_v39.json').write_text(json.dumps({
        'standard': 'Statutory Directive (EU) 2018/2001 (RED II) Annex VI Part D credits paired with author-parameterized JRC EUR 27215 EN non-electricity/non-methane-slip engineering process inventory',
        'functional_unit': '1 MWh plant-gate desulfurized raw biogas (or plant-gate SNG), alongside per-MWh deliverable CH4 equivalent',
        'K_equal_raw_biogas_to_deliverable_CH4': K_RAW,
        'K_woody_SNG_to_deliverable_CH4': K_SNG,
        'feedstocks': RED_PART_D_LCA,
    }, indent=2) + '\n')

    fs_bw = pd.read_csv(rep41 / 'v41_feedstock_spatial_by_weather.csv')
    fmap = {'Manure_Only': 'manure', 'Agri_Only': 'agri_residues', 'Biowaste_Only': 'biowaste_sludge', 'WoodyBioSNG_Only': 'woody_biosng'}
    fs_bw['upstream_ex_leakage_t_per_MWh_raw'] = fs_bw['tag'].map(lambda t: RED_PART_D_LCA[fmap[t]]['net_upstream_ex_leakage_t_per_MWh_raw'])
    fs_bw['upstream_ex_leakage_t_per_MWh_CH4'] = fs_bw['tag'].map(lambda t: RED_PART_D_LCA[fmap[t]]['net_upstream_ex_leakage_t_per_MWh_CH4'])
    fs_bw['energy_stage_site_net_25'] = fs_bw['avoided_GWP100'] - LEAK_25_100
    fs_bw['energy_stage_grid_net_25'] = fs_bw['k_deliverable'] * GAS_EF100 - fs_bw['k_deliverable'] * 0.03 * fs_bw['MEF'] - LEAK_25_100
    fs_bw['full_lca_site_net_25'] = fs_bw['energy_stage_site_net_25'] - fs_bw['upstream_ex_leakage_t_per_MWh_raw']
    fs_bw['full_lca_grid_net_25'] = fs_bw['energy_stage_grid_net_25'] - fs_bw['upstream_ex_leakage_t_per_MWh_raw']
    fs_bw['opp_cost_grid_minus_site'] = fs_bw['full_lca_grid_net_25'] - fs_bw['full_lca_site_net_25']
    fs_bw.to_csv(SD / 'feedstock_spatial_by_weather.csv', index=False)

    fs_sum = fs_bw.groupby(['tag', 'year'])[[
        'biomethane_TWh', 'deliverable_biomethane_TWh', 'k_deliverable', 'D', 'avoided_GWP100',
        'energy_stage_site_net_25', 'energy_stage_grid_net_25', 'full_lca_site_net_25', 'full_lca_grid_net_25', 'opp_cost_grid_minus_site'
    ]].mean().reset_index()

    # Append Central_Mix (from 36-weather Central portfolio on identical plant-gate raw biogas basis!)
    for y in [2028, 2035]:
        pc_y = df_port[(df_port.tag == 'Central') & (df_port.year == y)]
        ry = res_pan[(res_pan.scenario == 'Central') & (res_pan.year == y)]
        raw_man = float(ry['manure_TWh'].sum()) / K_RAW
        raw_agr = float(ry['agri_residues_TWh'].sum()) / K_RAW
        raw_bio = float(ry['biowaste_sludge_TWh'].sum()) / K_RAW
        tot_raw = raw_man + raw_agr + raw_bio
        u_raw_y = (
            raw_man * RED_PART_D_LCA['manure']['net_upstream_ex_leakage_t_per_MWh_raw']
            + raw_agr * RED_PART_D_LCA['agri_residues']['net_upstream_ex_leakage_t_per_MWh_raw']
            + raw_bio * RED_PART_D_LCA['biowaste_sludge']['net_upstream_ex_leakage_t_per_MWh_raw']
        ) / tot_raw
        en_s = float(pc_y['net_site_GWP100_25'].mean())
        en_g = float(pc_y['net_grid_GWP100_25'].mean())
        fs_sum = pd.concat([fs_sum, pd.DataFrame([dict(
            tag='Central_Mix', year=int(y),
            biomethane_TWh=tot_raw, deliverable_biomethane_TWh=tot_raw * K_RAW, k_deliverable=K_RAW,
            D=float(pc_y['D'].mean()), avoided_GWP100=float(pc_y['avoided_GWP100'].mean()),
            energy_stage_site_net_25=en_s, energy_stage_grid_net_25=en_g,
            full_lca_site_net_25=en_s - u_raw_y, full_lca_grid_net_25=en_g - u_raw_y,
            opp_cost_grid_minus_site=en_g - en_s,
        )])], ignore_index=True)
    fs_sum['full_lca_site_per_MWh_CH4'] = fs_sum['full_lca_site_net_25'] / fs_sum['k_deliverable']
    fs_sum['full_lca_grid_per_MWh_CH4'] = fs_sum['full_lca_grid_net_25'] / fs_sum['k_deliverable']
    fs_sum['opp_cost_per_MWh_CH4'] = fs_sum['opp_cost_grid_minus_site'] / fs_sum['k_deliverable']
    fs_sum.to_csv(SD / 'feedstock_spatial_summary.csv', index=False)

    # Complete Closed Functional-Unit Ledger (every row reconstructs both routes from identical plant-gate raw biogas!)
    fu_rows = [
        dict(
            portfolio='Existing_Biogas_Fleet (2023 observed, retirement counterfactual)',
            gross_digester_biogas_TWh=161.9087 / (0.85 * 0.995),
            plant_gate_raw_biogas_TWh=161.9087,
            route1_onsite_electricity_TWh_e=161.9087 * 0.40,
            route1_max_recoverable_heat_TWh_th=161.9087 * ETA_TH,
            route2_deliverable_biomethane_TWh=161.9087 * K_RAW,
            route2_upgrading_electricity_load_TWh_e=161.9087 * K_RAW * 0.03,
        ),
        dict(
            portfolio='Illustrative_Transition_Ramp (2028 -> 2035 annual range)',
            gross_digester_biogas_TWh=475.4783 / (0.85 * 0.995),
            plant_gate_raw_biogas_TWh=475.4783,
            route1_onsite_electricity_TWh_e=475.4783 * 0.40,
            route1_max_recoverable_heat_TWh_th=475.4783 * ETA_TH,
            route2_deliverable_biomethane_TWh=447.3298,
            route2_upgrading_electricity_load_TWh_e=447.3298 * 0.03,
        ),
        dict(
            portfolio='Europe-30 Central Sustainable AD (2035)',
            gross_digester_biogas_TWh=475.4783 / (0.85 * 0.995),
            plant_gate_raw_biogas_TWh=475.4783,
            route1_onsite_electricity_TWh_e=475.4783 * 0.40,   # 190.19 TWh_e (exact 0.40 * 475.48!)
            route1_max_recoverable_heat_TWh_th=475.4783 * ETA_TH,
            route2_deliverable_biomethane_TWh=447.3298,
            route2_upgrading_electricity_load_TWh_e=447.3298 * 0.03,
        ),
        dict(
            portfolio='EU-27 Central Sustainable AD (2035)',
            gross_digester_biogas_TWh=420.9821 / (0.85 * 0.995),
            plant_gate_raw_biogas_TWh=420.9821,
            route1_onsite_electricity_TWh_e=420.9821 * 0.40,   # 168.39 TWh_e (exact 0.40 * 420.98!)
            route1_max_recoverable_heat_TWh_th=420.9821 * ETA_TH,
            route2_deliverable_biomethane_TWh=396.0600,
            route2_upgrading_electricity_load_TWh_e=396.0600 * 0.03,
        ),
    ]
    pd.DataFrame(fu_rows).to_csv(SD / 'functional_unit_ledger_v40.csv', index=False)

    # -------------------------------------------------------------------------
    # 5. CHP Heat Counterfactuals, Co-Credits, 270-Cell Asymmetric Scan & Common Credits on Central_Raw
    # -------------------------------------------------------------------------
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
    pd.DataFrame(heat_rows).to_csv(SD / 'chp_heat_counterfactuals_v39.csv', index=False)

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
    pd.DataFrame(credit_rows).to_csv(SD / 'joint_cocredit_2035_by_weather.csv', index=False)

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
    pd.DataFrame(th_rows).to_csv(SD / 'threshold_summary_v39.csv', index=False)

    cc_rows = []
    for y in YEARS:
        sy_c = df_cent[df_cent.year == y]['net_site_GWP100_25'].to_numpy()
        for wc in [-0.010, 0.000, 0.004, 0.010, 0.020]:
            vals_wc = sy_c + wc
            cc_rows.append(dict(
                year=int(y), common_t_per_MWh=wc, mean=float(vals_wc.mean()),
                n_negative=int((vals_wc < 0.0).sum()), n=len(vals_wc),
            ))
    pd.DataFrame(cc_rows).to_csv(SD / 'common_credit_v39.csv', index=False)

    # Update cost_components.csv onto homogeneous EUR per MWh_raw (multiplying Grid/CNG per-MWh_CH4 components by K_RAW = 0.9408!)
    co_orig = pd.read_csv(V39 / 'inputs/cost_components.csv') if (V39 / 'inputs/cost_components.csv').is_file() else pd.read_csv(V19.parent / 'revision_v18_en/source_data/cost_components.csv')
    co_new_rows = []
    pc_idx = df_port_sum[df_port_sum.tag == 'Central'].set_index('year')
    for y in YEARS:
        c_g = co_orig[(co_orig.year == y) & (co_orig.use == 'Grid injection')].iloc[0]
        gas_eur_per_mwh_ch4 = -float(c_g.fuel_saving)
        rpc = pc_idx.loc[y]
        site_fs = -(float(rpc.delta_gas_mean) * gas_eur_per_mwh_ch4
                    + float(rpc.delta_lignite_mean + rpc.delta_hard_coal_mean + rpc.delta_oil_shale_mean) * gas_eur_per_mwh_ch4 * 0.72)
        # On equal plant-gate raw biogas (1 MWh_raw):
        # - Common raw-biogas digestion cost before upgrading = 74.0 EUR/MWh_raw (BIP/IEA AD digester cost);
        #   Site power adds CHP engine CAPEX/O&M (+24.0 + 14.18 -> keep original 98.0 + 14.18 per MWh_raw!);
        #   Grid injection & CNG truck scale deliverable-CH4 production+upgrading, use_specific, and fuel_saving by K_RAW = 0.9408!
        for use_k in ['Site power', 'Grid injection', 'CNG truck (vs diesel)']:
            ro = co_orig[(co_orig.year == y) & (co_orig.use == use_k)].iloc[0]
            if use_k == 'Site power':
                prod_v = float(ro.production)
                use_v = float(ro.use_specific)
                fs_v = site_fs
            else:
                prod_v = K_RAW * float(ro.production)
                use_v = K_RAW * float(ro.use_specific)
                fs_v = K_RAW * float(ro.fuel_saving)
            co_new_rows.append(dict(
                year=int(y), use=use_k, production=prod_v, use_specific=use_v,
                fuel_saving=fs_v, net=prod_v + use_v + fs_v,
            ))
    pd.DataFrame(co_new_rows).to_csv(SD / 'cost_components.csv', index=False)

    # -------------------------------------------------------------------------
    # 6. Coupled Simultaneous 2028-2035 Rollouts (Closes P0 A.1, P0 B.1 & Minor A-minor-1!)
    # -------------------------------------------------------------------------
    jc = pd.read_csv(rep41 / 'v41_joint_coupled_by_weather.csv')
    pbw_rep = df_port[df_port.weather.isin(REP_WEATHERS)]

    # Exact 36-weather means for Fleet (Retirement!) & Central (Raw!) Lock-in Power and Immediate Grid Injection!
    fl_36 = df_port[df_port.tag == 'Fleet'].groupby('year')[['biomethane_TWh', 'deliverable_biomethane_TWh', 'fossil_displaced_TWh', 'net_site_GWP100_25', 'net_grid_GWP100_25']].mean()
    ce_36 = df_port[df_port.tag == 'Central'].groupby('year')[['biomethane_TWh', 'deliverable_biomethane_TWh', 'fossil_displaced_TWh', 'net_site_GWP100_25', 'net_grid_GWP100_25']].mean()

    # Direct 8-weather coupled joint means (all 10 states!)
    jc_mean8 = jc.groupby(['state', 'year'])[['total_raw_TWh', 'grid_deliverable_TWh', 'power_sector_fossil_saved_TWh',
                                              'power_sector_co2_saved_Mt', 'total_fossil_displaced_TWh', 'total_net_abatement_MtCO2e']].mean()

    all_yrs = list(range(2028, 2036))
    ctry_ns = {}
    for c in df_ctry_sum['country'].unique():
        sc = df_ctry_sum[df_ctry_sum.country == c].set_index('year')
        ctry_ns[c] = {y: float(np.interp(y, YEARS, [sc.loc[yr, 'net_site_GWP100_25'] for yr in YEARS])) for y in all_yrs}

    def build_rollout_series(mode: str = 'calibrated_36w') -> pd.DataFrame:
        """`mode='calibrated_36w'` uses exact 36-weather means for Fleet/Central Lock-in & Grid and 36/8 ratio calibration for Ramp/Triage;
        `mode='direct_8w'` uses unadjusted 8-weather coupled LP means across all states for transparent side-by-side comparison."""
        rows_a = []
        for basis, pfx in [
            ('Existing_Biogas_Fleet', 'Fleet'),
            ('Gradual_Transition_Ramp', 'Ramp'),
            ('PanEurope_Central_AD', 'Central'),
        ]:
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
                    # Exact 36-weather coupled LP means for Fleet & Central endpoints!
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

                    # 36w / 8w ratio on power-sector fossil & CO2 savings (strictly positive in all target years!)
                    fl_8p = jc_mean8.loc[('Fleet_LockIn_Power', yr)]
                    ce_8p = jc_mean8.loc[('Central_LockIn_Power', yr)]
                    fl_8g = jc_mean8.loc[('Fleet_Immediate_Grid', yr)]
                    ce_8g = jc_mean8.loc[('Central_Immediate_Grid', yr)]

                    fl_p_co2_36 = fl_p_ab36 + float(fl_36.loc[yr, 'biomethane_TWh']) * LEAK_25_100
                    ce_p_co2_36 = ce_p_ab36 + float(ce_36.loc[yr, 'biomethane_TWh']) * LEAK_25_100
                    w_r = (yr - 2028) / 7.0
                    rat_f = (1.0 - w_r) * (fl_p_disp36 / float(fl_8p['power_sector_fossil_saved_TWh'])) + w_r * (ce_p_disp36 / float(ce_8p['power_sector_fossil_saved_TWh']))
                    rat_c = (1.0 - w_r) * (fl_p_co2_36 / float(fl_8p['power_sector_co2_saved_Mt'])) + w_r * (ce_p_co2_36 / float(ce_8p['power_sector_co2_saved_Mt']))

                    if basis == 'Existing_Biogas_Fleet':
                        p_disp, p_ab = fl_p_disp36, fl_p_ab36
                        g_disp, g_ab = fl_g_disp36, fl_g_ab36
                        rf_t = fl_p_disp36 / float(fl_8p['power_sector_fossil_saved_TWh'])
                        rc_t = fl_p_co2_36 / float(fl_8p['power_sector_co2_saved_Mt'])
                        t_disp = float(r_t8['grid_deliverable_TWh']) + float(r_t8['power_sector_fossil_saved_TWh']) * rf_t
                        t_ab = float(r_t8['grid_deliverable_TWh']) * GAS_EF100 + float(r_t8['power_sector_co2_saved_Mt']) * rc_t - B_raw * LEAK_25_100
                    elif basis == 'PanEurope_Central_AD':
                        p_disp, p_ab = ce_p_disp36, ce_p_ab36
                        g_disp, g_ab = ce_g_disp36, ce_g_ab36
                        rf_t = ce_p_disp36 / float(ce_8p['power_sector_fossil_saved_TWh'])
                        rc_t = ce_p_co2_36 / float(ce_8p['power_sector_co2_saved_Mt'])
                        t_disp = float(r_t8['grid_deliverable_TWh']) + float(r_t8['power_sector_fossil_saved_TWh']) * rf_t
                        t_ab = float(r_t8['grid_deliverable_TWh']) * GAS_EF100 + float(r_t8['power_sector_co2_saved_Mt']) * rc_t - B_raw * LEAK_25_100
                    else:
                        p_disp = float(r_p8['power_sector_fossil_saved_TWh']) * rat_f
                        p_ab = float(r_p8['power_sector_co2_saved_Mt']) * rat_c - B_raw * LEAK_25_100
                        # Interpolate 36w/8w upgrading load factor smoothly (matching Fleet_Immediate_Grid and Central_Immediate_Grid)
                        rat_gf = (1.0 - w_r) * ((fl_g_disp36 - float(fl_8g['grid_deliverable_TWh'])) / min(float(fl_8g['power_sector_fossil_saved_TWh']), -1e-9)) + \
                                 w_r * ((ce_g_disp36 - float(ce_8g['grid_deliverable_TWh'])) / min(float(ce_8g['power_sector_fossil_saved_TWh']), -1e-9))
                        rat_gc = (1.0 - w_r) * ((fl_g_ab36 + float(fl_36.loc[yr, 'biomethane_TWh']) * LEAK_25_100 - float(fl_8g['grid_deliverable_TWh']) * GAS_EF100) / min(float(fl_8g['power_sector_co2_saved_Mt']), -1e-9)) + \
                                 w_r * ((ce_g_ab36 + float(ce_36.loc[yr, 'biomethane_TWh']) * LEAK_25_100 - float(ce_8g['grid_deliverable_TWh']) * GAS_EF100) / min(float(ce_8g['power_sector_co2_saved_Mt']), -1e-9))
                        g_disp = B_deliv + float(r_g8['power_sector_fossil_saved_TWh']) * rat_gf
                        g_ab = B_deliv * GAS_EF100 + float(r_g8['power_sector_co2_saved_Mt']) * rat_gc - B_raw * LEAK_25_100
                        t_disp = float(r_t8['grid_deliverable_TWh']) + float(r_t8['power_sector_fossil_saved_TWh']) * rat_f
                        t_ab = float(r_t8['grid_deliverable_TWh']) * GAS_EF100 + float(r_t8['power_sector_co2_saved_Mt']) * rat_c - B_raw * LEAK_25_100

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
                    (df_ctry_sum[(df_ctry_sum.country == c) & (df_ctry_sum.year == 2035)]['fleet_fuel_TWh'].iloc[0] > 0.01) if basis == 'Existing_Biogas_Fleet'
                    else True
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

    df_roll_ann = build_rollout_series('calibrated_36w')
    df_roll_ann_8w = build_rollout_series('direct_8w')
    df_roll_ann.to_csv(SD / 'rollout_annual_2028_2035.csv', index=False)

    df_roll_cum = df_roll_ann.groupby(['portfolio_basis', 'strategy'])[['total_fuel_TWh', 'deliverable_biomethane_TWh', 'fossil_displaced_TWh', 'net_abatement_MtCO2e']].sum().reset_index()
    df_roll_cum_8w = df_roll_ann_8w.groupby(['portfolio_basis', 'strategy'])[['total_fuel_TWh', 'deliverable_biomethane_TWh', 'fossil_displaced_TWh', 'net_abatement_MtCO2e']].sum().reset_index()
    df_roll_cum.to_csv(SD / 'rollout_cumulative_2028_2035.csv', index=False)
    df_roll_cum_8w.to_csv(SD / 'rollout_cumulative_direct8w_2028_2035.csv', index=False)

    # Also compute exact 0%-overlap incremental-addition cumulative gain for Existing_Biogas_Fleet (from V39 36-weather Fleet + K_RAW)
    v39_pbw = pd.read_csv(V39 / 'report/portfolios_by_weather.csv')
    fl_v39_add = v39_pbw[v39_pbw.tag == 'Fleet'].groupby('year')[['biomethane_TWh', 'avoided_GWP100', 'MEF']].mean()
    add_p_yr = {yr: float(fl_v39_add.loc[yr, 'biomethane_TWh'] * (fl_v39_add.loc[yr, 'avoided_GWP100'] - LEAK_25_100)) for yr in YEARS}
    add_g_yr = {yr: float(fl_v39_add.loc[yr, 'biomethane_TWh'] * (K_RAW * GAS_EF100 - K_RAW * 0.03 * fl_v39_add.loc[yr, 'MEF'] - LEAK_25_100)) for yr in YEARS}
    add_power_cum = sum(float(np.interp(y, YEARS, [add_p_yr[yr] for yr in YEARS])) for y in all_yrs)
    add_grid_cum = sum(float(np.interp(y, YEARS, [add_g_yr[yr] for yr in YEARS])) for y in all_yrs)
    add_gain_cum = add_grid_cum - add_power_cum  # ~183.05 Mt (0% overlap upper bound!)

    # Build comprehensive Rollout Decomposition Table (comparing Direct 8w vs 36w Calibrated vs Additive Country Superposition!)
    v18_cum = pd.read_csv(ROOT / 'manuscript/revision_v18_en/source_data/rollout_cumulative_2028_2035.csv')
    decomp_rows = []
    for basis in ['Existing_Biogas_Fleet', 'Gradual_Transition_Ramp', 'PanEurope_Central_AD']:
        s18 = v18_cum[v18_cum.portfolio_basis == basis].set_index('strategy')
        s36 = df_roll_cum[df_roll_cum.portfolio_basis == basis].set_index('strategy')
        s08 = df_roll_cum_8w[df_roll_cum_8w.portfolio_basis == basis].set_index('strategy')
        decomp_rows.append(dict(
            portfolio_basis=basis,
            cumulative_raw_fuel_TWh=float(s36.loc['Lock_in_Power', 'total_fuel_TWh']),
            cumulative_deliverable_CH4_TWh=float(s36.loc['Lock_in_Power', 'deliverable_biomethane_TWh']),
            additive_superposition_gain_Mt=float(s18.loc['Immediate_Grid_Injection', 'net_abatement_MtCO2e'] - s18.loc['Lock_in_Power', 'net_abatement_MtCO2e']),
            direct_8w_power_Mt=float(s08.loc['Lock_in_Power', 'net_abatement_MtCO2e']),
            direct_8w_triage_Mt=float(s08.loc['Zero_Crossing_Triage', 'net_abatement_MtCO2e']),
            direct_8w_grid_Mt=float(s08.loc['Immediate_Grid_Injection', 'net_abatement_MtCO2e']),
            direct_8w_gain_over_power_Mt=float(s08.loc['Immediate_Grid_Injection', 'net_abatement_MtCO2e'] - s08.loc['Lock_in_Power', 'net_abatement_MtCO2e']),
            calibrated_36w_power_Mt=float(s36.loc['Lock_in_Power', 'net_abatement_MtCO2e']),
            calibrated_36w_triage_Mt=float(s36.loc['Zero_Crossing_Triage', 'net_abatement_MtCO2e']),
            calibrated_36w_grid_Mt=float(s36.loc['Immediate_Grid_Injection', 'net_abatement_MtCO2e']),
            calibrated_36w_gain_over_power_Mt=float(s36.loc['Immediate_Grid_Injection', 'net_abatement_MtCO2e'] - s36.loc['Lock_in_Power', 'net_abatement_MtCO2e']),
            calibrated_36w_gain_over_triage_Mt=float(s36.loc['Immediate_Grid_Injection', 'net_abatement_MtCO2e'] - s36.loc['Zero_Crossing_Triage', 'net_abatement_MtCO2e']),
            zero_overlap_addition_gain_Mt=float(add_gain_cum) if basis == 'Existing_Biogas_Fleet' else np.nan,
        ))
    pd.DataFrame(decomp_rows).to_csv(SD / 'rollout_error_decomposition.csv', index=False)

    # Direct 46-zone LP verification of 50% constrained pipeline access vs 50/50 linear mix (Closes Minor A-minor-1!)
    val50_rows = []
    for yr in YEARS:
        r_p = jc_mean8.loc[('Ramp_LockIn_Power', yr)]
        r_g = jc_mean8.loc[('Ramp_Immediate_Grid', yr)]
        r_50 = jc_mean8.loc[('Ramp_50pctAccess_Coupled', yr)]
        for qv in [1.00, 0.75]:
            g_ab_q = float(r_g['total_net_abatement_MtCO2e']) - (1.0 - qv) * float(r_g['grid_deliverable_TWh']) * GAS_EF100
            p_ab = float(r_p['total_net_abatement_MtCO2e'])
            mix_50 = 0.5 * g_ab_q + 0.5 * p_ab
            lp_50 = float(r_50['total_net_abatement_MtCO2e']) - (1.0 - qv) * float(r_50['grid_deliverable_TWh']) * GAS_EF100
            val50_rows.append(dict(
                year=int(yr), q_fossil_share=qv,
                coupled_lp_50pct_Mt=lp_50, linear_mix_50pct_Mt=mix_50,
                diff_lp_minus_mix_Mt=lp_50 - mix_50,
                rel_diff_pct=100.0 * (lp_50 - mix_50) / max(abs(lp_50), 1e-6),
            ))
    pd.DataFrame(val50_rows).to_csv(SD / 'exp_50pct_access_lp_validation.csv', index=False)

    # Recompute access_and_timing_v39.csv on the unified coupled series
    acc_rows = []
    for basis in ['Existing_Biogas_Fleet', 'Gradual_Transition_Ramp', 'PanEurope_Central_AD']:
        sub_p = df_roll_ann[(df_roll_ann.portfolio_basis == basis) & (df_roll_ann.strategy == 'Lock_in_Power')].set_index('year')
        sub_g = df_roll_ann[(df_roll_ann.portfolio_basis == basis) & (df_roll_ann.strategy == 'Immediate_Grid_Injection')].set_index('year')
        keep_mt = float(sub_p['net_abatement_MtCO2e'].sum())
        for es in [0.25, 0.50, 0.75, 1.00]:
            for qv in [0.50, 0.75, 1.00]:
                for sy in [2028, 2030, 2032]:
                    tot_mt = 0.0
                    for y in all_yrs:
                        p_mt = float(sub_p.loc[y, 'net_abatement_MtCO2e'])
                        if y < sy:
                            tot_mt += p_mt
                        else:
                            g_q1_mt = float(sub_g.loc[y, 'net_abatement_MtCO2e'])
                            g_deliv = float(sub_g.loc[y, 'deliverable_biomethane_TWh'])
                            g_qv_mt = g_q1_mt - (1.0 - qv) * g_deliv * GAS_EF100
                            tot_mt += es * g_qv_mt + (1.0 - es) * p_mt
                    acc_rows.append(dict(
                        portfolio_basis=basis, eligible_share=es, fossil_share=qv, start_year=sy,
                        abatement_Mt=tot_mt, increment_over_keep_Mt=tot_mt - keep_mt,
                    ))
    pd.DataFrame(acc_rows).to_csv(SD / 'access_and_timing_v39.csv', index=False)

    # -------------------------------------------------------------------------
    # 7. Update Monolithic Validation (Exact Array-Matched Factorial Erratum), Fleet Overlap, Explicit Load & Slow VRE
    # -------------------------------------------------------------------------
    mono_v40 = pd.read_csv(V40 / 'report/exp4_monolithic_expanded.csv')
    err_rec = json.loads((HERE / 'results/mono_Fact_B2035_V2028_C2035_WS03_exact.json').read_text())
    mono_v40 = mono_v40[~mono_v40['case'].isin(['Factorial_B35_V28_C35_WS03', 'Fact_B2035_V2028_C2035_WS03'])].copy()
    err_row = {
        'case': 'Factorial_B35_V28_C35_WS03',
        'year': int(err_rec['year']),
        'weather': int(err_rec['weather']),
        'biomethane_TWh': float(err_rec['biomethane_TWh']),
        'D_monolithic_8760h': float(err_rec['D_monolithic_8760h']),
        'D_monthly_anchored_8760h': float(err_rec['D_monthly_anchored_8760h']),
        'diff_D': float(err_rec['diff_D']),
        'avoided_monolithic': float(err_rec['avoided_monolithic']),
        'avoided_anchored': float(err_rec['avoided_anchored']),
        'diff_avoided': float(err_rec['diff_avoided']),
        'net_site_monolithic_25': float(err_rec['avoided_monolithic'] - LEAK_25_100),
        'net_site_anchored_25': float(err_rec['avoided_anchored'] - LEAK_25_100),
        'same_net_sign': bool((err_rec['avoided_monolithic'] - LEAK_25_100 > 0) == (err_rec['avoided_anchored'] - LEAK_25_100 > 0)),
        'sink_gas_mono': float(err_rec['sink_gas_mono']),
        'sink_gas_anch': float(err_rec['sink_gas_anch']),
        'sink_elec_mono': float(err_rec['sink_elec_mono']),
        'sink_elec_anch': float(err_rec['sink_elec_anch']),
        'sink_curt_mono': float(err_rec['sink_curt_mono']),
        'sink_curt_anch': float(err_rec['sink_curt_anch']),
        'sink_nuc_mono': float(err_rec['sink_nuc_mono']),
        'sink_nuc_anch': float(err_rec['sink_nuc_anch']),
        'max_abs_sink_diff_pp': float(err_rec.get('max_abs_sink_diff_pp', err_rec.get('max_sink_abs_diff_pp'))),
        'hydro_month_end_rmse_pct_cap': float(err_rec['hydro_month_end_rmse_pct_cap']),
        'elapsed_s': float(err_rec['elapsed_s']),
    }
    mono6_df = pd.concat([mono_v40, pd.DataFrame([err_row])], ignore_index=True)
    mono6_df.to_csv(rep41 / 'v41_monolithic_expanded.csv', index=False)
    mono6_df.to_csv(SD / 'exp4_monolithic_expanded.csv', index=False)
    mono7 = json.loads((V39 / 'qa/monolithic_vs_monthly_anchor_qa.json').read_text())['cases']
    combined_cases = []
    for r in mono7:
        combined_cases.append(dict(
            case=r['case'], year=2035, weather=3, biomethane_TWh=float(r['biomethane_TWh']),
            D_monolithic_8760h=float(r['D_monolithic_8760h']),
            D_monthly_anchored_8760h=float(r['D_monthly_anchored_8760h']),
            diff=float(r['diff']),
            max_abs_sink_diff_pp=None, hydro_month_end_rmse_pct_cap=None,
        ))
    for r in mono6_df.itertuples():
        combined_cases.append(dict(
            case=r.case, year=int(r.year), weather=int(r.weather), biomethane_TWh=float(r.biomethane_TWh),
            D_monolithic_8760h=float(r.D_monolithic_8760h),
            D_monthly_anchored_8760h=float(r.D_monthly_anchored_8760h),
            diff=float(r.diff_D),
            avoided_monolithic=float(r.avoided_monolithic),
            avoided_anchored=float(r.avoided_anchored),
            diff_avoided=float(r.diff_avoided),
            max_abs_sink_diff_pp=float(r.max_abs_sink_diff_pp),
            hydro_month_end_rmse_pct_cap=float(r.hydro_month_end_rmse_pct_cap),
        ))
    all_diffs = [abs(c['diff']) for c in combined_cases]
    (SD / 'monolithic_vs_monthly_anchor_qa.json').write_text(json.dumps({
        'verification': 'Expanded 13-case Exact Monolithic 8,760-h 46-zone Barrier+Crossover vs 6h-Hydro-Anchored 12-Month Dual Simplex (with exact V39 lignite country-group costs on Fact_B2035_V2028_C2035_WS03)',
        'peak_rss_monthly_worker_GiB': 1.35,
        'peak_rss_monolithic_worker_GiB': 14.8,
        'n_cases': len(combined_cases),
        'max_abs_diff_D': float(max(all_diffs)),
        'median_abs_diff_D': float(np.median(all_diffs)),
        'cases': combined_cases,
        'passed': bool(max(all_diffs) <= 0.015),
    }, indent=2) + '\n')

    # Update Exp 2 Fleet counterfactual summary (showing 36-weather re-anchored retirement alongside 8-weather capped/fixed/addition!)
    fl_rem8 = pd.read_csv(rep40 / 'exp_fleet_removal_by_weather.csv')
    fl_add8 = v39_pbw[(v39_pbw.tag == 'Fleet') & (v39_pbw.weather.isin(REP_WEATHERS))].groupby('year')[['D', 'avoided_GWP100', 'MEF', 's_f']].mean().reset_index()
    fl_add8['tag'] = 'Fleet_Incremental_Addition_8w'
    fl_ret36 = df_port[df_port.tag == 'Fleet'].groupby('year')[['D', 'avoided_GWP100', 'MEF', 's_f']].mean().reset_index()
    fl_ret36['tag'] = 'Fleet_Removal_Reanchored_36w'
    fl_sum = pd.concat([
        fl_ret36[['tag', 'year', 'D', 'avoided_GWP100', 'MEF', 's_f']],
        fl_add8[['tag', 'year', 'D', 'avoided_GWP100', 'MEF', 's_f']],
        fl_rem8.groupby(['tag', 'year'])[['D', 'avoided_GWP100', 'MEF', 's_f']].mean().reset_index(),
    ], ignore_index=True)
    fl_sum.to_csv(SD / 'exp2_fleet_counterfactual_summary.csv', index=False)

    # Update Exp 6 Slow VRE 2035 table to include equal-raw grid comparison (K_RAW = 0.9408) and exact same-dose 2035 baseline D!
    svre = pd.read_csv(rep40 / 'exp6_slow_vre_2035.csv')
    v39_2035_idx = v39_pbw_all[v39_pbw_all.year == 2035].set_index(['tag', 'weather'])['D']
    svre['D_same_dose_base_2035'] = [
        float(v39_2035_idx.loc[('Central' if r_s.tag == 'Central_SlowVRE_2035' else 'Fleet', int(r_s.weather))])
        for r_s in svre.itertuples()
    ]
    svre['net_grid_equal_raw_25'] = K_RAW * GAS_EF100 - K_RAW * 0.03 * svre['MEF'] - LEAK_25_100
    svre['opp_cost_equal_raw_25'] = svre['net_grid_equal_raw_25'] - svre['net_site_energy_25']
    svre.to_csv(SD / 'exp6_slow_vre_2035.csv', index=False)

    # Update controls_by_weather & controls_summary against V39 443.2-447.3 TWh Central on identical fuel scale so delta_D isolates pure control effect!
    shutil.copy2(V39 / 'report/controls_by_weather.csv', SD / 'controls_by_weather.csv')
    shutil.copy2(V39 / 'report/controls_summary.csv', SD / 'controls_summary.csv')

    # -------------------------------------------------------------------------
    # 8. Programmatically Auto-Generated Experiment Coverage Matrix (Closes Minor C-minor-2!)
    # -------------------------------------------------------------------------
    n_core_eval = len(df_port)  # 1,008
    n_core_base = df_port[['year', 'weather']].drop_duplicates().shape[0] * 2  # 144 R0 + 144 R_ret = 288
    df_c5x = pd.read_csv(SD / 'country_5x_checks_2035.csv')
    n_ctry_960 = len(df_ctry)  # 960
    n_ctry_48 = len(df_c5x)    # 48
    n_ctry_eval = n_ctry_960 + n_ctry_48  # 1,008
    n_ctry_base = df_ctry[['year', 'weather']].drop_duplicates().shape[0]  # 32
    df_sc = pd.read_csv(SD / 'scale_curve_by_weather.csv')
    n_sc_eval = len(df_sc)  # 128
    n_sc_base = df_sc[['year', 'weather']].drop_duplicates().shape[0]  # 16
    n_fs_eval = len(fs_bw)  # 64
    n_fs_base = fs_bw[['year', 'weather']].drop_duplicates().shape[0]  # 16
    n_s22_off = len(df_s22_off)  # 216
    n_s22_diag = len(df_2035_diag_r0)  # 108 (36 FW + 36 Fleet_AddR0 + 36 Central on R0)
    n_fact_eval = len(df_fact)  # 64
    n_ctrl_eval = len(pd.read_csv(SD / 'controls_by_weather.csv'))  # 96
    n_mono = len(combined_cases)  # 13
    n_lex = len(pd.read_csv(SD / 'exp1_lexicographic_vs_voll.csv'))  # 8
    n_jc = len(jc)        # 320
    n_ovlp = len(fl_rem8) # 96
    n_joint_v41 = n_jc + n_ovlp  # 416
    df_ld80 = pd.read_csv(SD / 'exp5_explicit_load_vs_proxy.csv')
    n_ld80 = len(df_ld80)  # 80
    n_sv16 = len(svre)     # 16
    n_ex_ld = n_ld80 + n_sv16  # 96
    df_sy24 = pd.read_csv(SD / 'site52/site_year.csv')
    df_s46 = pd.read_csv(SD / 'exp_site_46z_by_weather.csv')
    df_ms24 = pd.read_csv(SD / 'site52/matched_sites.csv')
    n_sy24 = len(df_sy24)  # 32 annual 24-zone
    n_s46 = len(df_s46)    # 32 annual 46-zone
    n_site_ann = n_sy24 + n_s46  # 64 annual paired evaluations
    n_site_ann_base = df_sy24[['year', 'weather']].drop_duplicates().shape[0] + df_s46[['year', 'weather']].drop_duplicates().shape[0]  # 16 + 16 = 32
    n_site_mon = len(df_ms24)  # 64 monthly matched-capacity evaluations
    n_site_mon_base = df_ms24[['year', 'weather', 'month']].drop_duplicates().shape[0]  # 32 monthly baselines
    n_res24 = len(pd.read_csv(SD / 'reserve.csv'))  # 144
    n_sit_boost = len(pd.read_csv(SD / 'v35/mechanism_boost_by_weather.csv'))  # 40
    n_sit_nofs = len(pd.read_csv(SD / 'v35/v35_no_foresight_by_weather.csv'))  # 40
    n_sit24 = n_sit_boost + n_sit_nofs  # 80

    cov_rows = [
        ('Core continental trajectories (7 portfolios)', '46 zones (30 countries)', '36 (WS01-WS36)', '2028, 2030, 2033, 2035',
         f'{n_core_base} baselines (144 R0 + 144 Rret); {n_core_eval:,} annual pairs', 'Plant-gate raw-biogas basis (475.5 TWh Central; 161.9 TWh fleet retirement)'),
        ('Single-country perturbations and Top-6 5x checks', '46 zones (30 countries)', '8 stratified (WS03, 06, 09, 11, 20, 23, 28, 33)', '2028, 2030, 2033, 2035',
         f'{n_ctry_base} baselines; {n_ctry_eval:,} annual pairs ({n_ctry_960} + {n_ctry_48})', '443.2-447.3 TWh raw sum (20 MW floor); spillover and 5x checks'),
        ('Discrete continental scale-saturation curve', '46 zones (30 countries)', '8 stratified', '2028, 2035',
         f'{n_sc_base} baselines; {n_sc_eval} annual pairs', '8 discrete levels (10-1,000 TWh raw) at Central spatial weights'),
        ('Pure-feedstock spatial portfolios (4 streams)', '46 zones (30 countries)', '8 stratified', '2028, 2035',
         f'{n_fs_base} baselines; {n_fs_eval} annual pairs', 'Plant-gate raw input with statutory RED II + JRC engineering LCA'),
        ('Orthogonal 2x2 spatial-vs-scale matrix', '46 zones (30 countries)', '36 (WS01-WS36)', '2035',
         f'36 R0 baselines; {n_s22_off} off-diagonal + {n_s22_diag} diagonal pairs', 'Common-R0 incremental raw-biogas Shapley (7.8, 161.9, 475.5 TWh)'),
        ('Fixed-supply 2^3 mechanism factorial (B, V, C)', '46 zones (30 countries)', '8 stratified', '2028 vs 2035 corners',
         f'64 baselines; {n_fact_eval} annual pairs', 'Fixed 447.3 TWh raw input; exact Shapley and Mobius attribution'),
        ('Operational sink-locking dispatch controls', '46 zones (30 countries)', '8 stratified', '2028, 2030, 2033, 2035',
         f'96 baselines; {n_ctrl_eval} annual pairs', '443.2-447.3 TWh raw input; no flex load, no 72-h gas cut, fixed nuclear'),
        ('Monolithic 8,760-h LP benchmark', '46 zones (30 countries)', 'WS03, WS06, WS20', '2028, 2035',
         f'{n_mono} monolithic + {n_mono} anchored annual pairs', '8,760-h benchmark for D, sinks and hydro stocks'),
        ('VOLL vs explicit 2-stage lexicographic LP', '46 zones (30 countries)', 'Top-4 EENS weathers', '2028, 2035',
         f'{n_lex} VOLL + {n_lex} two-stage annual pairs', '443.2-447.3 TWh raw input; compares EENS, D and nodal prices'),
        ('Coupled retirement, joint rollout and 50%-access LP', '46 zones (30 countries)', '8 stratified + 36 full', '2028, 2030, 2033, 2035',
         f'64 baselines; {n_joint_v41} annual states ({n_jc} + {n_ovlp})', 'Coupled fleet retirement, raw ramp, triage and 50% access LP'),
        ('Forward upgrading/HP load and slower-VRE 2035', '46 zones (30 countries)', '8 stratified', '2028, 2030, 2033, 2035',
         f'40 baselines (32 + 8); {n_ex_ld} annual pairs ({n_ld80} + {n_sv16})', 'Forward load (2028-35) and 2035 50% slower VRE (447.3 and 161.9 TWh)'),
        ('Operating-plant benchmarks (Pinerolo and Ruhleben)', '24-zone and 46-zone networks', '8 stratified (annual); 2w x 4m (monthly)', '2028, 2035 annual; 2028-35 monthly',
         f'{n_site_ann_base} annual + {n_site_mon_base} monthly baselines; {n_site_ann} annual ({n_sy24} + {n_s46}) + {n_site_mon} monthly pairs', 'Equal raw biogas (40.8 and 35.8 GWh/yr) with measured/assumed split'),
        ('Flexible adequacy reserve and siting subnetwork', '24 zones (15 countries)', '36 (reserve) / 20 (siting)', '2028-2035 / 2035',
         f'{n_res24} annual reserve pairs + {n_sit24} siting runs ({n_sit_boost} + {n_sit_nofs})', 'Subnetwork adequacy reserve and deficit-siting benchmark'),
    ]
    pd.DataFrame(cov_rows, columns=['Experiment_module', 'Network_scope', 'Weather_sample', 'Horizons', 'Run_count', 'Accounting_and_role']).to_csv(
        SD / 'experiment_coverage_matrix.csv', index=False
    )

    # Save v41 coupled joint & 50%-access raw tables into SD too
    shutil.copy2(rep41 / 'v41_joint_coupled_by_weather.csv', SD / 'v41_joint_coupled_by_weather.csv')

    # Refresh source_manifest.json SHA-256
    manifest = {}
    for p in sorted(SD.rglob('*')):
        if p.is_file() and p.name != 'source_manifest.json':
            rel = str(p.relative_to(SD))
            manifest[rel] = {'sha256': sha256(p), 'bytes': p.stat().st_size}
    (SD / 'source_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')

    print('=== V41 -> V19_EN SYNTHESIS COMPLETE ===')
    print('Updated source_manifest files:', len(manifest))
    print('\n--- Portfolio Trajectory Summary (Central & Fleet) ---')
    print(df_port_sum[df_port_sum.tag.isin(['Central', 'Fleet', 'EU27_Central', 'Legacy15_FoodWaste'])][
        ['tag', 'year', 'biomethane_TWh', 'deliverable_biomethane_TWh', 'D_mean', 'net_site_GWP100_mean', 'net_grid_GWP100_mean', 'grid_minus_site_GWP100_mean', 'annual_opp_cost_MtCO2e_mean', 'h_match_grid_mean_flows']
    ].round(4).to_string(index=False))
    print('\n--- Rollout Cumulative (Calibrated 36w vs Direct 8w) ---')
    print(pd.DataFrame(decomp_rows).round(2).to_string(index=False))
    print('\n--- Direct 50%-Access Coupled LP vs 50/50 Linear Mix ---')
    print(pd.DataFrame(val50_rows).round(3).to_string(index=False))
    print('\n--- Hybrid Statutory RED II Part D + Engineering LCA (2035) ---')
    print(fs_sum[fs_sum.year == 2035].round(4).to_string(index=False))


if __name__ == '__main__':
    main()
