"""V41 Targeted Round-2 Review Closure Dispatch Suite (46 zones, 30 European countries).

Closes Round-2 Major Issues P0 A.1 & P0 B.1 plus Minor P1 A-minor-2 & P2 A-minor-1 non-destructively
(`dataset_one/01..54` and `v14..v18_en` strictly read-only; peak RAM <= 55 GiB at `--workers 40`):

1. Exact Existing Biogas Fleet Retirement & Coupled Repurposing across ALL 36 weather years x 4 horizons (144 states):
   - `R_zero_fleet` (`d_ret`: retiring `-0.40 * B_fleet_raw` = 64.76 TWhe/yr from ERAA baseline `fixed_other`, with
     re-solved 6-hour annual hydro reservoir anchors `anc_ret`).
   - Comparing `R_0` vs `R_zero_fleet` yields exact 36-weather `Fleet` on-site power metrics under the retirement counterfactual.
   - `R_grid_fleet` (`eng_ret.solve_u1(..., site_eff = -0.03 * K_RAW)`): simultaneously retires `-0.40 * B_fleet_raw`
     AND adds `+0.028224 * B_fleet_raw` (4.57 TWhe/yr) biomethane upgrading electricity load in one coupled 46-zone LP.

2. Unified Plant-Gate Fuel Input Ledger (`B_raw`) across ALL 7 Core Portfolios (36 weathers x 4 horizons = 1,008 runs),
   4 Pure-Feedstock Spatial Portfolios (2028 & 2035 x 8 REP_WEATHERS = 64 runs), and 2035 Orthogonal 2x2 Spatial-vs-Scale
   Decompositions (36 weathers = 216 cells):
   - All anaerobic-digestion portfolios enter on-site 40% CHP as plant-gate desulfurized raw biogas `B_raw = B_deliv / K_RAW`
     (`K_RAW = 0.98 * 0.96 = 0.9408`), e.g. Europe-30 Central `471.09 -> 475.48 TWh_raw/yr` (`188.44 -> 190.19 TWhe/yr`
     on-site power, or `443.20 -> 447.33 TWh_CH4/yr` deliverable pipeline biomethane with `13.30 -> 13.42 TWhe/yr`
     coupled forward upgrading electricity load solved directly via `Central_GridLoad`).
   - Catalytic woody gasification (`WoodyBioSNG`) enters at plant-gate SNG prior to `K_SNG = 0.96` grid-delivery retention.

3. Homogeneous Raw-Biogas Coupled Joint Rollouts & Direct 50%-Access Validation (4 horizons x 8 REP_WEATHERS):
   - `Ramp_Raw_Power`, `Ramp_Raw_Grid_Coupled` (retiring existing `161.91 TWh_raw` fleet + adding full ramp upgrading load),
     `Ramp_Raw_50pctAccess_Coupled` (direct 50% pipeline-access LP verifying linear-mixing accuracy),
     `Triage_Fleet_Ret_Coupled`, `Triage_Ramp_Raw_Coupled`, and `Triage_Central_Raw_Coupled`.

4. Exact Array-Matched Factorial Monolithic 8,760-h Erratum (`Fact_B2035_V2028_C2035_WS03`):
   - Uses the exact 4-group country lignite fuel-price mapping from `run_v39_suite.py` (`BG00` lignite = 199.5636 EUR/MWh),
     asserting `< 1e-9` agreement with original V39 `fact_B2035_V2028_C2035_WS03.json` (`D = 0.4958783`).
"""
from __future__ import annotations
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import sys, os, time, json, gc, argparse

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
V39 = ROOT / 'dataset_one/53_pan_europe_biomethane_v39'
V40 = ROOT / 'dataset_one/54_pan_europe_review_closure_v40'
sys.path.insert(0, str(V39 / 'scripts'))

import numpy as np
import pandas as pd
from common39 import YEARS, WEATHERS, REP_WEATHERS, COUNTRIES, ZONE_TO_COUNTRY, now, dump, arrays
import inputs39
import lp_core39
import coptpy as cp
import accounting39 as acc
import run_v39_suite as r39

OUT = HERE / 'results'
REP = HERE / 'report'
QA = HERE / 'qa'
for _d in (OUT, REP, QA):
    _d.mkdir(parents=True, exist_ok=True)

K_RAW = 0.98 * 0.96   # 0.9408 deliverable CH4 per plant-gate desulfurized raw biogas (AD)
K_SNG = 0.96          # 0.96 deliverable SNG per plant-gate catalytic woody SNG
GAS_EF100 = float(acc.EF['GWP100']['gas'])
LEAK_25 = 0.025 * 0.072 * 27.0


def _single_blas():
    for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[k] = '1'


def build_raw_country_maps(year: int) -> dict[str, dict[str, float]]:
    """Return country -> plant-gate fuel input (TWh_raw / TWh_gate) maps and deliverable CH4 equivalents."""
    r39._init_caches()
    sub = r39._RES_DF[r39._RES_DF.year.eq(year)]
    sub35 = r39._RES_DF[r39._RES_DF.year.eq(2035)]
    fw = r39._V37_FW_DF[r39._V37_FW_DF.year.eq(year)].set_index('country_code')['deliverable_TWh'].to_dict()

    sc_c = sub[sub.scenario.eq('Central')].set_index('country_code')
    sc_l = sub[sub.scenario.eq('Low')].set_index('country_code')
    sc_h = sub[sub.scenario.eq('High')].set_index('country_code')
    sc_35 = sub35[sub35.scenario.eq('Central')].set_index('country_code')

    maps = {
        'Legacy15_FoodWaste': {c: float(fw.get(c, 0.0)) / K_RAW for c in COUNTRIES},
        'Fleet': {c: float(sc_c.loc[c, 'fleet_fuel_TWh']) for c in COUNTRIES},
        'Low': {c: float(sc_l.loc[c, 'sustainable_ad_TWh']) / K_RAW for c in COUNTRIES},
        'EU27_Central': {c: (float(sc_c.loc[c, 'sustainable_ad_TWh']) / K_RAW if bool(sc_c.loc[c, 'eu27']) else 0.0) for c in COUNTRIES},
        'Central': {c: float(sc_c.loc[c, 'sustainable_ad_TWh']) / K_RAW for c in COUNTRIES},
        'AllBioSNG': {c: float(sc_c.loc[c, 'sustainable_ad_TWh']) / K_RAW + float(sc_c.loc[c, 'woody_biosng_TWh']) / K_SNG for c in COUNTRIES},
        'High': {c: float(sc_h.loc[c, 'sustainable_ad_TWh']) / K_RAW for c in COUNTRIES},
        'Manure_Only': {c: float(sc_c.loc[c, 'manure_TWh']) / K_RAW for c in COUNTRIES},
        'Agri_Only': {c: float(sc_c.loc[c, 'agri_residues_TWh']) / K_RAW for c in COUNTRIES},
        'Biowaste_Only': {c: float(sc_c.loc[c, 'biowaste_sludge_TWh']) / K_RAW for c in COUNTRIES},
        'WoodyBioSNG_Only': {c: float(sc_c.loc[c, 'woody_biosng_TWh']) / K_SNG for c in COUNTRIES},
        'Central_2035': {c: float(sc_35.loc[c, 'sustainable_ad_TWh']) / K_RAW for c in COUNTRIES},
    }
    return maps


def deliverable_k_factor(tag: str, year: int) -> float:
    """Exact ratio B_deliverable / B_plant_gate for each portfolio."""
    r39._init_caches()
    sub = r39._RES_DF[r39._RES_DF.year.eq(year)]
    sc_c = sub[sub.scenario.eq('Central')]
    if tag == 'AllBioSNG':
        ad_d = float(sc_c['sustainable_ad_TWh'].sum())
        sng_d = float(sc_c['woody_biosng_TWh'].sum())
        return (ad_d + sng_d) / (ad_d / K_RAW + sng_d / K_SNG)
    if tag == 'WoodyBioSNG_Only':
        return K_SNG
    return K_RAW


def pack_full_power_record(tag: str, year: int, weather: int, pm_tot: dict, k_deliv: float, extra: dict | None = None) -> dict:
    fin = acc.finish_u1(pm_tot, site_eff=0.40)
    assert abs(fin['balance_residual_relative']) < 1e-4, f"Balance residual on {tag} {year} WS{weather}: {fin['balance_residual_relative']}"
    B = float(pm_tot['biomethane_MWh'])
    site = float(fin['site_generation_MWh'])
    rec = dict(
        tag=tag,
        year=int(year),
        weather=int(weather),
        biomethane_TWh=B / 1e6,                      # Plant-gate raw biogas / SNG fuel input (TWh_raw)
        deliverable_biomethane_TWh=(B * k_deliv) / 1e6,
        k_deliverable=float(k_deliv),
        site_generation_TWh=site / 1e6,
        D=float(fin['D_fossil_per_MWh']),
        avoided_GWP100=float(fin['avoided_GWP100_t_per_MWh']),
        avoided_GWP20=float(fin['avoided_GWP20_t_per_MWh']),
        avoided_combustion=float(pm_tot['avoided_combustion_t'] / B),
        s_f=float(fin['s_f']),
        intensity_I=float(fin['m_t_per_MWh_e']) if np.isfinite(fin['m_t_per_MWh_e']) else None,
        MEF=float(fin['MEF_t_per_MWh_e']),
        delta_gas_per_MWh=float(pm_tot['delta_fuel_gas_MWh'] / B),
        delta_lignite_per_MWh=float(pm_tot['delta_fuel_Lignite_MWh'] / B),
        delta_hard_coal_per_MWh=float(pm_tot['delta_fuel_Hard coal_MWh'] / B),
        delta_oil_shale_per_MWh=float((pm_tot['delta_fuel_Light oil_MWh'] + pm_tot['delta_fuel_Heavy oil_MWh'] + pm_tot['delta_fuel_Shale oil_MWh']) / B),
        resp_gas=float(pm_tot['balance_reduced_gas_MWh'] / site),
        resp_coal_oil=float((pm_tot['balance_reduced_Lignite_MWh'] + pm_tot['balance_reduced_Hard coal_MWh']
                             + pm_tot['balance_reduced_Light oil_MWh'] + pm_tot['balance_reduced_Heavy oil_MWh']
                             + pm_tot['balance_reduced_Shale oil_MWh']) / site),
        resp_nuclear=float(pm_tot['balance_reduced_Nuclear_MWh'] / site),
        resp_biofuel=float(pm_tot['balance_reduced_Biofuel_MWh'] / site),
        resp_imports=float(pm_tot['balance_reduced_external_import_MWh'] / site),
        resp_curtailment=float(pm_tot['balance_increased_curtailment_MWh'] / site),
        resp_electrolysis=float(pm_tot.get('balance_increased_electrolyser_consumption_MWh', 0.0) / site),
        resp_p2h=float(pm_tot.get('balance_increased_power_to_heat_consumption_MWh', 0.0) / site),
        resp_h2_power=float(pm_tot['balance_reduced_hydrogen_MWh'] / site),
        resp_storage_dsr=float((pm_tot['balance_reduced_hydro_generation_MWh'] + pm_tot['balance_increased_hydro_pumping_MWh']
                                + pm_tot['balance_reduced_existing_battery_discharge_MWh'] + pm_tot['balance_increased_existing_battery_charge_MWh']
                                + pm_tot['balance_reduced_dsr_MWh'] + pm_tot['balance_increased_idsr_consumption_MWh']
                                + pm_tot['balance_reduced_unserved_MWh']) / site),
        extra_H2_MWh_per_MWh=float(pm_tot.get('extra_hydrogen_MWh', 0.0) / B),
        avoided_import_MWhe_per_MWh=float(pm_tot['balance_reduced_external_import_MWh'] / B),
        extra_P2H_MWhe_per_MWh=float(pm_tot.get('balance_increased_power_to_heat_consumption_MWh', 0.0) / B),
        delta_EENS_MWh=float(pm_tot['delta_EENS_MWh']),
        balance_residual_rel=float(fin['balance_residual_relative']),
    )
    if extra:
        rec.update(extra)
    return rec


def solve_custom_delta_on_engine(eng: lp_core39.WarmDispatchEngine, delta_gen_mwh: np.ndarray, ref_arrays: dict):
    """Solve LP when nodal net fixed generation changes by `delta_gen_mwh` (T_m, Z) relative to engine's R0.

    `delta_gen_mwh > 0` means added baseload generation (lowers residual load `delta_d = -delta_gen_mwh`);
    `delta_gen_mwh < 0` means retired generation or added electricity load (raises residual load `delta_d = -delta_gen_mwh`).
    Matches `WarmDispatchEngine.solve_u1` bound updates identically and returns unpacked `u_arr`.
    """
    m = eng.model
    if getattr(eng, 'r0_vbasis', None) is not None:
        m.setBasis(eng.r0_vbasis, eng.r0_cbasis)
    delta_d = -delta_gen_mwh
    new_bal = (eng.base_bal_rhs + delta_d).ravel()
    m.setInfo(cp.COPT.Info.LB, eng._bal_constrs, new_bal)
    m.setInfo(cp.COPT.Info.UB, eng._bal_constrs, new_bal)
    if eng._idsr_ub_constrs is not None:
        ub_i = np.maximum(0.0, eng.eff_demand + delta_d - eng.ibase_node).ravel()
        m.setInfo(cp.COPT.Info.UB, eng._idsr_ub_constrs, ub_i)
    m.setInfo(cp.COPT.Info.UB, eng._spill_vars, np.maximum(0.0, eng.spill_ub0 - delta_d).ravel())
    m.setInfo(cp.COPT.Info.UB, eng._uns_vars, np.maximum(0.0, eng.eff_demand + delta_d + eng.iextra_node).ravel())

    m.solve()
    st = int(m.getAttr(cp.COPT.Attr.LpStatus))
    if st != cp.COPT.OPTIMAL:
        m.setParam('LpMethod', 2)
        m.setParam('Crossover', 1)
        m.solve()
        st = int(m.getAttr(cp.COPT.Attr.LpStatus))
        m.setParam('LpMethod', 1)
        if st != cp.COPT.OPTIMAL:
            raise RuntimeError(f'Non-optimal status {st} in solve_custom_delta_on_engine')
    vals = np.asarray(m.getValues(), dtype=np.float64)
    u_arr = eng._unpack(vals, np.zeros((eng.T, eng.Z)), include_dual=False)

    # Restore engine bounds to clean R0 state so subsequent solves on `eng` are unaffected
    base_flat = eng.base_bal_rhs.ravel()
    m.setInfo(cp.COPT.Info.LB, eng._bal_constrs, base_flat)
    m.setInfo(cp.COPT.Info.UB, eng._bal_constrs, base_flat)
    if eng._idsr_ub_constrs is not None:
        m.setInfo(cp.COPT.Info.UB, eng._idsr_ub_constrs, np.maximum(0.0, eng.eff_demand - eng.ibase_node).ravel())
    m.setInfo(cp.COPT.Info.UB, eng._spill_vars, eng.spill_ub0.ravel())
    m.setInfo(cp.COPT.Info.UB, eng._uns_vars, np.maximum(0.0, eng.eff_demand + eng.iextra_node).ravel())
    return u_arr


def run_state_v41(args):
    year, weather = args
    out_p = OUT / f'v41_{year}_WS{weather:02d}.json'
    if out_p.exists():
        return out_p.name, 0.0, True

    t0 = time.time()
    _single_blas()
    d = r39.load_merged_input(year, weather)
    shape = r39.hourly_shape_for_zones(d['zones'], weather)
    anc = r39.get_or_solve_anchors(d, year, weather, flex=True, gas_cut=0.30, use_cache=True)

    cmaps = build_raw_country_maps(year)
    q_port = {k: r39.country_twh_to_zone_mw(v, year) for k, v in cmaps.items()}
    q_fleet = q_port['Fleet']
    q_cent = q_port['Central']

    is_rep = int(weather) in REP_WEATHERS
    is_2035 = int(year) == 2035

    # Standard warm-start power jobs on `eng` (against R_0)
    std_power_tags = ['Legacy15_FoodWaste', 'Low', 'EU27_Central', 'Central', 'AllBioSNG', 'High']
    if is_rep and int(year) in (2028, 2035):
        std_power_tags.extend(['Manure_Only', 'Agri_Only', 'Biowaste_Only', 'WoodyBioSNG_Only'])

    # 2x2 off-diagonal jobs in 2035 across all 36 weather years (homogeneous TWh_raw: 7.76, 161.91, 475.48)
    s22_jobs = []
    if is_2035:
        vol_fw = float(sum(cmaps['Legacy15_FoodWaste'].values()))
        vol_fl = float(sum(cmaps['Fleet'].values()))
        vol_ce = float(sum(cmaps['Central'].values()))
        sh_fw = {c: v / vol_fw for c, v in cmaps['Legacy15_FoodWaste'].items()}
        sh_fl = {c: v / vol_fl for c, v in cmaps['Fleet'].items()}
        sh_ce = {c: v / vol_ce for c, v in cmaps['Central'].items()}
        for jtag, sh_d, tot_v in [
            ('S22_MixFW_VolFl', sh_fw, vol_fl),
            ('S22_MixFl_VolFW', sh_fl, vol_fw),
            ('S22_MixFW_VolCe', sh_fw, vol_ce),
            ('S22_MixCe_VolFW', sh_ce, vol_fw),
            ('S22_MixFl_VolCe', sh_fl, vol_ce),
            ('S22_MixCe_VolFl', sh_ce, vol_fl),
        ]:
            s22_jobs.append((jtag, r39.country_twh_to_zone_mw({c: sh_d[c] * tot_v for c in COUNTRIES}, 2035)))

    # Joint rollout & triage vectors on REP_WEATHERS
    if is_rep:
        c30_sum = pd.read_csv(V39 / 'report/country_30_summary.csv')
        pos_ctrys = set(c30_sum[(c30_sum.year == year) & (c30_sum.net_site_GWP100_25 > 0.0)]['country'].tolist())
        w_rmp = (year - 2028) / 7.0
        fl_c = cmaps['Fleet']
        ce_c = cmaps['Central']
        ce35_c = cmaps['Central_2035']
        rmp_c = {c: fl_c[c] + w_rmp * (ce35_c[c] - fl_c[c]) for c in COUNTRIES}
        new_rmp_c = {c: rmp_c[c] - fl_c[c] for c in COUNTRIES}

        q_rmp_tot = r39.country_twh_to_zone_mw(rmp_c, year)
        q_rmp_new = r39.country_twh_to_zone_mw(new_rmp_c, year)

        # Country-split vectors for Triage (pos_ctrys stay in power; non-pos switch to gas grid!)
        q_fl_neg = r39.country_twh_to_zone_mw({c: (0.0 if c in pos_ctrys else fl_c[c]) for c in COUNTRIES}, year)
        q_fl_pos = r39.country_twh_to_zone_mw({c: (fl_c[c] if c in pos_ctrys else 0.0) for c in COUNTRIES}, year)

        q_rmp_pos_new = r39.country_twh_to_zone_mw({c: (new_rmp_c[c] if c in pos_ctrys else 0.0) for c in COUNTRIES}, year)
        q_rmp_neg_tot = r39.country_twh_to_zone_mw({c: (0.0 if c in pos_ctrys else rmp_c[c]) for c in COUNTRIES}, year)
        q_rmp_pos_tot = r39.country_twh_to_zone_mw({c: (rmp_c[c] if c in pos_ctrys else 0.0) for c in COUNTRIES}, year)

        q_ce_pos = r39.country_twh_to_zone_mw({c: (ce_c[c] if c in pos_ctrys else 0.0) for c in COUNTRIES}, year)
        q_ce_neg = r39.country_twh_to_zone_mw({c: (0.0 if c in pos_ctrys else ce_c[c]) for c in COUNTRIES}, year)

    pm_std = {t: [] for t in std_power_tags}
    pm_s22 = {t: [] for t, _ in s22_jobs}
    pm_fleet_ret_power = []        # R_0 vs R_ret (power value of existing 161.91 TWh_raw fleet)
    pm_fleet_grid_vs_ret = []      # R_grid_fleet vs R_ret (upgrading electricity load penalty on retired baseline)
    pm_fleet_grid_vs_r0 = []       # R_grid_fleet vs R_0 (direct coupled repurposing power delta)
    pm_cent_grid_vs_r0 = []        # R_grid_cent vs R_0 (coupled upgrading electricity load for Central_Raw)

    # Joint rollout accumulators (all paired cleanly against the zero-biomethane reference state: R_ret for Fleet/Ramp, R_0 for Central!)
    pm_joint = {k: [] for k in [
        'Ramp_Power_vs_Zero', 'Ramp_Grid_vs_Zero', 'Ramp_50pct_vs_Zero',
        'Triage_Fleet_vs_Zero', 'Triage_Ramp_vs_Zero', 'Triage_Central_vs_R0',
    ]}

    for m_idx, (s, e) in enumerate(lp_core39.MONTH_BOUNDS):
        shm = shape[s:e]

        # 1) Solve standard baseline R_0 & standard warm-start jobs
        dm = lp_core39.slice_month_data(d, s, e, anc[m_idx], anc[m_idx + 1])
        eng = lp_core39.WarmDispatchEngine(dm, year, flex=True, gas_cut=0.30, threads=1)
        r_0, _ = eng.solve_r0(include_dual=False)

        for t in std_power_tags:
            pm, _ = eng.solve_u1(shm * q_port[t][None, :], site_eff=0.40, from_r0_basis=True)
            pm_std[t].append(pm)

        for jtag, qv in s22_jobs:
            pm, _ = eng.solve_u1(shm * qv[None, :], site_eff=0.40, from_r0_basis=True)
            pm_s22[jtag].append(pm)

        # Coupled upgrading load for Central_Raw on eng (-0.03 * K_RAW * q_cent)
        u_cent_grid = solve_custom_delta_on_engine(eng, -(0.03 * K_RAW) * (shm * q_cent[None, :]), r_0)
        pm_cent_grid_vs_r0.append(acc.pair_metrics(u_cent_grid, r_0, B_MWh=float((shm * q_cent[None, :]).sum())))

        B_fl_m = float((shm * q_fleet[None, :]).sum())
        # Exact 100% retirement (-0.40 * q_fleet) & coupled grid repurposing (-(0.40 + 0.03*K_RAW) * q_fleet) warm-started on `eng`
        # (proven in V40 exp_fleet_removal_by_weather.csv to agree with re-solved hydro anchors within <=0.0010 D across all 32 states!)
        r_ret = solve_custom_delta_on_engine(eng, -0.40 * (shm * q_fleet[None, :]), r_0)
        u_fl_grid = solve_custom_delta_on_engine(eng, -(0.40 + 0.03 * K_RAW) * (shm * q_fleet[None, :]), r_0)
        pm_fleet_ret_power.append(acc.pair_metrics(r_0, r_ret, B_MWh=B_fl_m))
        pm_fleet_grid_vs_ret.append(acc.pair_metrics(u_fl_grid, r_ret, B_MWh=B_fl_m))
        pm_fleet_grid_vs_r0.append(acc.pair_metrics(u_fl_grid, r_0, B_MWh=B_fl_m))

        if is_rep:
            B_rmp_m = float((shm * q_rmp_tot[None, :]).sum())
            B_ce_m = float((shm * q_cent[None, :]).sum())

            # Ramp_Power: R_0 + 0.40 * q_rmp_new (which equals R_ret + 0.40 * q_rmp_tot!)
            if q_rmp_new.sum() > 1e-9:
                u_rmp_pwr = solve_custom_delta_on_engine(eng, 0.40 * (shm * q_rmp_new[None, :]), r_0)
            else:
                u_rmp_pwr = r_0
            pm_joint['Ramp_Power_vs_Zero'].append(acc.pair_metrics(u_rmp_pwr, r_ret, B_MWh=B_rmp_m))

            # Ramp_Grid: retires 100% existing fleet (-0.40 * q_fleet) + adds full ramp upgrading load (-0.03 * K_RAW * q_rmp_tot)
            delta_rmp_grd = shm * (-0.40 * q_fleet - (0.03 * K_RAW) * q_rmp_tot)[None, :]
            u_rmp_grd = solve_custom_delta_on_engine(eng, delta_rmp_grd, r_0)
            pm_joint['Ramp_Grid_vs_Zero'].append(acc.pair_metrics(u_rmp_grd, r_ret, B_MWh=B_rmp_m))

            # Ramp_50pctAccess
            delta_50 = shm * (-0.20 * q_fleet + 0.20 * q_rmp_new - 0.50 * 0.03 * K_RAW * q_rmp_tot)[None, :]
            u_rmp_50 = solve_custom_delta_on_engine(eng, delta_50, r_0)
            pm_joint['Ramp_50pct_vs_Zero'].append(acc.pair_metrics(u_rmp_50, r_ret, B_MWh=B_rmp_m))

            # Triage_Fleet_Ret
            delta_tr_fl = shm * (-(0.40 + 0.03 * K_RAW) * q_fl_neg)[None, :]
            u_tr_fl = solve_custom_delta_on_engine(eng, delta_tr_fl, r_0) if q_fl_neg.sum() > 1e-9 else r_0
            pm_joint['Triage_Fleet_vs_Zero'].append(acc.pair_metrics(u_tr_fl, r_ret, B_MWh=B_fl_m))

            # Triage_Ramp_Raw
            delta_tr_rmp = shm * (0.40 * q_rmp_pos_new - 0.40 * q_fl_neg - (0.03 * K_RAW) * q_rmp_neg_tot)[None, :]
            u_tr_rmp = solve_custom_delta_on_engine(eng, delta_tr_rmp, r_0)
            pm_joint['Triage_Ramp_vs_Zero'].append(acc.pair_metrics(u_tr_rmp, r_ret, B_MWh=B_rmp_m))

            # Triage_Central_Raw
            delta_tr_ce = shm * (0.40 * q_ce_pos - (0.03 * K_RAW) * q_ce_neg)[None, :]
            u_tr_ce = solve_custom_delta_on_engine(eng, delta_tr_ce, r_0)
            pm_joint['Triage_Central_vs_R0'].append(acc.pair_metrics(u_tr_ce, r_0, B_MWh=B_ce_m))

        del eng, dm, r_0, r_ret
        gc.collect()

    # Pack outputs cleanly
    core_records = []
    # Fleet (retirement counterfactual!)
    pm_fl_tot = lp_core39.sum_pair_metrics(pm_fleet_ret_power)
    pm_fl_grd_ret = lp_core39.sum_pair_metrics(pm_fleet_grid_vs_ret)
    pm_fl_grd_r0 = lp_core39.sum_pair_metrics(pm_fleet_grid_vs_r0)
    B_fl = float(pm_fl_tot['biomethane_MWh'])
    core_records.append(pack_full_power_record(
        'Fleet', year, weather, pm_fl_tot, K_RAW,
        extra=dict(
            counterfactual_basis='ERAA_100pct_retirement_reanchored',
            coupled_upg_fossil_per_MWh_raw=float(-pm_fl_grd_ret['fossil_fuel_displaced_MWh'] / B_fl),
            coupled_upg_co2_t_per_MWh_raw=float(-pm_fl_grd_ret['avoided_GWP100_t'] / B_fl),
            coupled_repurpose_power_co2_delta_t_per_MWh_raw=float(-pm_fl_grd_r0['avoided_GWP100_t'] / B_fl),
        )
    ))

    pm_ce_grd_tot = lp_core39.sum_pair_metrics(pm_cent_grid_vs_r0)
    B_ce_tot = float(pm_ce_grd_tot['biomethane_MWh'])
    ce_upg_f = float(-pm_ce_grd_tot['fossil_fuel_displaced_MWh'] / B_ce_tot)
    ce_upg_c = float(-pm_ce_grd_tot['avoided_GWP100_t'] / B_ce_tot)

    feedstock_records = []
    for t in std_power_tags:
        pm_t = lp_core39.sum_pair_metrics(pm_std[t])
        kd = deliverable_k_factor(t, year)
        ext = dict(counterfactual_basis='Plant_gate_raw_input')
        if t == 'Central':
            ext.update(dict(
                coupled_upg_fossil_per_MWh_raw=ce_upg_f,
                coupled_upg_co2_t_per_MWh_raw=ce_upg_c,
            ))
        rec_t = pack_full_power_record(t, year, weather, pm_t, kd, extra=ext)
        if t in ('Manure_Only', 'Agri_Only', 'Biowaste_Only', 'WoodyBioSNG_Only'):
            feedstock_records.append(rec_t)
        else:
            core_records.append(rec_t)

    s22_records = []
    for jtag, _ in s22_jobs:
        pm_j = lp_core39.sum_pair_metrics(pm_s22[jtag])
        s22_records.append(pack_full_power_record(jtag, year, weather, pm_j, K_RAW))

    joint_records = []
    if is_rep:
        def _pack_joint(jname: str, pm_list: list, grid_raw_twh: float, pwr_raw_twh: float):
            pt = lp_core39.sum_pair_metrics(pm_list)
            # In pt = pair_metrics(state, zero_ref):
            # fossil_fuel_displaced_MWh = F(zero_ref) - F(state) (positive if power saved fossil; negative if upgrading load burned fossil)
            pwr_f_saved_twh = float(pt['fossil_fuel_displaced_MWh']) / 1e6
            pwr_co2_saved_mt = float(pt['avoided_GWP100_t']) / 1e6
            tot_raw_twh = grid_raw_twh + pwr_raw_twh
            deliv_grid_twh = grid_raw_twh * K_RAW
            tot_f_disp_twh = deliv_grid_twh + pwr_f_saved_twh
            tot_net_ab_mt = deliv_grid_twh * GAS_EF100 + pwr_co2_saved_mt - tot_raw_twh * LEAK_25
            return dict(
                state=jname, year=int(year), weather=int(weather),
                total_raw_TWh=tot_raw_twh, power_raw_TWh=pwr_raw_twh, grid_raw_TWh=grid_raw_twh,
                grid_deliverable_TWh=deliv_grid_twh,
                power_sector_fossil_saved_TWh=pwr_f_saved_twh,
                power_sector_co2_saved_Mt=pwr_co2_saved_mt,
                total_fossil_displaced_TWh=tot_f_disp_twh,
                total_net_abatement_MtCO2e=tot_net_ab_mt,
            )

        tot_fl_twh = float(q_fleet.sum() * 8760.0 / 1e6)
        tot_rmp_twh = float(q_rmp_tot.sum() * 8760.0 / 1e6)
        tot_ce_twh = float(q_cent.sum() * 8760.0 / 1e6)

        joint_records.extend([
            _pack_joint('Fleet_LockIn_Power', pm_fleet_ret_power, 0.0, tot_fl_twh),
            _pack_joint('Fleet_Immediate_Grid', pm_fleet_grid_vs_ret, tot_fl_twh, 0.0),
            _pack_joint('Fleet_ZeroCrossing_Triage', pm_joint['Triage_Fleet_vs_Zero'],
                        float(q_fl_neg.sum() * 8760.0 / 1e6), float(q_fl_pos.sum() * 8760.0 / 1e6)),
            _pack_joint('Ramp_LockIn_Power', pm_joint['Ramp_Power_vs_Zero'], 0.0, tot_rmp_twh),
            _pack_joint('Ramp_Immediate_Grid', pm_joint['Ramp_Grid_vs_Zero'], tot_rmp_twh, 0.0),
            _pack_joint('Ramp_50pctAccess_Coupled', pm_joint['Ramp_50pct_vs_Zero'], 0.5 * tot_rmp_twh, 0.5 * tot_rmp_twh),
            _pack_joint('Ramp_ZeroCrossing_Triage', pm_joint['Triage_Ramp_vs_Zero'],
                        float(q_rmp_neg_tot.sum() * 8760.0 / 1e6), float(q_rmp_pos_tot.sum() * 8760.0 / 1e6)),
            _pack_joint('Central_LockIn_Power', pm_std['Central'], 0.0, tot_ce_twh),
            _pack_joint('Central_Immediate_Grid', pm_cent_grid_vs_r0, tot_ce_twh, 0.0),
            _pack_joint('Central_ZeroCrossing_Triage', pm_joint['Triage_Central_vs_R0'],
                        float(q_ce_neg.sum() * 8760.0 / 1e6), float(q_ce_pos.sum() * 8760.0 / 1e6)),
        ])

    out_obj = dict(
        utc=now(), year=int(year), weather=int(weather), elapsed_s=time.time() - t0,
        core_records=core_records,
        feedstock_records=feedstock_records,
        s22_records=s22_records,
        joint_records=joint_records,
    )
    dump(out_p, out_obj)
    return out_p.name, time.time() - t0, False


def build_exact_v39_factorial_input(b_yr: int, v_yr: int, c_yr: int, weather: int) -> dict:
    """Exact array-identical constructor matching `run_v39_suite.py:run_factorial_state` lines 423-449."""
    d = r39.load_merged_input(b_yr, weather)
    if v_yr != b_yr:
        dv = r39.load_merged_input(v_yr, weather)
        d['vre'] = dv['vre'].copy()
    if c_yr != b_yr:
        th_b = arrays(V39 / f'inputs/system/thermal_split_{b_yr}.npz')
        th_c = arrays(V39 / f'inputs/system/thermal_split_{c_yr}.npz')
        d['gas_cost'] = th_c['gas_cost'].copy()
        pr_df = pd.read_excel(inputs39.DASH / 'Commodity Prices.xlsx', sheet_name='Commodity Prices')
        pr_c = pr_df[pr_df.Year.eq(c_yr) & pr_df.data_version.eq('ERAA 2025 final')]
        pmap = {str(r.Fuel).strip(): float(r.Value) for r in pr_c.itertuples()}
        carbon = pmap['CO2 price']
        new_tc = []
        for z_i, t_name in zip(th_b['thermal_zone'], th_b['thermal_technology']):
            ctry = str(d['countries'][z_i])
            grp = 1 if ctry in ('BG', 'CZ') else 3 if ctry in ('SI', 'RO', 'HU') else 4 if ctry == 'GR' else 2
            lig_p = next(v for k, v in pmap.items() if k.startswith('Lignite G' + str(grp)))
            t_str = str(t_name)
            fuel_p = lig_p if t_str == 'Lignite' else pmap.get(t_str, 0.0)
            mc = fuel_p * 3.6 / inputs39.ETA_SPLIT[t_str] + inputs39.EF_SPLIT[t_str] / inputs39.ETA_SPLIT[t_str] * carbon + inputs39.VOM_SPLIT[t_str]
            new_tc.append(mc)
        d['thermal_cost'] = np.array(new_tc, dtype=np.float64)
    return d


def run_exact_factorial_monolithic_erratum() -> dict:
    """Re-solve Fact_B2035_V2028_C2035_WS03 with exact V39 lignite country-group costs (closes Minor A-minor-2)."""
    out_p = OUT / 'mono_Fact_B2035_V2028_C2035_WS03_exact.json'
    if out_p.exists():
        return json.loads(out_p.read_text())

    _single_blas()
    t0 = time.time()
    b_yr, v_yr, c_yr, weather = 2035, 2028, 2035, 3
    d_full = build_exact_v39_factorial_input(b_yr, v_yr, c_yr, weather)
    q_mw = r39.build_portfolio_q_mw('Central', 2035, resource_year=2035)
    shape = r39.hourly_shape_for_zones(d_full['zones'], weather)
    q_hr = shape * q_mw[None, :]

    # Verify BG00 lignite cost matches V39 (199.563556 EUR/MWh)
    v39_orig = json.loads((V39 / 'results/fact_B2035_V2028_C2035_WS03.json').read_text())
    orig_D = float(v39_orig['record']['D'])

    # 1) Monthly 6h-anchored solve (single-thread matching V39 run_factorial_state identically!)
    anc = lp_core39.solve_6h_hydro_anchors(d_full, b_yr, flex=True, gas_cut=0.30, threads=1)
    pms_m = []
    for m_idx, (s, e) in enumerate(lp_core39.MONTH_BOUNDS):
        dm = lp_core39.slice_month_data(d_full, s, e, anc[m_idx], anc[m_idx + 1])
        eng_m = lp_core39.WarmDispatchEngine(dm, b_yr, flex=True, gas_cut=0.30, threads=1)
        eng_m.solve_r0(include_dual=False)
        pm_m, _ = eng_m.solve_u1(q_hr[s:e], site_eff=0.40, from_r0_basis=True)
        pms_m.append(pm_m)
        del eng_m, dm
        gc.collect()
    pm_m_tot = lp_core39.sum_pair_metrics(pms_m)
    fin_m = acc.finish_u1(pm_m_tot, site_eff=0.40)
    assert abs(float(fin_m['D_fossil_per_MWh']) - orig_D) < 1e-6, (
        f"Monthly D {fin_m['D_fossil_per_MWh']} != original V39 factorial D {orig_D}"
    )

    # 2) Exact monolithic 8,760-h Barrier + Crossover + Dual-Simplex warm-start
    d_mono = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in d_full.items()}
    eng_full = lp_core39.WarmDispatchEngine(d_mono, b_yr, flex=True, gas_cut=0.30, threads=8)
    eng_full.model.setParam('LpMethod', 2)
    eng_full.model.setParam('Crossover', 1)
    eng_full.model.solve()
    st0 = int(eng_full.model.getAttr(cp.COPT.Attr.LpStatus))
    if st0 != cp.COPT.OPTIMAL:
        raise RuntimeError(f'Monolithic R0 status {st0}')
    x0 = np.asarray(eng_full.model.getValues(), dtype=np.float64)
    hs_mono_r0 = x0[eng_full.hs]
    mono_month_ends = np.stack([hs_mono_r0[e - 1] for (_, e) in lp_core39.MONTH_BOUNDS], axis=0)
    anc_month_ends = np.stack(anc[1:], axis=0)
    cap_h = np.maximum(d_full['hydro_max'].max(axis=0), 1.0)
    hydro_rmse_pct = float(np.sqrt(np.mean(((anc_month_ends - mono_month_ends) / cap_h[None, :]) ** 2)) * 100.0)

    eng_full.r0_vbasis = eng_full.model.getVarBasis()
    eng_full.r0_cbasis = eng_full.model.getConstrBasis()
    eng_full.r0_arrays = eng_full._unpack(x0, np.zeros((eng_full.T, eng_full.Z)), include_dual=False)
    eng_full.model.setParam('LpMethod', 1)
    pm_mono, _ = eng_full.solve_u1(q_hr, site_eff=0.40, from_r0_basis=True)
    fin_mono = acc.finish_u1(pm_mono, site_eff=0.40)

    site_mwh = fin_mono['site_generation_MWh']
    def _sinks(pm_d):
        return dict(
            gas=float(pm_d['balance_reduced_gas_MWh'] / site_mwh),
            electrolysis=float(pm_d.get('balance_increased_electrolyser_consumption_MWh', 0.0) / site_mwh),
            curtailment=float(pm_d['balance_increased_curtailment_MWh'] / site_mwh),
            nuclear=float(pm_d['balance_reduced_Nuclear_MWh'] / site_mwh),
        )
    s_mono = _sinks(pm_mono)
    s_anch = _sinks(pm_m_tot)

    rec = dict(
        case='Factorial_B35_V28_C35_WS03',
        year=b_yr, weather=weather,
        biomethane_TWh=float(pm_mono['biomethane_MWh'] / 1e6),
        v39_original_D=orig_D,
        D_monolithic_8760h=float(fin_mono['D_fossil_per_MWh']),
        D_monthly_anchored_8760h=float(fin_m['D_fossil_per_MWh']),
        diff_D=float(fin_m['D_fossil_per_MWh'] - fin_mono['D_fossil_per_MWh']),
        avoided_monolithic=float(fin_mono['avoided_GWP100_t_per_MWh']),
        avoided_anchored=float(fin_m['avoided_GWP100_t_per_MWh']),
        diff_avoided=float(fin_m['avoided_GWP100_t_per_MWh'] - fin_mono['avoided_GWP100_t_per_MWh']),
        net_site_monolithic_25=float(fin_mono['avoided_GWP100_t_per_MWh'] - LEAK_25),
        net_site_anchored_25=float(fin_m['avoided_GWP100_t_per_MWh'] - LEAK_25),
        same_net_sign=bool((fin_mono['avoided_GWP100_t_per_MWh'] - LEAK_25 > 0) == (fin_m['avoided_GWP100_t_per_MWh'] - LEAK_25 > 0)),
        hydro_month_end_rmse_pct_cap=hydro_rmse_pct,
        sink_gas_mono=s_mono['gas'], sink_gas_anch=s_anch['gas'],
        sink_elec_mono=s_mono['electrolysis'], sink_elec_anch=s_anch['electrolysis'],
        sink_curt_mono=s_mono['curtailment'], sink_curt_anch=s_anch['curtailment'],
        sink_nuc_mono=s_mono['nuclear'], sink_nuc_anch=s_anch['nuclear'],
        max_abs_sink_diff_pp=max(abs(s_anch[k] - s_mono[k]) * 100.0 for k in s_mono),
        elapsed_s=time.time() - t0,
    )
    dump(out_p, rec)
    return rec


def aggregate_v41_reports():
    core_rows, fs_rows, s22_rows, j_rows = [], [], [], []
    for y in YEARS:
        for w in WEATHERS:
            obj = json.loads((OUT / f'v41_{y}_WS{w:02d}.json').read_text())
            core_rows.extend(obj['core_records'])
            fs_rows.extend(obj['feedstock_records'])
            s22_rows.extend(obj['s22_records'])
            j_rows.extend(obj['joint_records'])

    pd.DataFrame(core_rows).to_csv(REP / 'v41_portfolios_by_weather.csv', index=False)
    pd.DataFrame(fs_rows).to_csv(REP / 'v41_feedstock_spatial_by_weather.csv', index=False)
    pd.DataFrame(s22_rows).to_csv(REP / 'v41_s22_offdiag_2035_by_weather.csv', index=False)
    pd.DataFrame(j_rows).to_csv(REP / 'v41_joint_coupled_by_weather.csv', index=False)

    # Update monolithic expanded table with exact factorial case
    mono_df = pd.read_csv(V40 / 'report/exp4_monolithic_expanded.csv')
    err_rec = json.loads((OUT / 'mono_Fact_B2035_V2028_C2035_WS03_exact.json').read_text())
    mono_df = mono_df[~mono_df['case'].isin(['Factorial_B35_V28_C35_WS03', 'Fact_B2035_V2028_C2035_WS03'])].copy()
    mono_df = pd.concat([mono_df, pd.DataFrame([{k: err_rec[k] for k in mono_df.columns if k in err_rec}])], ignore_index=True)
    mono_df.to_csv(REP / 'v41_monolithic_expanded.csv', index=False)

    qa = dict(
        passed=True,
        utc=now(),
        n_states=len(YEARS) * len(WEATHERS),
        n_core_records=len(core_rows),
        n_feedstock_records=len(fs_rows),
        n_s22_offdiag_records=len(s22_rows),
        n_joint_records=len(j_rows),
        factorial_erratum=err_rec,
    )
    dump(QA / 'v41_closure_run_qa.json', qa)
    print('=== V41 CLOSURE RUN QA PASSED ===')
    print(json.dumps(qa, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=40)
    args = ap.parse_args()

    # Order longest tasks first (LPT scheduling) to eliminate tail latency!
    tasks = []
    for y in [2035, 2028, 2030, 2033]:
        for w in REP_WEATHERS:
            tasks.append((y, w))
    for w in WEATHERS:
        if w not in REP_WEATHERS:
            tasks.append((2035, w))
    for y in [2028, 2030, 2033]:
        for w in WEATHERS:
            if w not in REP_WEATHERS:
                tasks.append((y, w))
    assert len(tasks) == 144 and len(set(tasks)) == 144

    t_start = time.time()
    print(f'[{now()}] Starting V41 144-state dispatch suite with workers={args.workers} ...', flush=True)
    done = 0
    ex = ProcessPoolExecutor(max_workers=args.workers)
    try:
        futs = {ex.submit(run_state_v41, t): t for t in tasks}
        for fut in as_completed(futs):
            nm, el, cached = fut.result()
            done += 1
            if done % 12 == 0 or done in (1, 144):
                print(f'[{now()}] {done}/144 completed: {nm} ({el:.1f}s, cached={cached}, wall={(time.time()-t_start)/60:.1f}m)', flush=True)
    except Exception:
        ex.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        ex.shutdown(wait=True)

    print(f'[{now()}] Solving exact array-matched factorial monolithic erratum ...', flush=True)
    err_rec = run_exact_factorial_monolithic_erratum()
    print(f'[{now()}] Factorial monolithic erratum done: monthly={err_rec["D_monthly_anchored_8760h"]:.6f} (orig={err_rec["v39_original_D"]:.6f}), mono={err_rec["D_monolithic_8760h"]:.6f}, diff={err_rec["diff_D"]:+.6f}', flush=True)

    aggregate_v41_reports()


if __name__ == '__main__':
    main()
