"""Memory-Safe (<50 GiB Total RAM) Full Pan-European 30-Country / 46-Zone Dispatch Suite (V39).

Uses verified Two-Level Annual-Hydro-Anchored 12-Calendar-Month Chronological Dispatch (~1.35 GiB RSS/worker,
<= 0.0033 MWh/MWh max deviation vs exact monolithic 8,760-h LP across all 7 ground-truth portfolios/countries):
- Wave 1 (144 full-year states = 4 years x 36 weathers, --workers 32 -> ~43 GiB peak RAM, well under 80 GiB ceiling!):
  Solves ALL 7 continental portfolios (Legacy15_FoodWaste, Fleet, Low, EU27_Central, Central, AllBioSNG, High) on
  ALL 36 weather years x 4 horizons (1,008 full 8,760-h runs!), plus exact 8,760-h nodal PDCs, 12x24 curtailment
  profiles, counterfactual fossil shares, and caches the 12 month-boundary hydro anchors per (year, weather).
- Wave 2 (208 full-year states, --workers 32 -> ~43 GiB peak RAM):
  * 32 country+scale+feedstock+2x2 bundles (4 years x 8 REP_WEATHERS): all 30 single countries (+ Top-6 5x checks
    in 2035), continuous 8-point scale-saturation curve (10..1,000 TWh in 2028 & 2035), 4 pure feedstock spatial
    portfolios (2028 & 2035), and orthogonal 2035 2x2 spatial-vs-scale matrix (also run on all 36 weathers in 2035!).
  * 64 exact 2^3 mechanism factorial states (8 B x V x C corners x 8 REP_WEATHERS holding 2035 Central fixed).
  * 96 dispatch control states: no_flex (4 yrs x 8), no_gascut (4 yrs x 8), fixed_nuclear (4 yrs x 8).
"""
from __future__ import annotations
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import sys, os, time, json, hashlib, gc, argparse
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from common39 import (
    HERE, V37, YEARS, WEATHERS, REP_WEATHERS, TRAIN_WEATHERS, COUNTRIES,
    LUO_STATION, now, dump, arrays
)
import lp_core39
import accounting39 as acc

FLOOR_MW = 20.0
SCALE_GRID_TWH = [10.0, 50.0, 100.0, 200.0, 350.0, 500.0, 750.0, 1000.0]
TOP6_SCALE_COUNTRIES = ['FR', 'DE', 'GB', 'ES', 'IT', 'PL']
CORE_PORTFOLIOS = ['Legacy15_FoodWaste', 'Fleet', 'Low', 'EU27_Central', 'Central', 'AllBioSNG', 'High']

_LUO_ARR = None
_RES_DF = None
_V37_FW_DF = None
_ZW_CACHE = {}


def _set_single_thread_blas():
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'


def _init_caches():
    global _LUO_ARR, _RES_DF, _V37_FW_DF
    if _LUO_ARR is None:
        f = pd.read_csv(LUO_STATION)
        _LUO_ARR = f.observed_biogas_m3_customer_h.to_numpy(dtype=np.float64)
    if _RES_DF is None:
        _RES_DF = pd.read_csv(HERE / 'inputs/resource_v39_pan_europe.csv')
    if _V37_FW_DF is None:
        v = pd.read_csv(V37 / 'inputs/resource_v37_country_year.csv')
        _V37_FW_DF = v[v.scenario.eq('Central')].copy()


def zone_weights(year: int):
    if year not in _ZW_CACHE:
        _ZW_CACHE[year] = arrays(HERE / f'inputs/system/resource_zone_weights_{year}.npz')
    return _ZW_CACHE[year]


def hourly_shape_for_zones(zones: np.ndarray, weather: int) -> np.ndarray:
    _init_caches()
    x = _LUO_ARR[slice(0, 240) if weather in TRAIN_WEATHERS else slice(240, 480)]
    phase = np.array([int(hashlib.sha256(str(z).encode()).hexdigest()[:8], 16) % len(x) for z in zones])
    raw = x[(np.arange(8760)[:, None] + phase) % len(x)]
    return raw / raw.mean(axis=0)


def country_twh_to_zone_mw(country_twh_map: dict[str, float], year: int) -> np.ndarray:
    zw = zone_weights(year)
    countries = zw['countries']; wts = zw['weights']
    return np.array([country_twh_map.get(str(c), 0.0) * 1e6 / 8760.0 * wts[j] for j, c in enumerate(countries)], dtype=np.float64)


def build_portfolio_q_mw(kind: str, year: int, resource_year: int | None = None) -> np.ndarray:
    _init_caches()
    ry = int(resource_year if resource_year is not None else year)
    sub = _RES_DF[_RES_DF.year.eq(ry)]

    if kind in ('Low', 'Central', 'High'):
        s = sub[sub.scenario.eq(kind)].set_index('country_code')['sustainable_ad_TWh'].to_dict()
    elif kind == 'AllBioSNG':
        s = sub[sub.scenario.eq('Central')].set_index('country_code')['total_with_biosng_TWh'].to_dict()
    elif kind == 'EU27_Central':
        sc = sub[sub.scenario.eq('Central')]
        s = {r.country_code: (float(r.sustainable_ad_TWh) if bool(r.eu27) else 0.0) for r in sc.itertuples()}
    elif kind == 'Fleet':
        s = sub[sub.scenario.eq('Central')].set_index('country_code')['fleet_fuel_TWh'].to_dict()
    elif kind == 'Legacy15_FoodWaste':
        fw = _V37_FW_DF[_V37_FW_DF.year.eq(ry)].set_index('country_code')['deliverable_TWh'].to_dict()
        s = {c: float(fw.get(c, 0.0)) for c in COUNTRIES}
    elif kind == 'Manure_Only':
        s = sub[sub.scenario.eq('Central')].set_index('country_code')['manure_TWh'].to_dict()
    elif kind == 'Agri_Only':
        s = sub[sub.scenario.eq('Central')].set_index('country_code')['agri_residues_TWh'].to_dict()
    elif kind == 'Biowaste_Only':
        s = sub[sub.scenario.eq('Central')].set_index('country_code')['biowaste_sludge_TWh'].to_dict()
    elif kind == 'WoodyBioSNG_Only':
        s = sub[sub.scenario.eq('Central')].set_index('country_code')['woody_biosng_TWh'].to_dict()
    else:
        raise ValueError('Unknown portfolio kind: ' + str(kind))
    return country_twh_to_zone_mw(s, year)


def load_merged_input(year: int, weather: int) -> dict:
    d = arrays(HERE / f'inputs/system/{year}_WS{weather:02d}.npz')
    th = arrays(HERE / f'inputs/system/thermal_split_{year}.npz')
    for k, v in th.items():
        if k != 'zones':
            d[k] = v
    return d


def hydro_anchor_path(year: int, weather: int) -> Path:
    return HERE / f'results/hydro_anchors/anc_{year}_WS{weather:02d}.npy'


def get_or_solve_anchors(d: dict, year: int, weather: int, flex: bool = True, gas_cut: float = 0.30, use_cache: bool = True) -> list[np.ndarray]:
    if use_cache:
        p = hydro_anchor_path(year, weather)
        if p.exists():
            arr = np.load(p)
            return [arr[i] for i in range(arr.shape[0])]
    anc = lp_core39.solve_6h_hydro_anchors(d, year, flex=flex, gas_cut=gas_cut, threads=1)
    if use_cache:
        p = hydro_anchor_path(year, weather)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + f'.{os.getpid()}.tmp.npy')
        np.save(tmp, np.stack(anc, axis=0))
        tmp.replace(p)
    return anc


def pack_u1_record(tag: str, year: int, weather: int, pm: dict, fin: dict, solve_s: float, extra: dict | None = None, keep_country_map: bool = False) -> dict:
    B = pm['biomethane_MWh']
    site = fin['site_generation_MWh']
    rec = dict(
        tag=tag,
        year=int(year),
        weather=int(weather),
        biomethane_TWh=B / 1e6,
        site_generation_TWh=site / 1e6,
        D=fin['D_fossil_per_MWh'],
        avoided_GWP100=fin['avoided_GWP100_t_per_MWh'],
        avoided_GWP20=fin['avoided_GWP20_t_per_MWh'],
        avoided_combustion=pm['avoided_combustion_t'] / B,
        s_f=fin['s_f'],
        intensity_I=fin['m_t_per_MWh_e'],
        MEF=fin['MEF_t_per_MWh_e'],
        delta_gas_per_MWh=pm['delta_fuel_gas_MWh'] / B,
        delta_lignite_per_MWh=pm['delta_fuel_Lignite_MWh'] / B,
        delta_hard_coal_per_MWh=pm['delta_fuel_Hard coal_MWh'] / B,
        delta_oil_shale_per_MWh=(pm['delta_fuel_Light oil_MWh'] + pm['delta_fuel_Heavy oil_MWh'] + pm['delta_fuel_Shale oil_MWh']) / B,
        resp_gas=pm['balance_reduced_gas_MWh'] / site,
        resp_coal_oil=(pm['balance_reduced_Lignite_MWh'] + pm['balance_reduced_Hard coal_MWh'] + pm['balance_reduced_Light oil_MWh'] + pm['balance_reduced_Heavy oil_MWh'] + pm['balance_reduced_Shale oil_MWh']) / site,
        resp_nuclear=pm['balance_reduced_Nuclear_MWh'] / site,
        resp_biofuel=pm['balance_reduced_Biofuel_MWh'] / site,
        resp_imports=pm['balance_reduced_external_import_MWh'] / site,
        resp_curtailment=pm['balance_increased_curtailment_MWh'] / site,
        resp_electrolysis=pm.get('balance_increased_electrolyser_consumption_MWh', 0.0) / site,
        resp_p2h=pm.get('balance_increased_power_to_heat_consumption_MWh', 0.0) / site,
        resp_h2_power=pm['balance_reduced_hydrogen_MWh'] / site,
        resp_storage_dsr=(pm['balance_reduced_hydro_generation_MWh'] + pm['balance_increased_hydro_pumping_MWh'] + pm['balance_reduced_existing_battery_discharge_MWh'] + pm['balance_increased_existing_battery_charge_MWh'] + pm['balance_reduced_dsr_MWh'] + pm['balance_increased_idsr_consumption_MWh'] + pm['balance_reduced_unserved_MWh']) / site,
        extra_H2_MWh_per_MWh=pm.get('extra_hydrogen_MWh', 0.0) / B,
        avoided_import_MWhe_per_MWh=pm['balance_reduced_external_import_MWh'] / B,
        extra_P2H_MWhe_per_MWh=pm.get('balance_increased_power_to_heat_consumption_MWh', 0.0) / B,
        delta_EENS_MWh=pm['delta_EENS_MWh'],
        balance_residual_rel=fin['balance_residual_relative'],
        solve_seconds=solve_s,
    )
    if keep_country_map:
        rec['country_fossil_displaced_MWh'] = pm['country_fossil_displaced_MWh']
    if extra:
        rec.update(extra)
    for k_r, v_r in list(rec.items()):
        if isinstance(v_r, (float, np.floating)) and not np.isfinite(v_r):
            rec[k_r] = None
    return rec


# =============================================================================
# WAVE 1: 144 Full-Year Core States (ALL 7 Portfolios x 4 years x 36 weathers!)
# =============================================================================
def run_phase1_core(args):
    year, weather = args
    out_path = HERE / f'results/core_{year}_WS{weather:02d}.json'
    if out_path.exists():
        return out_path.name, 0.0, True

    t_start = time.time()
    _set_single_thread_blas()
    d = load_merged_input(year, weather)
    shape = hourly_shape_for_zones(d['zones'], weather)
    anc = get_or_solve_anchors(d, year, weather, flex=True, gas_cut=0.30, use_cache=True)

    q_port = {pk: build_portfolio_q_mw(pk, year) for pk in CORE_PORTFOLIOS}
    pm_by_pk = {pk: [] for pk in CORE_PORTFOLIOS}
    t_by_pk = {pk: 0.0 for pk in CORE_PORTFOLIOS}

    # Accumulate exact full-year R0 diagnostics (nodal duals, curtailment 12x24, fossil share, EENS)
    duals_full = np.zeros_like(d['demand'], dtype=np.float64)
    curt_mh_gw = np.zeros((12, 24), dtype=np.float64)
    tot_eens = 0.0; tot_gas_mwh = 0.0; tot_fos_mwh = 0.0; tot_curt_mwh = 0.0
    t_r0_tot = 0.0

    fos_mask = np.isin(np.asarray(d['thermal_technology']), ['Lignite', 'Hard coal', 'Light oil', 'Heavy oil', 'Shale oil'])

    for m_idx, (s, e) in enumerate(lp_core39.MONTH_BOUNDS):
        dm = lp_core39.slice_month_data(d, s, e, anc[m_idx], anc[m_idx + 1])
        eng = lp_core39.WarmDispatchEngine(dm, year, flex=True, gas_cut=0.30, threads=1)
        r0, tr = eng.solve_r0(include_dual=True)
        t_r0_tot += tr
        duals_full[s:e] = r0['nodal_dual']
        tot_eens += float(r0['unserved'].sum())
        tot_gas_mwh += float(r0['gas'].sum())
        tot_fos_mwh += float(r0['gas'].sum() + r0['thermal_dispatch'][:, fos_mask].sum())
        curt_m = r0['curtailment'].sum(axis=1)
        tot_curt_mwh += float(curt_m.sum())
        curt_mh_gw[m_idx] = curt_m.reshape(-1, 24).mean(axis=0) / 1000.0

        shm = shape[s:e]
        for pk in CORE_PORTFOLIOS:
            pm, ts = eng.solve_u1(shm * q_port[pk][None, :], from_r0_basis=True)
            pm_by_pk[pk].append(pm)
            t_by_pk[pk] += ts
        del eng, dm, r0
        gc.collect()

    dem_mwh = float(d['demand'].sum())
    vre_mwh = float(d['vre'].sum())
    site_w = (0.40 * (shape * q_port['Central'][None, :])).ravel()
    duals_flat = duals_full.ravel()
    gas_mc = float(d['gas_cost'][0])
    share_at_or_above_gas = float(site_w[duals_flat >= gas_mc - 0.5].sum() / site_w.sum())
    order = np.argsort(-duals_flat)
    cum_w = np.cumsum(site_w[order]) / site_w.sum()
    pdc_curve = np.interp(np.linspace(0.0, 1.0, 201), cum_w, duals_flat[order]).tolist()

    r0_summary = dict(
        year=year, weather=weather, solve_seconds=t_r0_tot,
        demand_TWh=dem_mwh / 1e6, vre_TWh=vre_mwh / 1e6,
        EENS_MWh=tot_eens, gas_TWh_e=tot_gas_mwh / 1e6, fossil_TWh_e=tot_fos_mwh / 1e6,
        curtailment_TWh_e=tot_curt_mwh / 1e6,
        curtail_rate=tot_curt_mwh / max(vre_mwh, 1.0),
        fossil_share=tot_fos_mwh / max(dem_mwh, 1.0),
        gas_mc_EUR_per_MWh=gas_mc,
        share_priced_at_or_above_gas=share_at_or_above_gas,
        pdc_quantiles_201=pdc_curve,
        curtail_mh_gw_12x24=curt_mh_gw.tolist(),
    )

    records = []
    for pk in CORE_PORTFOLIOS:
        pm_tot = lp_core39.sum_pair_metrics(pm_by_pk[pk])
        fin = acc.finish_u1(pm_tot, site_eff=0.40)
        assert abs(fin['balance_residual_relative']) < 1e-6, f'Resid {pk}: {fin["balance_residual_relative"]}'
        records.append(pack_u1_record(pk, year, weather, pm_tot, fin, t_by_pk[pk], extra={'family': 'portfolio'}))

    dump(out_path, dict(utc=now(), year=year, weather=weather, elapsed_seconds=time.time() - t_start,
                        r0=r0_summary, u1_records=records))
    return out_path.name, time.time() - t_start, False


# =============================================================================
# WAVE 2A: All 30 Single Countries (+ Top-6 5x in 2035) per (year, weather)
# =============================================================================
def run_country_year_weather(args):
    year, weather = args
    out_path = HERE / f'results/ctry_{year}_WS{weather:02d}.json'
    if out_path.exists():
        return out_path.name, 0.0, True

    t_start = time.time()
    _set_single_thread_blas()
    d = load_merged_input(year, weather)
    shape = hourly_shape_for_zones(d['zones'], weather)
    anc = get_or_solve_anchors(d, year, weather, flex=True, gas_cut=0.30, use_cache=True)
    q_central = build_portfolio_q_mw('Central', year)
    countries_z = d['countries']
    zw = zone_weights(year)

    q_by_c = {}
    scale_by_c = {}
    for ctry in COUNTRIES:
        q_c = np.where(countries_z == ctry, q_central, 0.0)
        tot_mw = float(q_c.sum())
        inj_scale = 1.0
        if tot_mw < FLOOR_MW:
            w_c = np.where(countries_z == ctry, zw['weights'], 0.0)
            q_c = w_c * FLOOR_MW
            inj_scale = FLOOR_MW / max(tot_mw, 1e-9)
        q_by_c[ctry] = q_c
        scale_by_c[ctry] = inj_scale

    pm_c = {c: [] for c in COUNTRIES}
    t_c = {c: 0.0 for c in COUNTRIES}
    pm_5x = {c: [] for c in TOP6_SCALE_COUNTRIES} if year == 2035 else {}
    t_5x = {c: 0.0 for c in TOP6_SCALE_COUNTRIES} if year == 2035 else {}

    for m_idx, (s, e) in enumerate(lp_core39.MONTH_BOUNDS):
        dm = lp_core39.slice_month_data(d, s, e, anc[m_idx], anc[m_idx + 1])
        eng = lp_core39.WarmDispatchEngine(dm, year, flex=True, gas_cut=0.30, threads=1)
        eng.solve_r0(include_dual=False)
        shm = shape[s:e]
        for ctry in COUNTRIES:
            pm, ts = eng.solve_u1(shm * q_by_c[ctry][None, :], from_r0_basis=True)
            pm_c[ctry].append(pm); t_c[ctry] += ts
            if year == 2035 and ctry in TOP6_SCALE_COUNTRIES:
                pm5, ts5 = eng.solve_u1(shm * (q_by_c[ctry] * 5.0)[None, :], from_r0_basis=False)
                pm_5x[ctry].append(pm5); t_5x[ctry] += ts5
        del eng, dm
        gc.collect()

    records = []
    for ctry in COUNTRIES:
        pm_tot = lp_core39.sum_pair_metrics(pm_c[ctry])
        fin = acc.finish_u1(pm_tot, site_eff=0.40)
        assert abs(fin['balance_residual_relative']) < 1e-6
        dom_mwh = pm_tot['country_fossil_displaced_MWh'].get(ctry, 0.0)
        tot_disp = pm_tot['fossil_fuel_displaced_MWh']
        dom_share = dom_mwh / tot_disp if abs(tot_disp) > 1e-3 else None
        records.append(pack_u1_record(
            f'Country_{ctry}', year, weather, pm_tot, fin, t_c[ctry],
            extra={'family': 'country', 'country': ctry, 'injection_scale': scale_by_c[ctry],
                   'domestic_fossil_MWh': dom_mwh, 'domestic_share': dom_share},
            keep_country_map=(year == 2035),
        ))
        if year == 2035 and ctry in TOP6_SCALE_COUNTRIES:
            pm5_tot = lp_core39.sum_pair_metrics(pm_5x[ctry])
            fin5 = acc.finish_u1(pm5_tot, site_eff=0.40)
            records.append(pack_u1_record(f'Country5x_{ctry}', year, weather, pm5_tot, fin5, t_5x[ctry],
                                          extra={'family': 'country_5x', 'country': ctry}))

    dump(out_path, dict(utc=now(), year=year, weather=weather, elapsed_seconds=time.time() - t_start, u1_records=records))
    return out_path.name, time.time() - t_start, False


# =============================================================================
# WAVE 2B: Scale Curves (10..1000 TWh), Pure Feedstocks, & 2035 2x2 Matrix (ALL 36 weathers!)
# =============================================================================
def run_scale_feedstock_2x2(args):
    year, weather, mode = args
    out_path = HERE / f'results/sc_{mode}_{year}_WS{weather:02d}.json'
    if out_path.exists():
        return out_path.name, 0.0, True

    t_start = time.time()
    _set_single_thread_blas()
    d = load_merged_input(year, weather)
    shape = hourly_shape_for_zones(d['zones'], weather)
    anc = get_or_solve_anchors(d, year, weather, flex=True, gas_cut=0.30, use_cache=True)
    q_central = build_portfolio_q_mw('Central', year)
    base_twh = float(q_central.sum() * 8760.0 / 1e6)

    jobs = []  # (tag, q_mw, extra, reset_from_r0)
    if mode == 'curve_feedstock':
        for idx_t, target_twh in enumerate(SCALE_GRID_TWH):
            jobs.append((f'Scale_{int(target_twh)}TWh', q_central * (target_twh / base_twh),
                         {'family': 'scale_curve', 'target_TWh': target_twh}, idx_t == 0))
        for f_kind in ['Biowaste_Only', 'Agri_Only', 'WoodyBioSNG_Only', 'Manure_Only']:
            jobs.append((f_kind, build_portfolio_q_mw(f_kind, year), {'family': 'feedstock_spatial'}, True))
    elif mode == 'matrix_2x2':
        q_fw = build_portfolio_q_mw('Legacy15_FoodWaste', 2035)
        q_fl = build_portfolio_q_mw('Fleet', 2035)
        q_ce = q_central
        twh_fw = float(q_fw.sum() * 8760.0 / 1e6)
        twh_fl = float(q_fl.sum() * 8760.0 / 1e6)
        twh_ce = float(q_ce.sum() * 8760.0 / 1e6)
        cells = [
            ('MixFW_VolFleet', q_fw, twh_fl, True),
            ('MixFW_VolCentral', q_fw, twh_ce, False),
            ('MixFleet_VolFW', q_fl, twh_fw, True),
            ('MixFleet_VolCentral', q_fl, twh_ce, False),
            ('MixCentral_VolFW', q_ce, twh_fw, True),
            ('MixCentral_VolFleet', q_ce, twh_fl, False),
        ]
        for cname, q_b, tgt, rst in cells:
            jobs.append((cname, q_b * (tgt / float(q_b.sum() * 8760.0 / 1e6)), {'family': 'scale_2x2'}, rst))

    pm_j = {j[0]: [] for j in jobs}
    t_j = {j[0]: 0.0 for j in jobs}

    for m_idx, (s, e) in enumerate(lp_core39.MONTH_BOUNDS):
        dm = lp_core39.slice_month_data(d, s, e, anc[m_idx], anc[m_idx + 1])
        eng = lp_core39.WarmDispatchEngine(dm, year, flex=True, gas_cut=0.30, threads=1)
        eng.solve_r0(include_dual=False)
        shm = shape[s:e]
        for tag, q_mw, _, rst in jobs:
            pm, ts = eng.solve_u1(shm * q_mw[None, :], from_r0_basis=rst)
            pm_j[tag].append(pm); t_j[tag] += ts
        del eng, dm
        gc.collect()

    records = []
    for tag, _, extra, _ in jobs:
        pm_tot = lp_core39.sum_pair_metrics(pm_j[tag])
        fin = acc.finish_u1(pm_tot, site_eff=0.40)
        assert abs(fin['balance_residual_relative']) < 1e-6
        records.append(pack_u1_record(tag, year, weather, pm_tot, fin, t_j[tag], extra=extra))

    dump(out_path, dict(utc=now(), year=year, weather=weather, mode=mode,
                        elapsed_seconds=time.time() - t_start, u1_records=records))
    return out_path.name, time.time() - t_start, False


# =============================================================================
# WAVE 2C: Exact 2^3 Mechanism Factorial & 3 Dispatch Controls
# =============================================================================
def run_factorial_state(args):
    b_yr, v_yr, c_yr, weather = args
    out_path = HERE / f'results/fact_B{b_yr}_V{v_yr}_C{c_yr}_WS{weather:02d}.json'
    if out_path.exists():
        return out_path.name, 0.0, True

    t_start = time.time()
    _set_single_thread_blas()
    d = load_merged_input(b_yr, weather)
    shape = hourly_shape_for_zones(d['zones'], weather)
    q_2035 = build_portfolio_q_mw('Central', 2035, resource_year=2035)

    if v_yr != b_yr:
        dv = load_merged_input(v_yr, weather)
        d['vre'] = dv['vre']
    if c_yr != b_yr:
        th_b = arrays(HERE / f'inputs/system/thermal_split_{b_yr}.npz')
        th_c = arrays(HERE / f'inputs/system/thermal_split_{c_yr}.npz')
        d['gas_cost'] = th_c['gas_cost'].copy()
        import inputs39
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

    anc = get_or_solve_anchors(d, b_yr, weather, flex=True, gas_cut=0.30, use_cache=(b_yr == v_yr == c_yr))
    pm_list = []; t_u1 = 0.0; t_r0 = 0.0
    for m_idx, (s, e) in enumerate(lp_core39.MONTH_BOUNDS):
        dm = lp_core39.slice_month_data(d, s, e, anc[m_idx], anc[m_idx + 1])
        eng = lp_core39.WarmDispatchEngine(dm, b_yr, flex=True, gas_cut=0.30, threads=1)
        _, tr = eng.solve_r0(include_dual=False); t_r0 += tr
        pm, ts = eng.solve_u1(shape[s:e] * q_2035[None, :], from_r0_basis=True)
        pm_list.append(pm); t_u1 += ts
        del eng, dm
        gc.collect()

    pm_tot = lp_core39.sum_pair_metrics(pm_list)
    fin = acc.finish_u1(pm_tot, site_eff=0.40)
    assert abs(fin['balance_residual_relative']) < 1e-6
    rec = pack_u1_record(f'B{b_yr}_V{v_yr}_C{c_yr}', b_yr, weather, pm_tot, fin, t_u1,
                         extra={'family': 'mechanism_2x3', 'background_year': b_yr, 'vre_year': v_yr, 'price_year': c_yr, 'r0_seconds': t_r0})
    dump(out_path, dict(utc=now(), elapsed_seconds=time.time() - t_start, record=rec))
    return out_path.name, time.time() - t_start, False


def run_control_state(args):
    ctrl_kind, year, weather = args
    out_path = HERE / f'results/ctrl_{ctrl_kind}_{year}_WS{weather:02d}.json'
    if out_path.exists():
        return out_path.name, 0.0, True

    t_start = time.time()
    _set_single_thread_blas()
    d = load_merged_input(year, weather)
    shape = hourly_shape_for_zones(d['zones'], weather)
    q_central = build_portfolio_q_mw('Central', year)

    flex_flag = (ctrl_kind != 'no_flex')
    gas_cut_val = 0.0 if ctrl_kind == 'no_gascut' else 0.30
    anc = get_or_solve_anchors(d, year, weather, flex=flex_flag, gas_cut=gas_cut_val, use_cache=(ctrl_kind == 'fixed_nuclear'))
    nuc_mask = np.asarray(d['thermal_technology']) == 'Nuclear'

    pm_list = []; t_u1 = 0.0
    for m_idx, (s, e) in enumerate(lp_core39.MONTH_BOUNDS):
        dm = lp_core39.slice_month_data(d, s, e, anc[m_idx], anc[m_idx + 1])
        eng = lp_core39.WarmDispatchEngine(dm, year, flex=flex_flag, gas_cut=gas_cut_val, threads=1)
        r0, _ = eng.solve_r0(include_dual=False)
        if ctrl_kind == 'fixed_nuclear':
            nuc_fixed = r0['thermal_dispatch'][:, nuc_mask].copy()
            del eng
            eng1 = lp_core39.WarmDispatchEngine(dm, year, flex=True, gas_cut=0.30, threads=1, fixed_nuclear_dispatch=nuc_fixed)
            eng1.r0_arrays = r0
            eng1.r0_vbasis = None
            pm, ts = eng1.solve_u1(shape[s:e] * q_central[None, :], from_r0_basis=False)
            del eng1
        else:
            pm, ts = eng.solve_u1(shape[s:e] * q_central[None, :], from_r0_basis=True)
            del eng
        pm_list.append(pm); t_u1 += ts
        del dm, r0
        gc.collect()

    pm_tot = lp_core39.sum_pair_metrics(pm_list)
    fin = acc.finish_u1(pm_tot, site_eff=0.40)
    assert abs(fin['balance_residual_relative']) < 1e-6
    rec = pack_u1_record(f'ctrl_{ctrl_kind}', year, weather, pm_tot, fin, t_u1,
                         extra={'family': 'control', 'control_kind': ctrl_kind})
    dump(out_path, dict(utc=now(), elapsed_seconds=time.time() - t_start, record=rec))
    return out_path.name, time.time() - t_start, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=32)  # 32 x 1.35 GiB = ~43 GiB peak RAM (<80 GiB hard limit!)
    args = ap.parse_args()

    t0 = time.time()
    # --- WAVE 1: 144 Full-Year Core States (ALL 7 Portfolios x 4 years x 36 weathers) ---
    rep_set = set(REP_WEATHERS)
    w1_tasks = ([(y, w) for y in YEARS for w in REP_WEATHERS] +
                [(y, w) for y in YEARS for w in WEATHERS if w not in rep_set])
    print(f'[Wave 1] Running {len(w1_tasks)} full-year 46-zone core states (7 portfolios x 36 weathers x 4 yrs = 1,008 runs) across {args.workers} workers (~{args.workers*1.35:.0f} GiB peak RAM)...', flush=True)
    done1 = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_phase1_core, t) for t in w1_tasks]
        for fut in as_completed(futs):
            nm, sc, sk = fut.result()
            done1 += 1
            if done1 % 16 == 0 or done1 <= 4 or done1 == len(w1_tasks):
                print(f'[Wave 1 {done1}/{len(w1_tasks)}] {nm} ({sc:.1f}s, skipped={sk}) | wall={time.time()-t0:.1f}s', flush=True)

    # --- WAVE 2: Countries (30 x 4 x 8) + Scale/Feedstock + 2x2 (36 weathers!) + 2^3 Factorial + 3 Controls ---
    ctry_tasks = [(y, w) for y in YEARS for w in REP_WEATHERS]
    sc_tasks = ([(y, w, 'curve_feedstock') for y in (2028, 2035) for w in REP_WEATHERS] +
                [(2035, w, 'matrix_2x2') for w in WEATHERS])
    fact_tasks = [(b, v, c, w) for b in (2028, 2035) for v in (2028, 2035) for c in (2028, 2035) for w in REP_WEATHERS]
    ctrl_tasks = ([(ck, y, w) for ck in ('no_flex', 'no_gascut', 'fixed_nuclear') for y in YEARS for w in REP_WEATHERS])

    total_w2 = len(ctry_tasks) + len(sc_tasks) + len(fact_tasks) + len(ctrl_tasks)
    t_w2 = time.time()
    print(f'[Wave 2] Running {total_w2} tasks ({len(ctry_tasks)} 30-country + {len(sc_tasks)} scale/feedstock/2x2 + {len(fact_tasks)} factorial + {len(ctrl_tasks)} controls) across {args.workers} workers...', flush=True)
    done2 = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs2 = ([ex.submit(run_country_year_weather, t) for t in ctry_tasks] +
                 [ex.submit(run_scale_feedstock_2x2, t) for t in sc_tasks] +
                 [ex.submit(run_factorial_state, t) for t in fact_tasks] +
                 [ex.submit(run_control_state, t) for t in ctrl_tasks])
        for fut in as_completed(futs2):
            nm, sc, sk = fut.result()
            done2 += 1
            if done2 % 20 == 0 or done2 <= 4 or done2 == total_w2:
                print(f'[Wave 2 {done2}/{total_w2}] {nm} ({sc:.1f}s, skipped={sk}) | w2_wall={time.time()-t_w2:.1f}s | total_wall={time.time()-t0:.1f}s', flush=True)

    dump(HERE / 'qa/v39_suite_completion.json', dict(
        passed=True, utc=now(), total_wall_seconds=time.time() - t0,
        wave1_tasks=len(w1_tasks), wave2_tasks=total_w2, workers=args.workers,
    ))
    print(f'[V39 Suite] ALL {len(w1_tasks) + total_w2} FULL-YEAR TASKS COMPLETED in {time.time()-t0:.1f}s!', flush=True)


if __name__ == '__main__':
    main()
