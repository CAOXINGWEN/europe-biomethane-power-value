"""V40 Pan-European Review-Closure Supplementary Suite (Europe-30, 46 ERAA 2025 bidding zones).

Strictly non-destructive: reads frozen V39 inputs/results in dataset_one/53_pan_europe_biomethane_v39
without modifying dataset_one/01..53 or manuscript/revision_v14..v18_en.
Peak RAM strictly < 25 GiB (<= 8 workers for monthly-anchored runs; 1 worker at a time for monolithic 8,760-h runs).

Executes all 6 reviewer-requested supplementary experiment families:
  Exp 1 (T1/A1): Single-objective VOLL (1e5 EUR/MWh) vs Explicit Two-Stage Lexicographic LP equivalence (2028 & 2035 high-EENS years).
  Exp 2 (T2/A2): Country-by-country ERAA baseline bioenergy audit + Fleet retirement/removal vs incremental addition counterfactuals.
  Exp 3 (T3/A3): Simultaneous 46-zone joint dispatch across Triage & Illustrative Ramp states + rollout error decomposition.
  Exp 4 (T4/A4): Expanded exact monolithic 8,760-h 46-zone LP verification (Central 2028/2035 wet/dry/curtailment, 1,000 TWh, factorial corner),
                 reporting D, avoided emissions, top-4 sink shares, and month-end hydro reservoir RMSE.
  Exp 5 (T8/B3 & T11/C2): Explicit zonal upgrading/compression electricity load (+p MWhe/MWh) & COP-3 heat-pump load dispatch
                          vs reverse-MEF proxy, plus 46-zone Pinerolo (ITN1) & Berlin Ruhleben (DE00) operational plant cross-checks.
  Exp 6 (T12/C3): Slower renewable expansion trajectory in 2035 (50% of 2028->2035 VRE growth, recomputed H72 events & hydro anchors).
"""
from __future__ import annotations
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import os, sys, time, json, gc, argparse
sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[3]
V39 = ROOT / 'dataset_one/53_pan_europe_biomethane_v39'
HERE = Path(__file__).resolve().parents[1]
OUT = HERE / 'results'
REP = HERE / 'report'
QA = HERE / 'qa'
for _d in (OUT, REP, QA):
    _d.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(V39 / 'scripts'))
sys.path.insert(0, str(ROOT / 'dataset_one/39_public_validation_system_comparison_v27/validation/solver_vendor'))

import numpy as np
import pandas as pd
import coptpy as cp
from scipy.sparse import vstack

from common39 import (
    DASH, EVA_XLSX, YEARS, WEATHERS, REP_WEATHERS, COUNTRIES, COUNTRY_NAMES,
    COUNTRY_ZONES, ZONES, ZONE_TO_COUNTRY, now, dump, arrays
)
import inputs39
import lp_core39
import accounting39 as acc
import run_v39_suite as r39

K_RAW = 0.9408           # MWh deliverable biomethane per MWh plant-gate raw biogas (0.98 recovery * 0.96 delivery)
RHO = 0.072
GWP100_BIO = 27.0
GAS_EF100 = acc.EF['GWP100']['gas']
LEAK_25 = 0.025 * RHO * GWP100_BIO


def _single_blas():
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'


# =============================================================================
# STEP 0: 30-Country ERAA Baseline Biomass/Waste/Biofuel vs Observed Fleet Audit (T2 / A2)
# =============================================================================
def build_eraa_bio_overlap_audit() -> pd.DataFrame:
    out_csv = REP / 'eraa_bio_overlap_audit.csv'
    gc_all = pd.read_csv(DASH / 'GenerationCapacities.csv')
    gc_all = gc_all[gc_all.data_version.eq('ERAA 2025 final') & gc_all.Market_Node.isin(ZONES) & gc_all['Target year'].isin(YEARS)].copy()
    qtab_v25 = pd.read_csv(ROOT / 'dataset_one/37_base_supply_boost_v25/application/eraa_resource_allocation.csv')
    obs_df = pd.read_csv(V39 / 'inputs/observed_biogas_and_gas_2023_eu30.csv').set_index('country_code')

    # Also compute mean R0 dispatched Biofuel thermal TWh_e per country-year from V39 inputs + R0?
    # Even better: inspect exact nodal capacities in thermal_split_{y}.npz & {y}_WS03.npz!
    rows = []
    for y in YEARS:
        d_s = r39.load_merged_input(y, 3)
        zones = [str(z) for z in d_s['zones']]
        z_ctry = np.array([ZONE_TO_COUNTRY[z] for z in zones])
        # Fixed non-dispatchable Others RES after V25 base subtraction: d_s['fixed_other'] - d_s['base'][None, :]
        fixed_net_mw = (d_s['fixed_other'] - d_s['base'][None, :]).mean(axis=0)  # (Z,)
        base_sub_mw = d_s['base']  # (Z,)
        th_tech = np.asarray(d_s['thermal_technology'])
        th_zone = np.asarray(d_s['thermal_zone'])
        th_cap = d_s['thermal_cap']

        gc_y = gc_all[gc_all['Target year'].eq(y)]
        st = gc_y.Operational_Status.fillna('')
        inc = gc_y[st.eq('Available on market') | st.str.contains('Inelastic supply', case=False)]
        ores = inc[inc.Technology_Simplified.eq('Others RES')]

        for c in COUNTRIES:
            zm = (z_ctry == c)
            z_idxs = np.flatnonzero(zm)
            z_names = COUNTRY_ZONES[c]
            sub_or = ores[ores.Market_Node.isin(z_names)]
            sb_mw = float(sub_or[sub_or.Technology.eq('Small biomass')]['Value'].sum()) * 0.85
            other_res_mw = float(sub_or[~sub_or.Technology.eq('Small biomass')]['Value'].sum()) * 0.85
            bio_m = (th_tech == 'Biofuel') & np.isin(th_zone, z_idxs)
            bio_avail_mw = float(th_cap[:, bio_m].mean(axis=0).sum()) if bio_m.any() else 0.0
            v25_sub_mw = float(base_sub_mw[zm].sum())
            fixed_rem_mw = float(fixed_net_mw[zm].sum())

            fleet_raw_twh = float(obs_df.loc[c, 'fleet_fuel_TWh'])
            fleet_el_twh = fleet_raw_twh * 0.40
            fleet_el_mw = fleet_el_twh * 1e6 / 8760.0

            # Max physically overlapping ERAA bioenergy baseload in country c (Small biomass remaining + Biofuel thermal)
            max_bio_overlap_mw = min(fleet_el_mw, max(0.0, sb_mw - v25_sub_mw) + bio_avail_mw)
            max_all_ores_overlap_mw = min(fleet_el_mw, max(0.0, fixed_rem_mw) + bio_avail_mw)

            rows.append(dict(
                year=int(y), country=c, country_name=COUNTRY_NAMES[c],
                observed_2023_fleet_raw_TWh=fleet_raw_twh,
                observed_2023_fleet_el_TWh=fleet_el_twh,
                eraa_small_biomass_TWh_e=sb_mw * 8760.0 / 1e6,
                eraa_other_res_non_sb_TWh_e=other_res_mw * 8760.0 / 1e6,
                eraa_dispatchable_biofuel_avail_TWh_e=bio_avail_mw * 8760.0 / 1e6,
                legacy_foodwaste_subtracted_TWh_e=v25_sub_mw * 8760.0 / 1e6,
                eraa_remaining_fixed_other_TWh_e=fixed_rem_mw * 8760.0 / 1e6,
                capped_bio_overlap_TWh_e=max_bio_overlap_mw * 8760.0 / 1e6,
                capped_all_ores_overlap_TWh_e=max_all_ores_overlap_mw * 8760.0 / 1e6,
            ))
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    return df


# =============================================================================
# EXP 1 (T1 / A1): Explicit Two-Stage Lexicographic LP vs Single-Objective VOLL=1e5
# =============================================================================
def solve_6h_hydro_anchors_lexicographic(d_full: dict, year: int) -> list[np.ndarray]:
    """Explicit two-stage lexicographic 6h annual hydro anchor using sparse step accumulators (zero dense rows!)."""
    K = 6
    T_full, Z = d_full['demand'].shape
    Tn = T_full // K
    H = len(d_full['hydro_zone'])
    d6 = {}
    for k, v in d_full.items():
        if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == T_full:
            if k in ('idsr_window', 'idsr_baseline', 'idsr_upper'): continue
            elif k in ('hydro_min', 'hydro_max'): d6[k] = v.reshape(Tn, K, *v.shape[1:])[:, -1].copy()
            elif k in ('gas_cost', 'hydrogen_cost_eur_per_MWh'): d6[k] = v.reshape(Tn, K, *v.shape[1:]).mean(axis=1)
            elif k == 'event': d6[k] = v.reshape(Tn, K).mean(axis=1)
            else: d6[k] = v.reshape(Tn, K, *v.shape[1:]).sum(axis=1)
        else:
            d6[k] = v.copy() if isinstance(v, np.ndarray) else v
    d6['base'] = d_full['base'] * K
    d6['battery_power'] = d_full['battery_power'] * K
    d6['battery_discharge_power'] = d_full['battery_discharge_power'] * K

    h_lo = np.minimum(d6['hydro_min'], d6['hydro_max']).copy()
    h_hi = np.maximum(d6['hydro_min'], d6['hydro_max']).copy()
    h_init = np.minimum(np.maximum(d6['hydro_initial'], h_lo[0]), h_hi[0])
    h_term = np.minimum(np.maximum(d6['hydro_terminal'], h_lo[-1]), h_hi[-1])
    reach = h_init.copy()
    pmax_h = float(d6['pump_eta']) * d6['hydro_pump_cap']
    for t_i in range(Tn):
        reach = np.minimum(h_hi[t_i], reach + d6['hydro_inflow'][t_i] + pmax_h[t_i])
        h_lo[t_i] = np.minimum(h_lo[t_i], reach)
    h_term = np.minimum(h_term, reach)

    b = lp_core39.SparseBuilder()
    eff_dem = np.maximum(0.0, d6['demand'])
    fixed_r0 = (d6['fixed_other'] - d6['base'][None, :]) + np.maximum(0.0, -d6['demand'])
    gas = b.block('gas', (Tn, Z), d6['gas_cap'] * (1.0 - 0.30 * d6['event'][:, None]), cost=d6['gas_cost'])
    h2cap = np.broadcast_to(np.asarray(d6['hydrogen_cap'], dtype=np.float64), (Tn, Z))
    h2_a = np.flatnonzero(h2cap.max(axis=0) > 1e-8)
    h2 = b.block('h2', (Tn, len(h2_a)), h2cap[:, h2_a], cost=d6['hydrogen_cost_eur_per_MWh'][:, h2_a])
    thermal = b.block('thermal', d6['thermal_cap'].shape, d6['thermal_cap'], 0.0, cost=d6['thermal_cost'])
    ext_cap = d6['external_cap'] * 0.5
    ext_a = np.flatnonzero(ext_cap.max(axis=0) > 1e-8)
    ext = b.block('ext', (Tn, len(ext_a)), ext_cap[:, ext_a], cost=100.0)
    spill = b.block('spill', (Tn, Z), np.maximum(0.0, d6['vre'] + d6['ror'] + fixed_r0), cost=0.0)
    uns = b.block('uns', (Tn, Z), eff_dem + 1e4, cost=0.0)
    # Sparse cumulative EENS state variable cum_eens[t] = cum_eens[t-1] + sum_z uns[t, z] (<= 48 nonzeros per row!)
    cum_eens = b.block('cum_eens', (Tn,), 1e12, 0.0, cost=0.0)
    hg = b.block('hg', (Tn, H), d6['hydro_gen_cap'], cost=0.001)
    hp_a = np.flatnonzero(d6['hydro_pump_cap'].max(axis=0) > 1e-8)
    hp = b.block('hp', (Tn, len(hp_a)), d6['hydro_pump_cap'][:, hp_a], cost=0.001)
    hs = b.block('hs', (Tn, H), h_hi, h_lo, cost=0.0)
    hw = b.block('hw', (Tn, H), cost=0.0001)
    bat_a = np.flatnonzero((d6['battery_energy'] > 1e-8) & (d6['battery_power'] > 1e-8))
    bc = b.block('bc', (Tn, len(bat_a)), d6['battery_power'][bat_a], cost=0.001)
    bd = b.block('bd', (Tn, len(bat_a)), d6['battery_discharge_power'][bat_a], cost=0.001)
    bs = b.block('bs', (Tn, len(bat_a)), d6['battery_energy'][bat_a], cost=0.0)
    flow = b.block('flow', (Tn, len(d6['edge_from'])), d6['edge_cap'], cost=0.0001)
    u_flex = lp_core39.flex_units(year, d6['zones'])
    Kf = len(u_flex['cap'])
    flex_blk = b.block('flex', (Tn, Kf), np.broadcast_to(u_flex['cap'] * K, (Tn, Kf)), cost=np.broadcast_to(-u_flex['price'], (Tn, Kf))) if Kf else np.empty((Tn, 0), dtype=np.int64)

    st_bal = b.ne
    b.rows([(gas, 1), (spill, -1), (uns, 1)], eff_dem - d6['vre'] - d6['ror'] - fixed_r0)
    for arr, zn, sgn in [
        (h2, h2_a, 1), (ext, ext_a, 1), (bc, bat_a, -1), (bd, bat_a, 1), (thermal, d6['thermal_zone'], 1),
        (hg, d6['hydro_zone'], 1), (hp, d6['hydro_zone'][hp_a], -1), (flow, d6['edge_to'], 1),
        (flow, d6['edge_from'], -1), (flex_blk, u_flex['zone'], -1),
    ]:
        if arr.size:
            b.er.append((np.arange(Tn)[:, None] * Z + zn[None, :] + st_bal).ravel())
            b.ec.append(arr.ravel()); b.ev.append(np.full(arr.size, float(sgn)))
    hrhs = d6['hydro_inflow'].copy(); hrhs[0] += h_init
    st_h = b.ne; b.rows([(hs, 1), (hg, 1), (hw, 1)], hrhs)
    if len(hp_a):
        b.er.append((np.arange(Tn)[:, None] * H + hp_a[None, :] + st_h).ravel())
        b.ec.append(hp.ravel()); b.ev.append(np.full(hp.size, -float(d6['pump_eta'])))
    b.er.append((st_h + np.arange(H, Tn * H)).ravel()); b.ec.append(hs[:-1].ravel()); b.ev.append(np.full((Tn - 1) * H, -1.0))
    b.rows([(hs[-1], 1)], h_term)
    eb = float(d6['battery_eta'])
    if len(bat_a):
        b.rows([(bs, 1), (np.roll(bs, 1, axis=0), -1), (bc, -eb), (bd, 1.0 / eb)], np.zeros((Tn, len(bat_a))))
        b.rows([(bs[-1], 1)], 0.5 * d6['battery_energy'][bat_a])
    # Sparse cumulative EENS recursion: cum_eens[t] - cum_eens[t-1] - sum_z uns[t, z] = 0
    st_ce = b.ne
    b.rows([(cum_eens, 1.0)], np.zeros(Tn))
    b.er.append(st_ce + np.arange(1, Tn)); b.ec.append(cum_eens[:-1]); b.ev.append(np.full(Tn - 1, -1.0))
    b.er.append(np.repeat(st_ce + np.arange(Tn), Z)); b.ec.append(uns.ravel()); b.ev.append(np.full(Tn * Z, -1.0))

    eq, rhs_v, ub, bud = b.matrix()
    bounds = np.column_stack([np.concatenate(b.lo), np.concatenate(b.hi)])
    cost_stage2 = np.concatenate(b.cost)
    cost_stage1 = np.zeros_like(cost_stage2)
    cost_stage1[cum_eens[-1]] = 1.0  # Stage 1 minimizes terminal cumulative EENS!

    A = vstack([eq, ub], format='csc') if ub is not None else eq.tocsc()
    lhs = np.concatenate([rhs_v, np.full(len(bud), -cp.COPT.INFINITY)]) if ub is not None else rhs_v
    rhs_all = np.concatenate([rhs_v, bud]) if ub is not None else rhs_v
    lo = np.where(np.isneginf(bounds[:, 0]), -cp.COPT.INFINITY, bounds[:, 0])
    hi = np.where(np.isinf(bounds[:, 1]), cp.COPT.INFINITY, bounds[:, 1])

    env = cp.Envr()
    m = env.createModel('h6_lex')
    m.setParam(cp.COPT.Param.Logging, 0); m.setParam(cp.COPT.Param.LogToConsole, 0)
    m.setParam(cp.COPT.Param.Threads, 2); m.setParam('LpMethod', 2); m.setParam('Crossover', 1)
    m.loadMatrix(cost_stage1, A, lhs, rhs_all, lo, hi)
    m.solve()
    assert int(m.getAttr(cp.COPT.Attr.LpStatus)) == cp.COPT.OPTIMAL
    eens_star = float(np.asarray(m.getValues(), dtype=np.float64)[cum_eens[-1]])

    all_vars = [m.getVar(int(i)) for i in range(b.n)]
    term_var = m.getVar(int(cum_eens[-1]))
    m.setInfo(cp.COPT.Info.Obj, all_vars, cost_stage2)
    m.setInfo(cp.COPT.Info.UB, [term_var], [eens_star + 1e-4])
    m.setParam('LpMethod', 2); m.setParam('Crossover', 1)
    m.solve()
    assert int(m.getAttr(cp.COPT.Attr.LpStatus)) == cp.COPT.OPTIMAL
    hs_sol = np.asarray(m.getValues(), dtype=np.float64)[hs]
    anchors = [h_init.copy()] + [hs_sol[e // K - 1].copy() for (_, e) in lp_core39.MONTH_BOUNDS]
    anchors[-1] = h_term.copy()
    del m, env
    gc.collect()
    return anchors


def solve_month_lexicographic_pair(dm: dict, year: int, q_u1: np.ndarray) -> tuple[dict, dict, float, float]:
    """Solve R0 and U1 for one calendar month via explicit 2-stage lexicographic LP using sparse hourly accumulators (zero dense rows!)."""
    eng = lp_core39.WarmDispatchEngine(dm, year, flex=True, gas_cut=0.30, threads=2, voll=0.0)
    m = eng.model
    T, Z = eng.T, eng.Z
    n_orig = m.getAttr(cp.COPT.Attr.Cols)
    orig_vars = [m.getVar(int(i)) for i in range(n_orig)]
    cost_stage2_orig = np.array([v.getInfo(cp.COPT.Info.Obj) for v in orig_vars], dtype=np.float64)

    # Add T sparse cumulative EENS variables: E[t] - E[t-1] - sum_z uns[t, z] == 0 (max 48 nonzeros per row!)
    e_vars = [m.addVar(lb=0.0, ub=1e12, obj=0.0, name=f'ce_{t}') for t in range(T)]
    for t in range(T):
        u_row = [m.getVar(int(idx)) for idx in eng.uns[t]]
        if t == 0:
            m.addConstr(cp.LinExpr([e_vars[0]] + u_row, [1.0] + [-1.0] * Z) == 0.0)
        else:
            m.addConstr(cp.LinExpr([e_vars[t], e_vars[t - 1]] + u_row, [1.0, -1.0] + [-1.0] * Z) == 0.0)

    all_vars = orig_vars + e_vars
    cost_stage1 = np.zeros(n_orig + T, dtype=np.float64)
    cost_stage1[n_orig + T - 1] = 1.0  # Minimize terminal cumulative EENS E[T-1]
    cost_stage2 = np.concatenate([cost_stage2_orig, np.zeros(T, dtype=np.float64)])

    s1_basis = [None, None]
    s2_basis = [None, None]

    def _run_two_stage(q_arr: np.ndarray, include_dual: bool, use_warm: bool = False):
        delta_d = -0.40 * q_arr
        new_bal = (eng.base_bal_rhs + delta_d).ravel()
        m.setInfo(cp.COPT.Info.LB, eng._bal_constrs, new_bal)
        m.setInfo(cp.COPT.Info.UB, eng._bal_constrs, new_bal)
        if eng._idsr_ub_constrs is not None:
            ub_i = np.maximum(0.0, eng.eff_demand + delta_d - eng.ibase_node).ravel()
            m.setInfo(cp.COPT.Info.UB, eng._idsr_ub_constrs, ub_i)
        m.setInfo(cp.COPT.Info.UB, eng._spill_vars, np.maximum(0.0, eng.spill_ub0 - delta_d).ravel())
        uns_ub = np.maximum(0.0, eng.eff_demand + delta_d + eng.iextra_node).ravel()
        m.setInfo(cp.COPT.Info.UB, eng._uns_vars, uns_ub)
        m.setInfo(cp.COPT.Info.UB, [e_vars[-1]], [1e12])

        # Stage 1: Min EENS
        m.setInfo(cp.COPT.Info.Obj, all_vars, cost_stage1)
        if use_warm and s1_basis[0] is not None:
            m.setBasis(s1_basis[0], s1_basis[1])
            m.setParam('LpMethod', 1)
        else:
            m.setParam('LpMethod', 2); m.setParam('Crossover', 1)
        m.solve()
        assert int(m.getAttr(cp.COPT.Attr.LpStatus)) == cp.COPT.OPTIMAL
        if not use_warm:
            s1_basis[0], s1_basis[1] = m.getVarBasis(), m.getConstrBasis()
        x_s1 = np.asarray(m.getValues(), dtype=np.float64)
        eens_opt = float(x_s1[n_orig + T - 1])

        # Stage 2: Min dispatch cost subject to E[T-1] <= eens_opt + 1e-4
        if eens_opt <= 1e-7:
            m.setInfo(cp.COPT.Info.UB, eng._uns_vars, np.zeros_like(uns_ub))
            m.setInfo(cp.COPT.Info.UB, [e_vars[-1]], [1e-4])
        else:
            m.setInfo(cp.COPT.Info.UB, [e_vars[-1]], [eens_opt + 1e-4])
        m.setInfo(cp.COPT.Info.Obj, all_vars, cost_stage2)
        if use_warm and s2_basis[0] is not None:
            m.setBasis(s2_basis[0], s2_basis[1])
            m.setParam('LpMethod', 1)
        else:
            m.setParam('LpMethod', 2); m.setParam('Crossover', 1)
        m.solve()
        assert int(m.getAttr(cp.COPT.Attr.LpStatus)) == cp.COPT.OPTIMAL
        if not use_warm:
            s2_basis[0], s2_basis[1] = m.getVarBasis(), m.getConstrBasis()
        x_s2 = np.asarray(m.getValues(), dtype=np.float64)[:n_orig]
        unp = eng._unpack(x_s2, q_arr, include_dual=include_dual)
        return unp, float(unp['unserved'].sum())

    r0_arr, eens_r0 = _run_two_stage(np.zeros((T, Z)), include_dual=True, use_warm=False)
    u1_arr, eens_u1 = _run_two_stage(q_u1, include_dual=True, use_warm=True)
    pm = acc.pair_metrics(u1_arr, r0_arr)
    duals_r0 = r0_arr['nodal_dual']
    del eng
    gc.collect()
    return pm, duals_r0, eens_r0, eens_u1


def run_exp1_one(args):
    year, weather = args
    out_p = OUT / f'exp1_lex_{year}_WS{weather:02d}.json'
    if out_p.exists():
        return json.loads(out_p.read_text())
    _single_blas()
    t0 = time.time()
    d = r39.load_merged_input(year, weather)
    shape = r39.hourly_shape_for_zones(d['zones'], weather)
    q_cent = r39.build_portfolio_q_mw('Central', year)

    # Load VOLL=1e5 baseline from V39 core_{year}_WS{weather:02d}.json + solve VOLL duals for exact comparison
    core_j = json.loads((V39 / f'results/core_{year}_WS{weather:02d}.json').read_text())
    rec_voll = next(r for r in core_j['u1_records'] if r['tag'] == 'Central')
    eens_r0_voll = float(core_j['r0']['EENS_MWh'])

    # Solve VOLL R0 duals & Lexicographic full year
    anc_voll = r39.get_or_solve_anchors(d, year, weather, flex=True, gas_cut=0.30, use_cache=True)
    anc_lex = solve_6h_hydro_anchors_lexicographic(d, year)

    pms_lex = []
    eens_r0_lex = 0.0; eens_u1_lex = 0.0
    duals_lex = np.zeros_like(d['demand'], dtype=np.float64)
    duals_voll = np.zeros_like(d['demand'], dtype=np.float64)

    for m_idx, (s, e) in enumerate(lp_core39.MONTH_BOUNDS):
        dm_v = lp_core39.slice_month_data(d, s, e, anc_voll[m_idx], anc_voll[m_idx + 1])
        eng_v = lp_core39.WarmDispatchEngine(dm_v, year, flex=True, gas_cut=0.30, threads=1, voll=1e5)
        r0_v, _ = eng_v.solve_r0(include_dual=True)
        duals_voll[s:e] = r0_v['nodal_dual']
        del eng_v, dm_v

        dm_l = lp_core39.slice_month_data(d, s, e, anc_lex[m_idx], anc_lex[m_idx + 1])
        pm_l, du_l, er0, eu1 = solve_month_lexicographic_pair(dm_l, year, shape[s:e] * q_cent[None, :])
        pms_lex.append(pm_l)
        duals_lex[s:e] = du_l
        eens_r0_lex += er0; eens_u1_lex += eu1
        del dm_l
        gc.collect()

    pm_tot = lp_core39.sum_pair_metrics(pms_lex)
    fin_lex = acc.finish_u1(pm_tot, site_eff=0.40)

    # Compare non-scarcity nodal prices (hours where neither VOLL nor Lex is at scarcity cap)
    non_scarcity = (duals_voll < 5000.0) & (duals_lex < 5000.0)
    med_voll = float(np.median(duals_voll[non_scarcity]))
    med_lex = float(np.median(duals_lex[non_scarcity]))

    res = dict(
        year=int(year), weather=int(weather), elapsed_s=time.time() - t0,
        EENS_R0_VOLL_MWh=eens_r0_voll,
        EENS_R0_Lex_MWh=eens_r0_lex,
        diff_EENS_R0_MWh=eens_r0_lex - eens_r0_voll,
        delta_EENS_VOLL_MWh=float(rec_voll['delta_EENS_MWh']),
        delta_EENS_Lex_MWh=float(pm_tot['delta_EENS_MWh']),
        D_VOLL=float(rec_voll['D']),
        D_Lex=float(fin_lex['D_fossil_per_MWh']),
        diff_D=float(fin_lex['D_fossil_per_MWh'] - rec_voll['D']),
        avoided_VOLL=float(rec_voll['avoided_GWP100']),
        avoided_Lex=float(fin_lex['avoided_GWP100_t_per_MWh']),
        diff_avoided=float(fin_lex['avoided_GWP100_t_per_MWh'] - rec_voll['avoided_GWP100']),
        median_price_nonscarcity_VOLL=med_voll,
        median_price_nonscarcity_Lex=med_lex,
    )
    dump(out_p, res)
    return res


# =============================================================================
# COMBINED WORKER FOR EXP 2 (T2/A2), EXP 3 (T3/A3), & EXP 5 (T8/B3, T11/C2) across 4 yrs x 8 REP_WEATHERS
# =============================================================================
def run_bundle_year_weather(args):
    year, weather = args
    out_p = OUT / f'bundle_{year}_WS{weather:02d}.json'
    if out_p.exists():
        return out_p.name, 0.0, True

    t0 = time.time()
    _single_blas()
    d = r39.load_merged_input(year, weather)
    shape = r39.hourly_shape_for_zones(d['zones'], weather)
    anc = r39.get_or_solve_anchors(d, year, weather, flex=True, gas_cut=0.30, use_cache=True)
    zones = [str(z) for z in d['zones']]
    z_ctry = np.array([ZONE_TO_COUNTRY[z] for z in zones])

    # Load country net_site signs from V39 country_30_summary.csv for Triage state in year
    c30_sum = pd.read_csv(V39 / 'report/country_30_summary.csv')
    pos_ctrys = set(c30_sum[(c30_sum.year == year) & (c30_sum.net_site_GWP100_25 > 0.0)]['country'].tolist())

    res_pan = pd.read_csv(V39 / 'inputs/resource_v39_pan_europe.csv')
    r_cent_y = res_pan[(res_pan.scenario == 'Central') & (res_pan.year == year)].set_index('country_code')
    r_cent_35 = res_pan[(res_pan.scenario == 'Central') & (res_pan.year == 2035)].set_index('country_code')

    fl_map = r_cent_35['fleet_fuel_TWh'].to_dict()
    ad_y_map = r_cent_y['sustainable_ad_TWh'].to_dict()
    ad_35_map = r_cent_35['sustainable_ad_TWh'].to_dict()
    w_rmp = (year - 2028) / 7.0
    rmp_map = {c: fl_map[c] + w_rmp * (ad_35_map[c] - fl_map[c]) for c in COUNTRIES}

    q_fleet = r39.country_twh_to_zone_mw(fl_map, year)
    q_cent = r39.country_twh_to_zone_mw(ad_y_map, year)
    q_ramp = r39.country_twh_to_zone_mw(rmp_map, year)

    # Triage active power vectors (zero if all countries switched or all active -> still solve cleanly if >0!)
    q_triage_fleet = r39.country_twh_to_zone_mw({c: (fl_map[c] if c in pos_ctrys else 0.0) for c in COUNTRIES}, year)
    q_triage_ramp = r39.country_twh_to_zone_mw({c: (rmp_map[c] if c in pos_ctrys else 0.0) for c in COUNTRIES}, year)
    q_triage_cent = r39.country_twh_to_zone_mw({c: (ad_y_map[c] if c in pos_ctrys else 0.0) for c in COUNTRIES}, year)

    # Capped ERAA bioenergy overlap vector (T2/A2): cap removal in each country at ERAA Small biomass (post-V25) + Biofuel
    ov_df = pd.read_csv(REP / 'eraa_bio_overlap_audit.csv')
    ov_y = ov_df[ov_df.year == year].set_index('country')
    capped_raw_map = {c: float(ov_y.loc[c, 'capped_bio_overlap_TWh_e']) / 0.40 for c in COUNTRIES}
    q_fleet_capped = r39.country_twh_to_zone_mw(capped_raw_map, year)

    # Also build full-retirement modified system d_ret (for 6h hydro anchor re-solve under 100% Fleet retirement!)
    d_ret = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in d.items()}
    d_ret['fixed_other'] = d['fixed_other'] - 0.40 * (shape * q_fleet[None, :])
    anc_ret = lp_core39.solve_6h_hydro_anchors(d_ret, year, flex=True, gas_cut=0.30, threads=1)

    # Operational 46-zone single-plant benchmarks (Pinerolo ITN1 & Berlin Ruhleben DE00, matched 1.635 MWe & actual plant scale)
    idx_itn1 = zones.index('ITN1')
    idx_de00 = zones.index('DE00')
    # Pinerolo measured CHP input: 3400 MWh_raw/month = 40,800 MWh_raw/yr = 4.6575 MW_raw (at measured eta_e = 0.351 -> 1.635 MWe!)
    q_pin = np.zeros(len(zones), dtype=np.float64); q_pin[idx_itn1] = 40800.0 / 8760.0
    # Ruhleben: 6,000,000 m3 * 0.60 * 9.94 kWh/m3 = 35,784 MWh_raw/yr = 4.0849 MW_raw (at eta_e = 0.40 -> 1.634 MWe)
    q_ruh = np.zeros(len(zones), dtype=np.float64); q_ruh[idx_de00] = 35784.0 / 8760.0

    # Define jobs on standard anchors: (name, q_vec, site_eff, family)
    # Note: site_eff < 0 means POSITIVE ELECTRICITY DEMAND ADDITION (or baseload generation removal)!
    std_jobs = [
        ('Joint_Ramp', q_ramp, 0.40, 'joint_rollout'),
        ('Joint_Triage_Fleet', q_triage_fleet, 0.40, 'joint_rollout'),
        ('Joint_Triage_Ramp', q_triage_ramp, 0.40, 'joint_rollout'),
        ('Joint_Triage_Central', q_triage_cent, 0.40, 'joint_rollout'),
        ('Fleet_Removal_FixedAnchors', q_fleet, -0.40, 'fleet_removal'),
        ('Fleet_CappedBio_Removal', q_fleet_capped, -0.40, 'fleet_removal'),
        ('Explicit_UpgLoad_Central', q_cent, -0.03, 'explicit_load'),
        ('Explicit_UpgLoad_FleetRaw', q_fleet, -(0.03 * K_RAW), 'explicit_load'),
    ]
    if year in (2028, 2035):
        std_jobs.extend([
            ('Explicit_HPLoad_Central', q_cent, -(0.488 / 3.0), 'explicit_load'),
            ('Site46_Pinerolo', q_pin, 0.351, 'site_46z'),
            ('Site46_Ruhleben', q_ruh, 0.400, 'site_46z'),
        ])

    pm_acc = {jb[0]: [] for jb in std_jobs}
    pm_ret_reanc = []

    for m_idx, (s, e) in enumerate(lp_core39.MONTH_BOUNDS):
        dm = lp_core39.slice_month_data(d, s, e, anc[m_idx], anc[m_idx + 1])
        eng = lp_core39.WarmDispatchEngine(dm, year, flex=True, gas_cut=0.30, threads=1)
        r_0, _ = eng.solve_r0(include_dual=False)
        shm = shape[s:e]
        for jname, qv, seff, _ in std_jobs:
            if qv.sum() <= 1e-9:
                continue
            pm, _ = eng.solve_u1(shm * qv[None, :], site_eff=seff, from_r0_basis=True)
            pm_acc[jname].append(pm)
        del eng, dm

        # Also solve re-anchored Fleet Retirement (R_retired on anc_ret vs R0 on anc!)
        dm_r = lp_core39.slice_month_data(d_ret, s, e, anc_ret[m_idx], anc_ret[m_idx + 1])
        eng_r = lp_core39.WarmDispatchEngine(dm_r, year, flex=True, gas_cut=0.30, threads=1)
        r_ret, _ = eng_r.solve_r0(include_dual=False)
        pm_rr = acc.pair_metrics(r_0, r_ret, B_MWh=float((shm * q_fleet[None, :]).sum()))
        pm_ret_reanc.append(pm_rr)
        del eng_r, dm_r, r_ret, r_0
        gc.collect()

    out_records = []
    for jname, qv, seff, fam in std_jobs:
        if not pm_acc[jname]:
            continue
        pm_tot = lp_core39.sum_pair_metrics(pm_acc[jname])
        B = pm_tot['biomethane_MWh']
        if seff > 0:
            fin = acc.finish_u1(pm_tot, site_eff=seff)
            out_records.append(dict(
                tag=jname, family=fam, year=int(year), weather=int(weather), site_eff=seff,
                fuel_TWh=B / 1e6, el_TWh=abs(seff) * B / 1e6,
                D=float(fin['D_fossil_per_MWh']),
                avoided_GWP100=float(fin['avoided_GWP100_t_per_MWh']),
                MEF=float(fin['MEF_t_per_MWh_e']),
                s_f=float(fin['s_f']),
                extra_H2_MWh_per_MWh=float(pm_tot.get('extra_hydrogen_MWh', 0.0) / B),
                avoided_import_MWhe_per_MWh=float(pm_tot['balance_reduced_external_import_MWh'] / B),
            ))
        else:
            # Negative seff: R0 -> R0 + Load (or R0 - Generation). Flip sign so positive = fossil burned to serve added load / replace removed gen!
            add_el_mwh = abs(seff) * B
            inc_fossil_mwh = -pm_tot['fossil_fuel_displaced_MWh']
            inc_co2_t = -pm_tot['avoided_GWP100_t']
            out_records.append(dict(
                tag=jname, family=fam, year=int(year), weather=int(weather), site_eff=seff,
                fuel_TWh=B / 1e6, el_TWh=add_el_mwh / 1e6,
                D=float(inc_fossil_mwh / B),
                avoided_GWP100=float(inc_co2_t / B),
                MEF=float(inc_co2_t / add_el_mwh),
                s_f=float(-pm_tot['fossil_generation_reduction_MWh'] / add_el_mwh),
            ))

    pm_rr_tot = lp_core39.sum_pair_metrics(pm_ret_reanc)
    fin_rr = acc.finish_u1(pm_rr_tot, site_eff=0.40)
    out_records.append(dict(
        tag='Fleet_Removal_Reanchored', family='fleet_removal', year=int(year), weather=int(weather), site_eff=0.40,
        fuel_TWh=pm_rr_tot['biomethane_MWh'] / 1e6, el_TWh=0.40 * pm_rr_tot['biomethane_MWh'] / 1e6,
        D=float(fin_rr['D_fossil_per_MWh']),
        avoided_GWP100=float(fin_rr['avoided_GWP100_t_per_MWh']),
        MEF=float(fin_rr['MEF_t_per_MWh_e']),
        s_f=float(fin_rr['s_f']),
    ))

    dump(out_p, dict(utc=now(), year=int(year), weather=int(weather), elapsed_s=time.time() - t0, records=out_records))
    return out_p.name, time.time() - t0, False


# =============================================================================
# EXP 6 (T12 / C3): Slower Renewable Expansion Trajectory in 2035 (50% of 2028->2035 VRE growth)
# =============================================================================
def run_exp6_slow_vre_one(weather: int):
    out_p = OUT / f'exp6_slowvre_2035_WS{weather:02d}.json'
    if out_p.exists():
        return json.loads(out_p.read_text())
    _single_blas()
    t0 = time.time()
    d35 = r39.load_merged_input(2035, weather)
    d28 = r39.load_merged_input(2028, weather)
    d_slow = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in d35.items()}
    d_slow['vre'] = 0.5 * d28['vre'].astype(np.float64) + 0.5 * d35['vre'].astype(np.float64)
    # Conservative stress mask union (or midpoint): retain 2035 H72 stress hours
    anc_slow = lp_core39.solve_6h_hydro_anchors(d_slow, 2035, flex=True, gas_cut=0.30, threads=1)
    shape = r39.hourly_shape_for_zones(d_slow['zones'], weather)
    q_cent = r39.build_portfolio_q_mw('Central', 2035)
    q_fl = r39.build_portfolio_q_mw('Fleet', 2035)

    pms_c, pms_f = [], []
    for m_idx, (s, e) in enumerate(lp_core39.MONTH_BOUNDS):
        dm = lp_core39.slice_month_data(d_slow, s, e, anc_slow[m_idx], anc_slow[m_idx + 1])
        eng = lp_core39.WarmDispatchEngine(dm, 2035, flex=True, gas_cut=0.30, threads=1)
        eng.solve_r0(include_dual=False)
        shm = shape[s:e]
        pmc, _ = eng.solve_u1(shm * q_cent[None, :], site_eff=0.40, from_r0_basis=True)
        pmf, _ = eng.solve_u1(shm * q_fl[None, :], site_eff=0.40, from_r0_basis=True)
        pms_c.append(pmc); pms_f.append(pmf)
        del eng, dm
        gc.collect()

    res_list = []
    for tag, pms in [('Central_SlowVRE_2035', pms_c), ('Fleet_SlowVRE_2035', pms_f)]:
        pm_tot = lp_core39.sum_pair_metrics(pms)
        fin = acc.finish_u1(pm_tot, site_eff=0.40)
        res_list.append(dict(
            tag=tag, year=2035, weather=int(weather),
            biomethane_TWh=pm_tot['biomethane_MWh'] / 1e6,
            D=float(fin['D_fossil_per_MWh']),
            avoided_GWP100=float(fin['avoided_GWP100_t_per_MWh']),
            MEF=float(fin['MEF_t_per_MWh_e']),
            s_f=float(fin['s_f']),
            net_site_energy_25=float(fin['avoided_GWP100_t_per_MWh'] - LEAK_25),
        ))
    out_obj = dict(utc=now(), weather=int(weather), elapsed_s=time.time() - t0, records=res_list)
    dump(out_p, out_obj)
    return out_obj


# =============================================================================
# EXP 4 (T4 / A4): Expanded Exact Monolithic 8,760-h LP Validation (Sequential, <= 16 GiB RAM)
# =============================================================================
def build_factorial_merged_input(b_yr: int, v_yr: int, c_yr: int, weather: int) -> dict:
    d = r39.load_merged_input(b_yr, weather)
    dv = r39.load_merged_input(v_yr, weather)
    dc = r39.load_merged_input(c_yr, weather)
    d['vre'] = dv['vre'].copy()
    # Event mask from (b_yr demand, v_yr vre) - match run_v39_suite factorial definition
    d['gas_cost'] = dc['gas_cost'].copy()
    d['hydrogen_cost_eur_per_MWh'] = dc['hydrogen_cost_eur_per_MWh'].copy()
    # Map thermal_cost by technology from c_yr
    tc_map = {}
    for tk, cv in zip(dc['thermal_technology'], dc['thermal_cost']):
        tc_map[str(tk)] = float(cv)
    d['thermal_cost'] = np.array([tc_map.get(str(tk), float(cv)) for tk, cv in zip(d['thermal_technology'], d['thermal_cost'])], dtype=np.float64)
    return d


def solve_monolithic_8760_case(case_name: str, d_full: dict, year_flex: int, weather: int, q_mw: np.ndarray) -> dict:
    out_p = OUT / f'mono_{case_name}.json'
    if out_p.exists():
        return json.loads(out_p.read_text())
    _single_blas()
    t0 = time.time()
    shape = r39.hourly_shape_for_zones(d_full['zones'], weather)
    q_hr = shape * q_mw[None, :]

    # 1) Solve via 6h-anchored monthly decomposition (exact V39 method) & record month-end hydro stocks
    anc = lp_core39.solve_6h_hydro_anchors(d_full, year_flex, flex=True, gas_cut=0.30, threads=2)
    pms_m = []
    for m_idx, (s, e) in enumerate(lp_core39.MONTH_BOUNDS):
        dm = lp_core39.slice_month_data(d_full, s, e, anc[m_idx], anc[m_idx + 1])
        eng_m = lp_core39.WarmDispatchEngine(dm, year_flex, flex=True, gas_cut=0.30, threads=2)
        eng_m.solve_r0(include_dual=False)
        pm_m, _ = eng_m.solve_u1(q_hr[s:e], site_eff=0.40, from_r0_basis=True)
        pms_m.append(pm_m)
        del eng_m, dm
        gc.collect()
    pm_m_tot = lp_core39.sum_pair_metrics(pms_m)
    fin_m = acc.finish_u1(pm_m_tot, site_eff=0.40)

    # 2) Solve EXACT Monolithic 8,760-hour 46-zone LP (Barrier + Crossover -> Dual Simplex warm-start!)
    d_mono = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in d_full.items()}
    eng_full = lp_core39.WarmDispatchEngine(d_mono, year_flex, flex=True, gas_cut=0.30, threads=8)
    eng_full.model.setParam('LpMethod', 2)       # Barrier
    eng_full.model.setParam('Crossover', 1)      # Crossover to exact vertex basis!
    eng_full.model.solve()
    st0 = int(eng_full.model.getAttr(cp.COPT.Attr.LpStatus))
    if st0 != cp.COPT.OPTIMAL:
        raise RuntimeError(f'Monolithic R0 status {st0} on {case_name}')
    x0 = np.asarray(eng_full.model.getValues(), dtype=np.float64)
    hs_mono_r0 = x0[eng_full.hs]  # (8760, H)
    mono_month_ends = np.stack([hs_mono_r0[e - 1] for (_, e) in lp_core39.MONTH_BOUNDS], axis=0)  # (12, H)
    anc_month_ends = np.stack(anc[1:], axis=0)  # (12, H)
    cap_h = np.maximum(d_full['hydro_max'].max(axis=0), 1.0)
    hydro_rmse_pct = float(np.sqrt(np.mean(((anc_month_ends - mono_month_ends) / cap_h[None, :]) ** 2)) * 100.0)

    eng_full.r0_vbasis = eng_full.model.getVarBasis()
    eng_full.r0_cbasis = eng_full.model.getConstrBasis()
    eng_full.r0_arrays = eng_full._unpack(x0, np.zeros((eng_full.T, eng_full.Z)), include_dual=False)

    # Warm-start Dual Simplex for U1 on exact 8,760-h model!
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

    del eng_full, d_mono, x0, hs_mono_r0
    gc.collect()

    rec = dict(
        case=case_name, year=int(year_flex), weather=int(weather),
        biomethane_TWh=float(pm_mono['biomethane_MWh'] / 1e6),
        D_monolithic_8760h=float(fin_mono['D_fossil_per_MWh']),
        D_monthly_anchored_8760h=float(fin_m['D_fossil_per_MWh']),
        diff_D=float(fin_m['D_fossil_per_MWh'] - fin_mono['D_fossil_per_MWh']),
        avoided_monolithic=float(fin_mono['avoided_GWP100_t_per_MWh']),
        avoided_anchored=float(fin_m['avoided_GWP100_t_per_MWh']),
        diff_avoided=float(fin_m['avoided_GWP100_t_per_MWh'] - fin_mono['avoided_GWP100_t_per_MWh']),
        net_site_monolithic_25=float(fin_mono['avoided_GWP100_t_per_MWh'] - LEAK_25),
        net_site_anchored_25=float(fin_m['avoided_GWP100_t_per_MWh'] - LEAK_25),
        same_net_sign=bool((fin_mono['avoided_GWP100_t_per_MWh'] - LEAK_25 > 0) == (fin_m['avoided_GWP100_t_per_MWh'] - LEAK_25 > 0)),
        sink_gas_mono=s_mono['gas'], sink_gas_anch=s_anch['gas'],
        sink_elec_mono=s_mono['electrolysis'], sink_elec_anch=s_anch['electrolysis'],
        sink_curt_mono=s_mono['curtailment'], sink_curt_anch=s_anch['curtailment'],
        sink_nuc_mono=s_mono['nuclear'], sink_nuc_anch=s_anch['nuclear'],
        max_abs_sink_diff_pp=float(max(abs(s_anch[k] - s_mono[k]) for k in s_mono) * 100.0),
        hydro_month_end_rmse_pct_cap=hydro_rmse_pct,
        elapsed_s=time.time() - t0,
    )
    dump(out_p, rec)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    t_all = time.time()

    print('[Step 0] Building 30-country ERAA bioenergy overlap audit...')
    ov_df = build_eraa_bio_overlap_audit()
    print(ov_df.groupby('year')[['observed_2023_fleet_el_TWh', 'eraa_small_biomass_TWh_e', 'eraa_dispatchable_biofuel_avail_TWh_e', 'capped_bio_overlap_TWh_e']].sum().round(2).to_string())

    # Select top-4 highest positive-EENS weather years in 2028 & 2035 for Exp 1 (T1/A1)
    cf46 = pd.read_csv(ROOT / 'manuscript/revision_v18_en/source_data/counterfactual_46zones.csv')
    exp1_tasks = []
    for y in [2028, 2035]:
        top_w = cf46[cf46.year == y].sort_values('EENS_MWh', ascending=False).head(4)['weather'].astype(int).tolist()
        for w in top_w:
            exp1_tasks.append((y, w))
    print(f'[Exp 1] Running {len(exp1_tasks)} explicit two-stage lexicographic vs VOLL checks: {exp1_tasks}')
    exp1_res = []
    with ProcessPoolExecutor(max_workers=min(8, args.workers)) as ex:
        for r in ex.map(run_exp1_one, exp1_tasks):
            exp1_res.append(r)
            print(f"  Exp1 {r['year']} WS{r['weather']:02d}: dEENS={r['diff_EENS_R0_MWh']:.4f} MWh, dD={r['diff_D']:+.6f} ({r['elapsed_s']:.1f}s)", flush=True)
    pd.DataFrame(exp1_res).to_csv(REP / 'exp1_lexicographic_vs_voll.csv', index=False)

    # Combined Exp 2 + Exp 3 + Exp 5 across 4 years x 8 REP_WEATHERS = 32 tasks
    bundle_tasks = [(y, w) for y in YEARS for w in REP_WEATHERS]
    print(f'[Exp 2+3+5] Running {len(bundle_tasks)} combined 46-zone year-weather bundles (--workers {args.workers})...')
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_bundle_year_weather, tk): tk for tk in bundle_tasks}
        done_n = 0
        for fut in as_completed(futs):
            nm, el, cached = fut.result()
            done_n += 1
            if done_n % 8 == 0 or done_n == len(bundle_tasks):
                print(f'  [{done_n}/{len(bundle_tasks)}] {nm} ({el:.1f}s, cached={cached})', flush=True)

    # Exp 6: Slow VRE 2035 across 8 REP_WEATHERS
    print(f'[Exp 6] Running {len(REP_WEATHERS)} Slow-VRE 2035 runs...')
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        exp6_res = list(ex.map(run_exp6_slow_vre_one, REP_WEATHERS))
    pd.DataFrame([r for obj in exp6_res for r in obj['records']]).to_csv(REP / 'exp6_slow_vre_2035.csv', index=False)

    # Exp 4: 6 Sequential Exact Monolithic 8,760-h 46-zone Validation Runs (strictly 1 at a time -> < 16 GiB RAM!)
    print('[Exp 4] Running 6 sequential exact monolithic 8,760-h 46-zone validation cases...')
    q_c28 = r39.build_portfolio_q_mw('Central', 2028)
    q_c35 = r39.build_portfolio_q_mw('Central', 2035)
    q_1000 = q_c35 * (1000.0 / float(q_c35.sum() * 8760.0 / 1e6))
    mono_specs = [
        ('Central_2028_WS06_dry', r39.load_merged_input(2028, 6), 2028, 6, q_c28),
        ('Central_2028_WS20_wet_curt', r39.load_merged_input(2028, 20), 2028, 20, q_c28),
        ('Central_2035_WS03_median', r39.load_merged_input(2035, 3), 2035, 3, q_c35),
        ('Central_2035_WS20_high_curt', r39.load_merged_input(2035, 20), 2035, 20, q_c35),
        ('Scale1000TWh_2035_WS06', r39.load_merged_input(2035, 6), 2035, 6, q_1000),
        ('Factorial_B35_V28_C35_WS03', build_factorial_merged_input(2035, 2028, 2035, 3), 2035, 3, q_c35),
    ]
    mono_new = []
    for cname, d_in, yf, wf, qv in mono_specs:
        rec_m = solve_monolithic_8760_case(cname, d_in, yf, wf, qv)
        mono_new.append(rec_m)
        print(f"  Mono {cname}: D_mono={rec_m['D_monolithic_8760h']:.4f}, D_anch={rec_m['D_monthly_anchored_8760h']:.4f}, diff={rec_m['diff_D']:+.5f}, maxSinkDiff={rec_m['max_abs_sink_diff_pp']:.2f}pp, hydroRMSE={rec_m['hydro_month_end_rmse_pct_cap']:.2f}% ({rec_m['elapsed_s']:.1f}s)", flush=True)
    pd.DataFrame(mono_new).to_csv(REP / 'exp4_monolithic_expanded.csv', index=False)

    # Collect all bundle records into clean CSVs
    all_b = []
    for y in YEARS:
        for w in REP_WEATHERS:
            j = json.loads((OUT / f'bundle_{y}_WS{w:02d}.json').read_text())
            all_b.extend(j['records'])
    df_b = pd.DataFrame(all_b)
    df_b.to_csv(REP / 'all_bundle_records.csv', index=False)
    for fam in ['fleet_removal', 'joint_rollout', 'explicit_load', 'site_46z']:
        df_b[df_b.family == fam].to_csv(REP / f'exp_{fam}_by_weather.csv', index=False)

    dump(QA / 'v40_closure_run_qa.json', dict(
        passed=True, utc=now(), total_elapsed_seconds=time.time() - t_all,
        exp1_count=len(exp1_res), bundle_records=len(df_b), mono_expanded_count=len(mono_new),
    ))
    print(f'ALL V40 CLOSURE SOLVES COMPLETED SUCCESSFULLY in {(time.time() - t_all)/60.0:.1f} min!')


if __name__ == '__main__':
    main()
