"""Verify sensitivity of 46-zone 8,760-hour dispatch to hourly biogas flow shape:
measured 480-h operational profile (phase-shifted across 46 zones) vs pure flat baseload.
Runs strictly read-only against frozen ERAA/hydro inputs and writes flat_vs_profile_46z.csv."""
from __future__ import annotations
import os
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'
import sys, gc, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

V22 = Path(__file__).resolve().parents[1]
ROOT = V22.parents[1]
V39 = ROOT / 'dataset_one/53_pan_europe_biomethane_v39'
V41 = ROOT / 'dataset_one/55_pan_europe_closure_v41'
V57 = ROOT / 'dataset_one/57_v20_external_review_experiments_20261201'
for _p in (V39 / 'scripts', V41 / 'scripts', V57 / 'scripts',
           ROOT / 'dataset_one/39_public_validation_system_comparison_v27/validation/solver_vendor'):
    sys.path.insert(0, str(_p))

import numpy as np
import pandas as pd
import coptpy as cp
import run_v39_suite as r39
import run_v41_closure as r41
import accounting39 as acc
import lp_external57 as lp
from common39 import REP_WEATHERS

LEAK = 0.025 * 0.072 * 27.0


def solve_state(eng, delta_gen):
    dd = -delta_gen
    m = eng.model
    bal = (eng.base_bal_rhs + dd).ravel()
    m.setInfo(cp.COPT.Info.LB, eng._bal_constrs, bal)
    m.setInfo(cp.COPT.Info.UB, eng._bal_constrs, bal)
    if eng._idsr_ub_constrs is not None:
        m.setInfo(cp.COPT.Info.UB, eng._idsr_ub_constrs, np.maximum(0.0, eng.eff_demand + dd - eng.ibase_node).ravel())
    m.setInfo(cp.COPT.Info.UB, eng._spill_vars, np.maximum(0.0, eng.spill_ub0 - dd).ravel())
    m.setInfo(cp.COPT.Info.UB, eng._uns_vars, np.maximum(0.0, eng.eff_demand + dd + eng.iextra_node).ravel())
    m.solve()
    st = int(m.getAttr(cp.COPT.Attr.LpStatus))
    if st != cp.COPT.OPTIMAL:
        m.setParam('LpMethod', 2); m.setParam('Crossover', 1); m.solve(); m.setParam('LpMethod', 1)
        st = int(m.getAttr(cp.COPT.Attr.LpStatus))
    if st != cp.COPT.OPTIMAL:
        raise RuntimeError(f'LP non-optimal status {st}')
    x = np.asarray(m.getValues(), dtype=float)
    return eng._unpack(x, np.zeros((eng.T, eng.Z)), include_dual=False)


def run_one_yw(args):
    year, weather = args
    t0 = time.time()
    d = r39.load_merged_input(year, weather)
    anc = np.load(V39 / f'results/hydro_anchors/anc_{year}_WS{weather:02d}.npy')
    shape_full = r39.hourly_shape_for_zones(d['zones'], weather)
    maps = r41.build_raw_country_maps(year)
    qc_mw = r39.country_twh_to_zone_mw(maps['Central'], year)
    qf_mw = r39.country_twh_to_zone_mw(maps['Fleet'], year)

    acc_sums = {
        k: {'B': 0.0, 'D_mwh': 0.0, 'a_t': 0.0}
        for k in ('Central_profile', 'Central_flat', 'Fleet_profile', 'Fleet_flat')
    }
    for m_idx, (s, e) in enumerate(lp.MONTH_BOUNDS):
        dm = lp.slice_month_data(d, s, e, anc[m_idx], anc[m_idx + 1])
        eng = lp.WarmDispatchEngine(dm, year, flex=True, gas_cut=0.30, threads=1)
        r0, _ = eng.solve_r0(include_dual=False)
        shm = shape_full[s:e]
        ones = np.ones_like(shm)

        qc_prof = shm * qc_mw[None, :]
        qc_flat = ones * qc_mw[None, :]
        qf_prof = shm * qf_mw[None, :]
        qf_flat = ones * qf_mw[None, :]

        # Central: add +0.40 * q onto R0
        for key, q in (('Central_profile', qc_prof), ('Central_flat', qc_flat)):
            a_st = solve_state(eng, 0.40 * q)
            b = float(q.sum())
            pm = acc.pair_metrics(a_st, r0, B_MWh=b)
            acc_sums[key]['B'] += b
            acc_sums[key]['D_mwh'] += pm['fossil_fuel_displaced_MWh']
            acc_sums[key]['a_t'] += pm['avoided_GWP100_t']

        # Fleet: retire -0.40 * q from R0 (reference = retired state, power state = R0)
        for key, q in (('Fleet_profile', qf_prof), ('Fleet_flat', qf_flat)):
            ret_st = solve_state(eng, -0.40 * q)
            b = float(q.sum())
            pm = acc.pair_metrics(r0, ret_st, B_MWh=b)
            acc_sums[key]['B'] += b
            acc_sums[key]['D_mwh'] += pm['fossil_fuel_displaced_MWh']
            acc_sums[key]['a_t'] += pm['avoided_GWP100_t']

        del eng, dm, r0
        gc.collect()

    rows = []
    for port in ('Central', 'Fleet'):
        p_s = acc_sums[f'{port}_profile']
        f_s = acc_sums[f'{port}_flat']
        dp = p_s['D_mwh'] / p_s['B']; df = f_s['D_mwh'] / f_s['B']
        ap = p_s['a_t'] / p_s['B'] - LEAK; af = f_s['a_t'] / f_s['B'] - LEAK
        rows.append(dict(
            portfolio=port, year=year, weather=weather,
            B_raw_TWh=p_s['B'] / 1e6,
            D_profile=dp, D_flat=df, diff_D_flat_minus_profile=df - dp,
            A_profile=ap, A_flat=af, diff_A_flat_minus_profile=af - ap,
            elapsed_s=round(time.time() - t0, 2),
        ))
    return rows


def main():
    t_all = time.time()
    tasks = [(yr, w) for yr in (2028, 2035) for w in REP_WEATHERS]
    all_rows = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(run_one_yw, t): t for t in tasks}
        for fut in as_completed(futs):
            all_rows.extend(fut.result())
    df = pd.DataFrame(all_rows).sort_values(['portfolio', 'year', 'weather']).reset_index(drop=True)
    out = V22 / 'source_data/flat_vs_profile_46z.csv'
    df.to_csv(out, index=False)
    print(f'Saved {len(df)} paired flat-vs-profile rows to {out} in {time.time()-t_all:.1f}s')
    for (port, yr), g in df.groupby(['portfolio', 'year']):
        print(f'{port:8s} {yr}: D_prof={g.D_profile.mean():.4f}, D_flat={g.D_flat.mean():.4f}, '
              f'mean_dD={g.diff_D_flat_minus_profile.mean():+.5f}, max|dD|={g.diff_D_flat_minus_profile.abs().max():.5f}, '
              f'mean_dA={g.diff_A_flat_minus_profile.mean():+.5f}, max|dA|={g.diff_A_flat_minus_profile.abs().max():.5f}')


if __name__ == '__main__':
    main()
