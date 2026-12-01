"""V56 Closure & Reviewer-Defense Dispatch Suite (Europe-30, 46 bidding zones).

Non-destructive extension (`dataset_one/01..55` and `v14..v19_en` strictly read-only):

1. `flex_chp` (P1-1: Endogenous Price-Responsive Flexible Biogas CHP, e.g., German EEG Flexibilitaetspraemie):
   - Embeds endogenous hourly biogas combustion `b_burn[t, z] in [0, M * q_bar[z]]` and on-site gas-holder
     storage `s_gas[t, z] in [0, H_gas * q_bar[z]]` directly inside the 46-zone chronological hourly LP
     (monthly mass-conserving cyclic storage: 100% of raw biogas inflow is combusted into electricity at
     eta_e = 0.40, perfect-foresight price-responsive arbitrage with zero ramping/part-load penalties ->
     strict thermodynamic upper bound on short-duration intraday/weekly flexible biogas CHP).
   - Evaluates 2028 & 2035 across all 8 stratified weather years (`REP_WEATHERS`) for:
       * Existing European biogas fleet (`161.9 TWh_raw/yr`, retired baseline `R_ret`):
         `Fleet_Flex_2x_24h`, `Fleet_Flex_3x_48h`, `Fleet_Flex_4x_168h`
       * Pan-European Central AD (`471.1 -> 475.5 TWh_raw/yr`, baseline `R_0`):
         `Central_Flex_2x_24h`, `Central_Flex_3x_48h`, `Central_Flex_4x_168h`
       * Germany standalone operating fleet (`85.6 TWh_raw/yr` in DE00, retired DE baseline `R_ret_DE`):
         `DE_Fleet_Base_1x`, `DE_Fleet_Flex_2x_24h`, `DE_Fleet_Flex_3x_48h`

2. `slow_vre_raw`, `controls_raw`, `factorial_raw`, `country30_raw` (P0-3: Complete Plant-Gate Raw-Biogas Unification):
   - Re-runs the four remaining auxiliary modules from 443.2-447.3 TWh deliverable-equivalent doses onto
     the exact unified 471.1-475.5 TWh_raw plant-gate raw-biogas basis (`K_RAW = 0.9408`).
"""
from __future__ import annotations
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import sys, os, time, json, gc, argparse, traceback

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
V39 = ROOT / 'dataset_one/53_pan_europe_biomethane_v39'
V40 = ROOT / 'dataset_one/54_pan_europe_review_closure_v40'
V41 = ROOT / 'dataset_one/55_pan_europe_closure_v41'
sys.path.insert(0, str(V39 / 'scripts'))
sys.path.insert(0, str(V41 / 'scripts'))
sys.path.insert(0, str(ROOT / 'dataset_one/39_public_validation_system_comparison_v27/validation/solver_vendor'))

import numpy as np
import pandas as pd
from scipy.sparse import vstack
import coptpy as cp
from common39 import YEARS, REP_WEATHERS, COUNTRIES, now, dump, arrays
import inputs39
import lp_core39
import accounting39 as acc
import run_v39_suite as r39
import run_v41_closure as r41

OUT = HERE / 'results'
REP = HERE / 'report'
QA = HERE / 'qa'
for _d in (OUT, REP, QA):
    _d.mkdir(parents=True, exist_ok=True)

K_RAW = 0.98 * 0.96   # 0.9408
FLOOR_MW = 20.0
TOP6_SCALE_COUNTRIES = ['FR', 'DE', 'GB', 'ES', 'IT', 'PL']
GAS_EF100 = float(acc.EF['GWP100']['gas'])
LEAK_25 = 0.025 * 0.072 * 27.0


def _single_blas():
    for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[k] = '1'


# =============================================================================
# ENDOGENOUS FLEXIBLE BIOGAS CHP MONTHLY LP ENGINE WITH WARM-STARTING (P1-1)
# =============================================================================
class FlexCHPMonthEngine:
    """Builds one calendar-month 46-zone LP with endogenous biogas burn + gas holder,
    then warm-starts multiple (cap_mult, stor_hours) configurations via Dual Simplex."""

    def __init__(
        self,
        dm: dict,
        year: int,
        q_in_mwh: np.ndarray,
        retire_gen_mwh: np.ndarray | None = None,
        site_eff: float = 0.40,
        max_cap_mult: float = 4.0,
        flex: bool = True,
        gas_cut: float = 0.30,
        threads: int = 1,
        voll: float = 1e5,
    ):
        self.year = int(year)
        self.site_eff = float(site_eff)
        self.q_in_mwh = q_in_mwh.copy()

        T, Z = dm['demand'].shape
        self.T, self.Z = T, Z
        H = len(dm['hydro_zone'])
        E = len(dm['edge_from'])

        d = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in dm.items()}
        if retire_gen_mwh is not None:
            d['fixed_other'] = d['fixed_other'] - retire_gen_mwh
        self.d = d

        h_lo = np.minimum(d['hydro_min'], d['hydro_max']).copy()
        h_hi = np.maximum(d['hydro_min'], d['hydro_max']).copy()
        h_init = np.minimum(np.maximum(d['hydro_initial'], h_lo[0]), h_hi[0])
        h_term = np.minimum(np.maximum(d['hydro_terminal'], h_lo[-1]), h_hi[-1])
        reach = h_init.copy()
        pmax_h = float(d['pump_eta']) * d['hydro_pump_cap']
        for t_i in range(T):
            reach = np.minimum(h_hi[t_i], reach + d['hydro_inflow'][t_i] + pmax_h[t_i])
            h_lo[t_i] = np.minimum(h_lo[t_i], reach)
        h_term = np.minimum(h_term, reach)

        dsr_agg = {}
        for z, cap, hrs in zip(d['dsr_zone'], d['dsr_cap'], d['dsr_hours']):
            if cap > 1e-9:
                dsr_agg[(int(z), float(hrs))] = dsr_agg.get((int(z), float(hrs)), 0.0) + float(cap)
        dz = np.array([k[0] for k in dsr_agg], dtype=int)
        dh = np.array([k[1] for k in dsr_agg], dtype=np.float64)
        dc = np.array(list(dsr_agg.values()), dtype=np.float64)
        D_n = len(dc)

        b = lp_core39.SparseBuilder()
        ibase = np.asarray(d['idsr_baseline'], dtype=np.float64)
        iupper = np.asarray(d['idsr_upper'], dtype=np.float64)
        izone = np.asarray(d['idsr_zone'], dtype=int)
        iwindow = np.asarray(d['idsr_window'], dtype=int)
        ibase_node = np.zeros((T, Z), dtype=np.float64)
        iextra_node = np.zeros((T, Z), dtype=np.float64)
        for k, z in enumerate(izone):
            ibase_node[:, z] += ibase[:, k]
            iextra_node[:, z] += iupper[:, k] - ibase[:, k]

        excess_btm = np.maximum(0.0, ibase_node - d['demand'])
        eff_demand = d['demand'] + excess_btm
        fixed_r0 = (d['fixed_other'] - d['base'][None, :]) + excess_btm

        self.bio_a = np.flatnonzero(q_in_mwh.sum(axis=0) > 1e-8)
        self.Kb = len(self.bio_a)
        self.q_in_a = q_in_mwh[:, self.bio_a]
        self.q_bar_a = self.q_in_a.mean(axis=0)

        max_bio_el = np.zeros((T, Z), dtype=np.float64)
        if self.Kb:
            max_bio_el[:, self.bio_a] = site_eff * np.maximum(max_cap_mult * self.q_bar_a[None, :], self.q_in_a)

        gascap = d['gas_cap'] * (1.0 - gas_cut * d['event'][:, None])
        self.gas = b.block('gas', (T, Z), gascap, cost=d['gas_cost'])

        h2cap = np.broadcast_to(np.asarray(d['hydrogen_cap'], dtype=np.float64), (T, Z))
        self.h2_a = np.flatnonzero(h2cap.max(axis=0) > 1e-8)
        self.h2 = b.block('h2', (T, len(self.h2_a)), h2cap[:, self.h2_a], cost=d['hydrogen_cost_eur_per_MWh'][:, self.h2_a])

        self.thermal = b.block('thermal', d['thermal_cap'].shape, d['thermal_cap'], 0.0, cost=d['thermal_cost'])

        ext_cap = d['external_cap'] * 0.5
        self.ext_a = np.flatnonzero(ext_cap.max(axis=0) > 1e-8)
        self.ext = b.block('ext', (T, len(self.ext_a)), ext_cap[:, self.ext_a], cost=100.0)

        self.spill = b.block('spill', (T, Z), np.maximum(0.0, d['vre'] + d['ror'] + fixed_r0) + max_bio_el, cost=0.0)
        self.uns = b.block('uns', (T, Z), eff_demand + iextra_node, cost=voll)

        self.hg = b.block('hg', (T, H), d['hydro_gen_cap'], cost=0.001)
        self.hp_a = np.flatnonzero(d['hydro_pump_cap'].max(axis=0) > 1e-8)
        self.hp = b.block('hp', (T, len(self.hp_a)), d['hydro_pump_cap'][:, self.hp_a], cost=0.001)
        self.hs = b.block('hs', (T, H), h_hi, h_lo, cost=0.0)
        hw_ub = np.broadcast_to(h_hi.max(axis=0) + d['hydro_inflow'].max(axis=0) * 24.0 + 1e5, (T, H))
        self.hw = b.block('hw', (T, H), hw_ub, 0.0, cost=0.0001)

        self.bat_a = np.flatnonzero((d['battery_energy'] > 1e-8) & (d['battery_power'] > 1e-8))
        self.bc = b.block('bc', (T, len(self.bat_a)), d['battery_power'][self.bat_a], cost=0.001)
        self.bd = b.block('bd', (T, len(self.bat_a)), d['battery_discharge_power'][self.bat_a], cost=0.001)
        self.bs = b.block('bs', (T, len(self.bat_a)), d['battery_energy'][self.bat_a], cost=0.0)

        self.flow = b.block('flow', (T, E), d['edge_cap'], cost=0.0001)
        self.ds = b.block('ds', (T, D_n), dc, cost=2000.0)
        self.iconsume = b.block('idsr', ibase.shape, iupper, cost=0.0)

        self.u_flex = lp_core39.flex_units(year, d['zones']) if flex else dict(zone=np.zeros(0, dtype=int), type=np.zeros(0, dtype='U20'), cap=np.zeros(0), price=np.zeros(0), eff=np.zeros(0))
        K_f = len(self.u_flex['cap'])
        self.flex_blk = b.block('flex', (T, K_f), np.broadcast_to(self.u_flex['cap'], (T, K_f)), cost=np.broadcast_to(-self.u_flex['price'], (T, K_f))) if K_f else np.empty((T, 0), dtype=np.int64)

        # Initialize flexible biogas blocks at 2x/24h defaults (updated per solve_config)
        init_burn_hi = np.maximum(2.0 * self.q_bar_a[None, :], self.q_in_a) if self.Kb else np.zeros((T, 0))
        init_stor_cap = 24.0 * self.q_bar_a if self.Kb else np.zeros(0)
        self.bio_burn = b.block('bio_burn', (T, self.Kb), init_burn_hi, 0.0, cost=0.0)
        self.bio_soc = b.block('bio_soc', (T, self.Kb), np.broadcast_to(init_stor_cap, (T, self.Kb)), 0.0, cost=1e-5)

        for k in range(ibase.shape[1]):
            labels, inv = np.unique(iwindow[:, k], return_inverse=True)
            rhs_w = np.bincount(inv, weights=ibase[:, k], minlength=len(labels))
            st = b.ne; b.rows([], rhs_w)
            b.er.append(st + inv); b.ec.append(self.iconsume[:, k]); b.ev.append(np.ones(T))

        base_bal_rhs = eff_demand - d['vre'] - d['ror'] - fixed_r0 - ibase_node
        bal_start = b.ne
        b.rows([(self.gas, 1), (self.spill, -1), (self.uns, 1)], base_bal_rhs)
        for arr, zn, sgn in [
            (self.h2, self.h2_a, 1.0), (self.ext, self.ext_a, 1.0),
            (self.bc, self.bat_a, -1.0), (self.bd, self.bat_a, 1.0),
            (self.thermal, d['thermal_zone'], 1.0),
            (self.hg, d['hydro_zone'], 1.0), (self.hp, d['hydro_zone'][self.hp_a], -1.0),
            (self.ds, dz, 1.0), (self.flow, d['edge_to'], 1.0), (self.flow, d['edge_from'], -1.0),
            (self.iconsume, izone, -1.0), (self.flex_blk, self.u_flex['zone'], -1.0),
            (self.bio_burn, self.bio_a, float(site_eff)),
        ]:
            if arr.size:
                b.er.append((np.arange(T)[:, None] * Z + zn[None, :] + bal_start).ravel())
                b.ec.append(arr.ravel()); b.ev.append(np.full(arr.size, float(sgn)))

        # Gas-holder hourly mass balance rows
        self.bio_bal0_start = None
        self.bio_term_start = None
        if self.Kb:
            brhs = self.q_in_a.copy()
            brhs[0] += 0.5 * init_stor_cap
            self.bio_bal0_start = b.ne
            b.rows([(self.bio_soc, 1.0), (self.bio_burn, 1.0)], brhs)
            b.er.append((self.bio_bal0_start + np.arange(self.Kb, T * self.Kb)).ravel())
            b.ec.append(self.bio_soc[:-1].ravel())
            b.ev.append(np.full((T - 1) * self.Kb, -1.0))
            self.bio_term_start = b.ne
            b.rows([(self.bio_soc[-1], 1.0)], 0.5 * init_stor_cap)

        if ibase.shape[1] > 0:
            idsr_ub_start = b.nu
            b.rows([(self.uns, 1)], np.maximum(0.0, eff_demand - ibase_node), False)
            b.ur.append((np.arange(T)[:, None] * Z + izone[None, :] + idsr_ub_start).ravel())
            b.uc.append(self.iconsume.ravel()); b.uv.append(-np.ones(self.iconsume.size))

        hrhs = d['hydro_inflow'].copy(); hrhs[0] += h_init
        st_h = b.ne; b.rows([(self.hs, 1), (self.hg, 1), (self.hw, 1)], hrhs)
        if len(self.hp_a):
            b.er.append((np.arange(T)[:, None] * H + self.hp_a[None, :] + st_h).ravel())
            b.ec.append(self.hp.ravel()); b.ev.append(np.full(self.hp.size, -float(d['pump_eta'])))
        b.er.append((st_h + np.arange(H, T * H)).ravel()); b.ec.append(self.hs[:-1].ravel()); b.ev.append(np.full((T - 1) * H, -1.0))
        b.rows([(self.hs[-1], 1)], h_term)

        eb = float(d['battery_eta'])
        if len(self.bat_a):
            b.rows([(self.bs, 1), (np.roll(self.bs, 1, axis=0), -1), (self.bc, -eb), (self.bd, 1.0 / eb)], np.zeros((T, len(self.bat_a))))
            b.rows([(self.bs[-1], 1)], 0.5 * d['battery_energy'][self.bat_a])

        if D_n:
            b.rows([(self.ds.reshape(T // 24, 24, D_n).transpose(0, 2, 1).reshape(-1, 24), 1)], np.tile(dc * dh, T // 24), False)

        for name, ext_s, in_s, out_s in [('net_import_cap', 1, 1, -1), ('net_export_cap', -1, -1, 1), ('gross_import_cap', 1, 1, 0), ('gross_export_cap', 0, 0, 1)]:
            cap = d[name]; fin = cap < 9e6
            if not fin.any(): continue
            st_l = b.nu; b.rows([], cap[fin], False)
            rids = np.full((T, Z), -1, dtype=np.int64); rids[fin] = np.arange(fin.sum()) + st_l
            if ext_s and len(self.ext_a):
                rr = rids[:, self.ext_a]; kp = rr >= 0
                b.ur.append(rr[kp]); b.uc.append(self.ext[kp]); b.uv.append(np.full(int(kp.sum()), float(ext_s)))
            for nodes, sgn in [(d['edge_to'], in_s), (d['edge_from'], out_s)]:
                if not sgn: continue
                rr = rids[:, nodes]; kp = rr >= 0
                b.ur.append(rr[kp]); b.uc.append(self.flow[kp]); b.uv.append(np.full(int(kp.sum()), float(sgn)))

        eq, rhs_v, ub, bud = b.matrix()
        bounds = np.column_stack([np.concatenate(b.lo), np.concatenate(b.hi)])
        cost = np.concatenate(b.cost)
        A = vstack([eq, ub], format='csc') if ub is not None else eq.tocsc()
        lhs = np.concatenate([rhs_v, np.full(len(bud), -cp.COPT.INFINITY)]) if ub is not None else rhs_v
        rhs_all = np.concatenate([rhs_v, bud]) if ub is not None else rhs_v
        lo = np.where(np.isneginf(bounds[:, 0]), -cp.COPT.INFINITY, bounds[:, 0])
        hi = np.where(np.isinf(bounds[:, 1]), cp.COPT.INFINITY, bounds[:, 1])

        self.env = cp.Envr()
        self.model = self.env.createModel('v56_flex')
        self.model.setParam(cp.COPT.Param.Logging, 0)
        self.model.setParam(cp.COPT.Param.LogToConsole, 0)
        self.model.setParam(cp.COPT.Param.Threads, threads)
        self.model.setParam(cp.COPT.Param.FeasTol, 1e-7)
        self.model.setParam(cp.COPT.Param.DualTol, 1e-7)
        self.model.setParam('LpMethod', 1)
        self.model.loadMatrix(cost, A, lhs, rhs_all, lo, hi)
        del A, lhs, rhs_all, lo, hi, eq, ub, b, bounds, cost
        gc.collect()

        self._burn_vars = [self.model.getVar(int(i)) for i in self.bio_burn.ravel()] if self.Kb else []
        self._soc_vars = [self.model.getVar(int(i)) for i in self.bio_soc.ravel()] if self.Kb else []
        self._bal0_constrs = [self.model.getConstr(int(self.bio_bal0_start + k)) for k in range(self.Kb)] if self.Kb else []
        self._term_constrs = [self.model.getConstr(int(self.bio_term_start + k)) for k in range(self.Kb)] if self.Kb else []

    def solve_config(self, cap_mult: float, stor_hours: float) -> tuple[dict, dict, float]:
        t0 = time.time()
        T, Z = self.T, self.Z
        if self.Kb:
            burn_hi = np.maximum(cap_mult * self.q_bar_a[None, :], self.q_in_a) if stor_hours > 0 else self.q_in_a.copy()
            burn_lo = np.zeros((T, self.Kb), dtype=np.float64) if stor_hours > 0 else self.q_in_a.copy()
            stor_cap = stor_hours * self.q_bar_a
            stor_mid = 0.5 * stor_cap
            self.model.setInfo(cp.COPT.Info.LB, self._burn_vars, burn_lo.ravel())
            self.model.setInfo(cp.COPT.Info.UB, self._burn_vars, burn_hi.ravel())
            self.model.setInfo(cp.COPT.Info.UB, self._soc_vars, np.broadcast_to(stor_cap, (T, self.Kb)).ravel())
            rhs0 = self.q_in_a[0] + stor_mid
            self.model.setInfo(cp.COPT.Info.LB, self._bal0_constrs, rhs0)
            self.model.setInfo(cp.COPT.Info.UB, self._bal0_constrs, rhs0)
            self.model.setInfo(cp.COPT.Info.LB, self._term_constrs, stor_mid)
            self.model.setInfo(cp.COPT.Info.UB, self._term_constrs, stor_mid)

        self.model.setParam('LpMethod', 1)
        self.model.solve()
        st = int(self.model.getAttr(cp.COPT.Attr.LpStatus))
        if st != cp.COPT.OPTIMAL:
            self.model.setParam('LpMethod', 2)
            self.model.setParam('Crossover', 1)
            self.model.solve()
            st = int(self.model.getAttr(cp.COPT.Attr.LpStatus))
            self.model.setParam('LpMethod', 1)
            if st != cp.COPT.OPTIMAL:
                raise RuntimeError(f'FlexCHPMonthEngine non-optimal status {st}')

        x = np.asarray(self.model.getValues(), dtype=np.float64)
        burn_full = np.zeros((T, Z), dtype=np.float64)
        if self.Kb:
            burn_full[:, self.bio_a] = x[self.bio_burn]
            mass_err = abs(float(burn_full.sum() - self.q_in_mwh.sum())) / max(float(self.q_in_mwh.sum()), 1.0)
            assert mass_err < 1e-8, f'Biogas mass error {mass_err}'

        d = self.d
        H = len(d['hydro_zone'])
        h2_full = np.zeros((T, Z), dtype=np.float64)
        if len(self.h2_a): h2_full[:, self.h2_a] = x[self.h2]
        ext_full = np.zeros((T, Z), dtype=np.float64)
        if len(self.ext_a): ext_full[:, self.ext_a] = x[self.ext]
        hp_full = np.zeros((T, H), dtype=np.float64)
        if len(self.hp_a): hp_full[:, self.hp_a] = x[self.hp]
        bc_full = np.zeros((T, Z), dtype=np.float64)
        bd_full = np.zeros((T, Z), dtype=np.float64)
        if len(self.bat_a):
            bc_full[:, self.bat_a] = x[self.bc]
            bd_full[:, self.bat_a] = x[self.bd]

        u_arr = dict(
            gas=x[self.gas],
            thermal_dispatch=x[self.thermal],
            hydrogen=h2_full,
            external_import=ext_full,
            curtailment=x[self.spill],
            unserved=x[self.uns],
            hydro_generation=x[self.hg],
            hydro_pumping=hp_full,
            existing_battery_charge=bc_full,
            existing_battery_discharge=bd_full,
            dsr=x[self.ds],
            idsr_consumption=x[self.iconsume],
            thermal_zone=d['thermal_zone'],
            thermal_technology=d['thermal_technology'],
            thermal_efficiency=d['thermal_efficiency'],
            gas_efficiency=d['gas_efficiency'],
            zones=d['zones'],
            countries=d['countries'],
            resource_q_hourly=burn_full,
        )
        if self.flex_blk.size:
            u_arr['flex_consumption'] = x[self.flex_blk]
            u_arr['flex_zone'] = self.u_flex['zone']
            u_arr['flex_type'] = self.u_flex['type']
            u_arr['flex_cap'] = self.u_flex['cap']
            u_arr['flex_price'] = self.u_flex['price']
            u_arr['flex_eff'] = self.u_flex['eff']

        diag = dict(
            raw_in_MWh=float(self.q_in_mwh.sum()),
            raw_burn_MWh=float(burn_full.sum()),
            frac_shifted_hours=float(np.abs(burn_full - self.q_in_mwh).sum() / (2.0 * max(float(self.q_in_mwh.sum()), 1.0))),
            zero_burn_hour_share=float((burn_full[:, self.bio_a] < 0.05 * self.q_bar_a[None, :]).mean()) if self.Kb else 0.0,
            peak_burn_hour_share=float((burn_full[:, self.bio_a] > 0.95 * burn_hi).mean()) if self.Kb else 0.0,
        )
        return u_arr, diag, time.time() - t0


def run_flex_chp_state(args):
    year, weather = args
    out_p = OUT / f'flex_chp_{year}_WS{weather:02d}.json'
    if out_p.exists():
        return out_p.name, 0.0, True

    t0 = time.time()
    _single_blas()
    d = r39.load_merged_input(year, weather)
    shape = r39.hourly_shape_for_zones(d['zones'], weather)
    anc = r39.get_or_solve_anchors(d, year, weather, flex=True, gas_cut=0.30, use_cache=True)

    cmaps = r41.build_raw_country_maps(year)
    q_fleet = r39.country_twh_to_zone_mw(cmaps['Fleet'], year)
    q_cent = r39.country_twh_to_zone_mw(cmaps['Central'], year)
    q_de_fleet = np.where(d['countries'] == 'DE', q_fleet, 0.0)

    portfolio_groups = [
        ('Fleet', q_fleet, q_fleet, [
            ('Fleet_Flex_2x_24h', 2.0, 24.0),
            ('Fleet_Flex_3x_48h', 3.0, 48.0),
            ('Fleet_Flex_4x_168h', 4.0, 168.0),
        ]),
        ('Central', q_cent, None, [
            ('Central_Flex_2x_24h', 2.0, 24.0),
            ('Central_Flex_3x_48h', 3.0, 48.0),
            ('Central_Flex_4x_168h', 4.0, 168.0),
        ]),
        ('DE_Fleet', q_de_fleet, q_de_fleet, [
            ('DE_Fleet_Base_1x', 1.0, 0.0),
            ('DE_Fleet_Flex_2x_24h', 2.0, 24.0),
            ('DE_Fleet_Flex_3x_48h', 3.0, 48.0),
        ]),
    ]

    all_tags = []
    for port, _, _, cfgs in portfolio_groups:
        for tag, cm, sh in cfgs:
            all_tags.append((tag, port, cm, sh))

    pms = {t: [] for t, _, _, _ in all_tags}
    diags = {t: [] for t, _, _, _ in all_tags}
    times = {t: 0.0 for t, _, _, _ in all_tags}
    monthly_D = {t: [] for t, _, _, _ in all_tags}

    for m_idx, (s, e) in enumerate(lp_core39.MONTH_BOUNDS):
        shm = shape[s:e]
        dm = lp_core39.slice_month_data(d, s, e, anc[m_idx], anc[m_idx + 1])
        eng = lp_core39.WarmDispatchEngine(dm, year, flex=True, gas_cut=0.30, threads=1)
        r_0, _ = eng.solve_r0(include_dual=False)
        r_ret = r41.solve_custom_delta_on_engine(eng, -0.40 * (shm * q_fleet[None, :]), r_0)
        r_ret_de = r41.solve_custom_delta_on_engine(eng, -0.40 * (shm * q_de_fleet[None, :]), r_0)
        del eng
        gc.collect()

        ref_map = {'Fleet': r_ret, 'Central': r_0, 'DE_Fleet': r_ret_de}
        for port, q_mw, ret_mw, cfgs in portfolio_groups:
            q_in_m = shm * q_mw[None, :]
            ret_gen = (0.40 * (shm * ret_mw[None, :])) if ret_mw is not None else None
            ref_arr = ref_map[port]

            flex_cfgs = [(tag, cm, sh) for tag, cm, sh in cfgs if not (cm == 1.0 and sh == 0.0)]
            for tag, cm, sh in cfgs:
                if cm == 1.0 and sh == 0.0 and port == 'DE_Fleet':
                    u_arr_copy = dict(r_0)
                    u_arr_copy['resource_q_hourly'] = q_in_m
                    pm = acc.pair_metrics(u_arr_copy, ref_arr, B_MWh=float(q_in_m.sum()))
                    pms[tag].append(pm)
                    diags[tag].append(dict(raw_in_MWh=float(q_in_m.sum()), raw_burn_MWh=float(q_in_m.sum()),
                                           frac_shifted_hours=0.0, zero_burn_hour_share=0.0, peak_burn_hour_share=1.0))
                    monthly_D[tag].append(float(pm['fossil_fuel_displaced_MWh'] / max(pm['biomethane_MWh'], 1.0)))

            if flex_cfgs:
                f_eng = FlexCHPMonthEngine(dm, year, q_in_m, retire_gen_mwh=ret_gen, site_eff=0.40,
                                           max_cap_mult=max(c[1] for c in flex_cfgs), threads=1)
                for tag, cm, sh in flex_cfgs:
                    u_arr, dg, ts = f_eng.solve_config(cm, sh)
                    pm = acc.pair_metrics(u_arr, ref_arr, B_MWh=float(q_in_m.sum()))
                    pms[tag].append(pm)
                    diags[tag].append(dg)
                    times[tag] += ts
                    monthly_D[tag].append(float(pm['fossil_fuel_displaced_MWh'] / max(pm['biomethane_MWh'], 1.0)))
                del f_eng
                gc.collect()

        del dm, r_0, r_ret, r_ret_de
        gc.collect()

    records = []
    # Winter = Nov, Dec, Jan, Feb (indices 10, 11, 0, 1); Summer = May, Jun, Jul, Aug (indices 4, 5, 6, 7)
    win_ix = [0, 1, 10, 11]
    sum_ix = [4, 5, 6, 7]
    for tag, port, cm, sh in all_tags:
        pm_tot = lp_core39.sum_pair_metrics(pms[tag])
        fin = acc.finish_u1(pm_tot, site_eff=0.40)
        assert abs(fin['balance_residual_relative']) < 1e-6, f'{tag} resid {fin["balance_residual_relative"]}'
        tot_in = sum(x['raw_in_MWh'] for x in diags[tag])
        w_shift = sum(x['frac_shifted_hours'] * x['raw_in_MWh'] for x in diags[tag]) / max(tot_in, 1.0)
        w_zero = float(np.mean([x['zero_burn_hour_share'] for x in diags[tag]]))
        w_peak = float(np.mean([x['peak_burn_hour_share'] for x in diags[tag]]))
        dom_de = pm_tot['country_fossil_displaced_MWh'].get('DE', 0.0) / max(pm_tot['fossil_fuel_displaced_MWh'], 1e-6) if port == 'DE_Fleet' else None
        d_win = float(np.mean([monthly_D[tag][i] for i in win_ix]))
        d_sum = float(np.mean([monthly_D[tag][i] for i in sum_ix]))
        rec = r41.pack_full_power_record(
            tag, year, weather, pm_tot, k_deliv=K_RAW,
            extra=dict(
                family='flex_chp', portfolio=port, cap_mult=cm, stor_hours=sh,
                frac_shifted_gas=w_shift, zero_burn_hour_share=w_zero, peak_burn_hour_share=w_peak,
                D_winter_NDJF=d_win, D_summer_MJJA=d_sum,
                de_domestic_share=dom_de, solve_seconds=times[tag],
                net_site_GWP100_25=float(fin['avoided_GWP100_t_per_MWh'] - LEAK_25),
            ),
        )
        records.append(rec)

    dump(out_p, dict(utc=now(), year=int(year), weather=int(weather), elapsed_seconds=time.time() - t0, records=records))
    return out_p.name, time.time() - t0, False


# =============================================================================
# P0-3 UNIFICATION: SLOWER 2035 VRE AT EXACT 475.5 TWh_raw
# =============================================================================
def run_slow_vre_raw_one(weather: int):
    out_p = OUT / f'slow_vre_raw_2035_WS{weather:02d}.json'
    if out_p.exists():
        return out_p.name, 0.0, True
    t0 = time.time()
    _single_blas()
    d35 = r39.load_merged_input(2035, weather)
    d28 = r39.load_merged_input(2028, weather)
    d_slow = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in d35.items()}
    d_slow['vre'] = 0.5 * d28['vre'].astype(np.float64) + 0.5 * d35['vre'].astype(np.float64)
    del d35, d28
    gc.collect()
    anc_slow = lp_core39.solve_6h_hydro_anchors(d_slow, 2035, flex=True, gas_cut=0.30, threads=1)
    shape = r39.hourly_shape_for_zones(d_slow['zones'], weather)
    cmaps = r41.build_raw_country_maps(2035)
    q_cent = r39.country_twh_to_zone_mw(cmaps['Central'], 2035)
    q_fl = r39.country_twh_to_zone_mw(cmaps['Fleet'], 2035)

    pms_c, pms_fl_ret, pms_fl_inc = [], [], []
    for m_idx, (s, e) in enumerate(lp_core39.MONTH_BOUNDS):
        dm = lp_core39.slice_month_data(d_slow, s, e, anc_slow[m_idx], anc_slow[m_idx + 1])
        eng = lp_core39.WarmDispatchEngine(dm, 2035, flex=True, gas_cut=0.30, threads=1)
        r_0, _ = eng.solve_r0(include_dual=False)
        shm = shape[s:e]
        pmc, _ = eng.solve_u1(shm * q_cent[None, :], site_eff=0.40, from_r0_basis=True)
        pmf_inc, _ = eng.solve_u1(shm * q_fl[None, :], site_eff=0.40, from_r0_basis=True)
        r_ret = r41.solve_custom_delta_on_engine(eng, -0.40 * (shm * q_fl[None, :]), r_0)
        pmf_ret = acc.pair_metrics(r_0, r_ret, B_MWh=float((shm * q_fl[None, :]).sum()))
        pms_c.append(pmc); pms_fl_ret.append(pmf_ret); pms_fl_inc.append(pmf_inc)
        del eng, dm, r_0, r_ret
        gc.collect()

    recs = []
    for tag, pms in [('Central_SlowVRE_2035', pms_c), ('FleetRet_SlowVRE_2035', pms_fl_ret), ('Fleet_SlowVRE_2035', pms_fl_inc)]:
        pm_tot = lp_core39.sum_pair_metrics(pms)
        fin = acc.finish_u1(pm_tot, site_eff=0.40)
        assert abs(fin['balance_residual_relative']) < 1e-6
        recs.append(r41.pack_full_power_record(
            tag, 2035, weather, pm_tot, k_deliv=K_RAW,
            extra=dict(family='slow_vre_raw', net_site_energy_25=float(fin['avoided_GWP100_t_per_MWh'] - LEAK_25)),
        ))
    dump(out_p, dict(utc=now(), weather=int(weather), elapsed_seconds=time.time() - t0, records=recs))
    return out_p.name, time.time() - t0, False


# =============================================================================
# P0-3 UNIFICATION: OPERATIONAL CONTROLS AT EXACT 471.1-475.5 TWh_raw
# =============================================================================
def run_control_raw_state(args):
    ctrl_kind, year, weather = args
    out_p = OUT / f'ctrl_raw_{ctrl_kind}_{year}_WS{weather:02d}.json'
    if out_p.exists():
        return out_p.name, 0.0, True

    t0 = time.time()
    _single_blas()
    d = r39.load_merged_input(year, weather)
    shape = r39.hourly_shape_for_zones(d['zones'], weather)
    cmaps = r41.build_raw_country_maps(year)
    q_cent = r39.country_twh_to_zone_mw(cmaps['Central'], year)

    flex_flag = (ctrl_kind != 'no_flex')
    gas_cut_val = 0.0 if ctrl_kind == 'no_gascut' else 0.30
    anc = r39.get_or_solve_anchors(d, year, weather, flex=flex_flag, gas_cut=gas_cut_val, use_cache=(ctrl_kind == 'fixed_nuclear'))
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
            pm, ts = eng1.solve_u1(shape[s:e] * q_cent[None, :], site_eff=0.40, from_r0_basis=False)
            del eng1
        else:
            pm, ts = eng.solve_u1(shape[s:e] * q_cent[None, :], site_eff=0.40, from_r0_basis=True)
            del eng
        pm_list.append(pm); t_u1 += ts
        del dm, r0
        gc.collect()

    pm_tot = lp_core39.sum_pair_metrics(pm_list)
    fin = acc.finish_u1(pm_tot, site_eff=0.40)
    assert abs(fin['balance_residual_relative']) < 1e-6
    rec = r41.pack_full_power_record(
        f'ctrl_{ctrl_kind}', year, weather, pm_tot, k_deliv=K_RAW,
        extra=dict(family='control_raw', control_kind=ctrl_kind, solve_seconds=t_u1),
    )
    dump(out_p, dict(utc=now(), elapsed_seconds=time.time() - t0, record=rec))
    return out_p.name, time.time() - t0, False


# =============================================================================
# P0-3 UNIFICATION: FIXED-SUPPLY 2^3 FACTORIAL AT EXACT 475.5 TWh_raw
# =============================================================================
def run_factorial_raw_state(args):
    b_yr, v_yr, c_yr, weather = args
    out_p = OUT / f'fact_raw_B{b_yr}_V{v_yr}_C{c_yr}_WS{weather:02d}.json'
    if out_p.exists():
        return out_p.name, 0.0, True

    t0 = time.time()
    _single_blas()
    d = r39.load_merged_input(b_yr, weather)
    shape = r39.hourly_shape_for_zones(d['zones'], weather)
    cmaps35 = r41.build_raw_country_maps(2035)
    q_2035 = r39.country_twh_to_zone_mw(cmaps35['Central'], 2035)

    if v_yr != b_yr:
        dv = r39.load_merged_input(v_yr, weather)
        d['vre'] = dv['vre'].copy()
        del dv
        gc.collect()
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

    anc = r39.get_or_solve_anchors(d, b_yr, weather, flex=True, gas_cut=0.30, use_cache=(b_yr == v_yr == c_yr))
    pm_list = []; t_u1 = 0.0; t_r0 = 0.0
    for m_idx, (s, e) in enumerate(lp_core39.MONTH_BOUNDS):
        dm = lp_core39.slice_month_data(d, s, e, anc[m_idx], anc[m_idx + 1])
        eng = lp_core39.WarmDispatchEngine(dm, b_yr, flex=True, gas_cut=0.30, threads=1)
        _, tr = eng.solve_r0(include_dual=False); t_r0 += tr
        pm, ts = eng.solve_u1(shape[s:e] * q_2035[None, :], site_eff=0.40, from_r0_basis=True)
        pm_list.append(pm); t_u1 += ts
        del eng, dm
        gc.collect()

    pm_tot = lp_core39.sum_pair_metrics(pm_list)
    fin = acc.finish_u1(pm_tot, site_eff=0.40)
    assert abs(fin['balance_residual_relative']) < 1e-6
    rec = r41.pack_full_power_record(
        f'B{b_yr}_V{v_yr}_C{c_yr}', b_yr, weather, pm_tot, k_deliv=K_RAW,
        extra=dict(family='mechanism_2x3_raw', background_year=b_yr, vre_year=v_yr, price_year=c_yr,
                   solve_seconds=t_u1, r0_seconds=t_r0),
    )
    dump(out_p, dict(utc=now(), elapsed_seconds=time.time() - t0, record=rec))
    return out_p.name, time.time() - t0, False


# =============================================================================
# P0-3 UNIFICATION: 30 SINGLE-COUNTRY PERTURBATIONS (+ TOP-6 5X) AT EXACT RAW BIOGAS
# =============================================================================
def run_country30_raw_state(args):
    year, weather = args
    out_p = OUT / f'ctry_raw_{year}_WS{weather:02d}.json'
    if out_p.exists():
        return out_p.name, 0.0, True

    t0 = time.time()
    _single_blas()
    d = r39.load_merged_input(year, weather)
    shape = r39.hourly_shape_for_zones(d['zones'], weather)
    anc = r39.get_or_solve_anchors(d, year, weather, flex=True, gas_cut=0.30, use_cache=True)
    cmaps = r41.build_raw_country_maps(year)
    q_central = r39.country_twh_to_zone_mw(cmaps['Central'], year)
    countries_z = d['countries']
    zw = r39.zone_weights(year)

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
            pm, ts = eng.solve_u1(shm * q_by_c[ctry][None, :], site_eff=0.40, from_r0_basis=True)
            pm_c[ctry].append(pm); t_c[ctry] += ts
            if year == 2035 and ctry in TOP6_SCALE_COUNTRIES:
                pm5, ts5 = eng.solve_u1(shm * (q_by_c[ctry] * 5.0)[None, :], site_eff=0.40, from_r0_basis=False)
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
        extra_c = dict(
            family='country_raw', country=ctry, injection_scale=scale_by_c[ctry],
            domestic_fossil_MWh=dom_mwh, domestic_share=dom_share, solve_seconds=t_c[ctry],
        )
        if year == 2035:
            extra_c['country_fossil_displaced_MWh'] = pm_tot['country_fossil_displaced_MWh']
        records.append(r41.pack_full_power_record(f'Country_{ctry}', year, weather, pm_tot, k_deliv=K_RAW, extra=extra_c))
        if year == 2035 and ctry in TOP6_SCALE_COUNTRIES:
            pm5_tot = lp_core39.sum_pair_metrics(pm_5x[ctry])
            fin5 = acc.finish_u1(pm5_tot, site_eff=0.40)
            assert abs(fin5['balance_residual_relative']) < 1e-6
            records.append(r41.pack_full_power_record(
                f'Country5x_{ctry}', year, weather, pm5_tot, k_deliv=K_RAW,
                extra=dict(family='country_5x_raw', country=ctry, solve_seconds=t_5x[ctry]),
            ))

    dump(out_p, dict(utc=now(), year=int(year), weather=int(weather), elapsed_seconds=time.time() - t0, u1_records=records))
    return out_p.name, time.time() - t0, False


def _dispatch_task(item):
    mod, payload = item
    try:
        if mod == 'flex_chp':
            return mod, *run_flex_chp_state(payload)
        elif mod == 'slow_vre_raw':
            return mod, *run_slow_vre_raw_one(payload)
        elif mod == 'controls_raw':
            return mod, *run_control_raw_state(payload)
        elif mod == 'factorial_raw':
            return mod, *run_factorial_raw_state(payload)
        elif mod == 'country30_raw':
            return mod, *run_country30_raw_state(payload)
        raise ValueError(mod)
    except Exception:
        print(f'[FATAL WORKER ERROR] mod={mod} payload={payload}', flush=True)
        traceback.print_exc()
        sys.stdout.flush()
        raise


def smoke_test():
    _single_blas()
    year, weather = 2035, 3
    d = r39.load_merged_input(year, weather)
    shape = r39.hourly_shape_for_zones(d['zones'], weather)
    anc = r39.get_or_solve_anchors(d, year, weather, flex=True, gas_cut=0.30, use_cache=True)
    cmaps = r41.build_raw_country_maps(year)
    q_cent = r39.country_twh_to_zone_mw(cmaps['Central'], year)

    m_idx = 6  # July
    s, e = lp_core39.MONTH_BOUNDS[m_idx]
    dm = lp_core39.slice_month_data(d, s, e, anc[m_idx], anc[m_idx + 1])
    eng = lp_core39.WarmDispatchEngine(dm, year, flex=True, gas_cut=0.30, threads=1)
    r_0, _ = eng.solve_r0(include_dual=False)
    del eng

    q_in_m = shape[s:e] * q_cent[None, :]
    f_eng = FlexCHPMonthEngine(dm, year, q_in_m, site_eff=0.40, max_cap_mult=4.0, threads=1)
    for cm, sh in [(2.0, 24.0), (3.0, 48.0), (4.0, 168.0)]:
        u_arr, dg, ts = f_eng.solve_config(cm, sh)
        pm = acc.pair_metrics(u_arr, r_0, B_MWh=float(q_in_m.sum()))
        fin = acc.finish_u1(pm, site_eff=0.40)
        print(f'  Warm Flex {cm:.0f}x/{sh:.0f}h: D={fin["D_fossil_per_MWh"]:.6f}, s_f={fin["s_f"]:.4f}, '
              f'shifted={dg["frac_shifted_hours"]:.3f}, resid={fin["balance_residual_relative"]:.2e}, t={ts:.1f}s')
        assert abs(fin['balance_residual_relative']) < 1e-6
    print('WARM ENGINE SMOKE TEST PASSED!')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke-test', action='store_true')
    ap.add_argument('--modules', nargs='+', default=['flex_chp', 'country30_raw', 'controls_raw', 'factorial_raw', 'slow_vre_raw'])
    ap.add_argument('--workers', type=int, default=36)
    args = ap.parse_args()

    if args.smoke_test:
        smoke_test()
        return

    # Schedule longest tasks first (flex_chp -> country30_raw -> controls_raw -> factorial_raw -> slow_vre_raw)
    queue = []
    for mod in args.modules:
        if mod == 'flex_chp':
            queue.extend([('flex_chp', (y, w)) for y in (2028, 2035) for w in REP_WEATHERS])
        elif mod == 'country30_raw':
            queue.extend([('country30_raw', (y, w)) for y in YEARS for w in REP_WEATHERS])
        elif mod == 'controls_raw':
            queue.extend([('controls_raw', (ck, y, w)) for ck in ('fixed_nuclear', 'no_flex', 'no_gascut') for y in YEARS for w in REP_WEATHERS])
        elif mod == 'factorial_raw':
            queue.extend([('factorial_raw', (b, v, c, w)) for b in (2028, 2035) for v in (2028, 2035) for c in (2028, 2035) for w in REP_WEATHERS])
        elif mod == 'slow_vre_raw':
            queue.extend([('slow_vre_raw', w) for w in REP_WEATHERS])
        else:
            raise ValueError(f'Unknown module {mod}')

    t0 = time.time()
    print(f'[V56] Launching {len(queue)} total tasks across {args.workers} workers...', flush=True)
    done = 0; skipped = 0
    by_mod = {}
    ex = ProcessPoolExecutor(max_workers=args.workers)
    try:
        futs = [ex.submit(_dispatch_task, item) for item in queue]
        for fut in as_completed(futs):
            mod, name, sec, sk = fut.result()
            done += 1
            if sk: skipped += 1
            by_mod[mod] = by_mod.get(mod, 0) + 1
            print(f'  [{done:3d}/{len(queue)}] {mod:14s} {name:38s} {sec:6.1f}s (cached={skipped}, elapsed={(time.time()-t0)/60:.1f}m)', flush=True)
    except Exception:
        print('[V56] ABORTING POOL ON WORKER EXCEPTION!', flush=True)
        ex.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        ex.shutdown(wait=True)

    qa = dict(passed=True, utc=now(), total_tasks=len(queue), elapsed_minutes=(time.time() - t0) / 60.0, by_module=by_mod)
    dump(QA / 'v56_closure_run_qa.json', qa)
    print(f'[V56] ALL {len(queue)} TASKS COMPLETE in {(time.time()-t0)/60:.1f} min!', flush=True)


if __name__ == '__main__':
    main()
