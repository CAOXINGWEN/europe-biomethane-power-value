"""Self-contained open-source 46-zone pan-European paired LP replay benchmark (Europe-30, ERAA 2025).

Requires ONLY Python >= 3.9, NumPy, and SciPy (`scipy.optimize.linprog(..., method='highs')`) —
no commercial solver license and zero external directory dependencies.

Solves two full 46-zone, 168-hour (April 2035, weather year WS03) paired linear programs on the exact
manuscript nodal formulation (all 46 bidding zones, 164 cross-border interconnectors, 76 aggregated
hydro cascades, utility-scale batteries, nuclear, coal/lignite/gas/oil/shale thermal fleet, water
electrolysers, power-to-heat, hydrogen turbines, DSR/IDSR, and VOLL = 100,000 EUR/MWh):
  1. `central_raw_2035_ws03_april`: Europe-30 Central sustainable anaerobic-digestion raw biogas
     (`475.48 TWh_raw/yr` -> `190.19 TWhe/yr` at 40% electrical efficiency);
  2. `fleet_repurpose_2035_ws03_april`: Coupled repurposing of Europe's existing `161.91 TWh_raw/yr`
     biogas power fleet (simultaneously retiring `-0.40 B_raw` generation and adding `+0.03 * 0.9408 B_raw`
     upgrading electricity load, paired against the retired-fleet baseline and gas-grid injection).

Verifies exact numerical agreement (`|diff| < 1e-4`) against Cardinal Optimizer (COPT) reference solutions.
"""
from __future__ import annotations
from pathlib import Path
import json
import sys
import numpy as np
from scipy.sparse import coo_matrix
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
DATA_PATH = HERE / 'case_46zone_2035_ws03.npz'


class SparseBuilder:
    def __init__(self):
        self.n = 0
        self.lo, self.hi, self.cost = [], [], []
        self.er, self.ec, self.ev, self.eb = [], [], [], []
        self.ur, self.uc, self.uv, self.ub = [], [], [], []
        self.ne = 0
        self.nu = 0

    def block(self, shape, upper=np.inf, lower=0.0, cost=0.0):
        sz = int(np.prod(shape))
        ids = np.arange(self.n, self.n + sz, dtype=np.int64).reshape(shape)
        self.n += sz
        self.lo.append(np.broadcast_to(lower, shape).ravel().astype(np.float64, copy=True))
        self.hi.append(np.broadcast_to(upper, shape).ravel().astype(np.float64, copy=True))
        self.cost.append(np.broadcast_to(cost, shape).ravel().astype(np.float64, copy=True))
        return ids

    def rows(self, terms, rhs, eq=True):
        rhs = np.asarray(rhs, dtype=np.float64)
        n = rhs.size
        start = self.ne if eq else self.nu
        for ids, coef in terms:
            ids = np.asarray(ids)
            co = np.broadcast_to(coef, ids.shape).ravel().astype(np.float64)
            rr = (np.broadcast_to(np.arange(n).reshape(rhs.shape), ids.shape).ravel()
                  if ids.shape == rhs.shape else np.repeat(np.arange(n), ids.size // n))
            (self.er if eq else self.ur).append(rr + start)
            (self.ec if eq else self.uc).append(ids.ravel())
            (self.ev if eq else self.uv).append(co)
        (self.eb if eq else self.ub).append(rhs.ravel())
        if eq:
            self.ne += n
        else:
            self.nu += n

    def matrices(self):
        def sp(r, c, v, n):
            return coo_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(n, self.n)).tocsc() if v else None
        return (
            sp(self.er, self.ec, self.ev, self.ne),
            np.concatenate(self.eb),
            sp(self.ur, self.uc, self.uv, self.nu),
            np.concatenate(self.ub) if self.ub else np.zeros(0),
            np.concatenate(self.cost),
            np.column_stack([np.concatenate(self.lo), np.concatenate(self.hi)]),
        )


def solve_46zone_state(d: dict, fixed_other_override: np.ndarray | None = None, delta_gen_mwh: np.ndarray | None = None) -> dict:
    T, Z = d['demand'].shape
    H = len(d['hydro_zone'])
    E = len(d['edge_from'])
    gas_cut = 0.30
    voll = 1e5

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

    b = SparseBuilder()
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
    fo = fixed_other_override if fixed_other_override is not None else d['fixed_other']
    fixed_r0 = (fo - d['base'][None, :]) + excess_btm
    delta_d = -delta_gen_mwh if delta_gen_mwh is not None else np.zeros((T, Z), dtype=np.float64)

    gas = b.block((T, Z), d['gas_cap'] * (1.0 - gas_cut * d['event'][:, None]), cost=d['gas_cost'])
    h2cap = np.broadcast_to(np.asarray(d['hydrogen_cap'], dtype=np.float64), (T, Z))
    h2_a = np.flatnonzero(h2cap.max(axis=0) > 1e-8)
    h2 = b.block((T, len(h2_a)), h2cap[:, h2_a], cost=d['hydrogen_cost_eur_per_MWh'][:, h2_a])
    thermal = b.block(d['thermal_cap'].shape, d['thermal_cap'], 0.0, cost=d['thermal_cost'])

    ext_cap = d['external_cap'] * 0.5
    ext_a = np.flatnonzero(ext_cap.max(axis=0) > 1e-8)
    ext = b.block((T, len(ext_a)), ext_cap[:, ext_a], cost=100.0)

    spill_ub = np.maximum(0.0, d['vre'] + d['ror'] + fixed_r0 - delta_d)
    spill = b.block((T, Z), spill_ub, cost=0.0)
    uns_ub = np.maximum(0.0, eff_demand + delta_d + iextra_node)
    uns = b.block((T, Z), uns_ub, cost=voll)

    hg = b.block((T, H), d['hydro_gen_cap'], cost=0.001)
    hp_a = np.flatnonzero(d['hydro_pump_cap'].max(axis=0) > 1e-8)
    hp = b.block((T, len(hp_a)), d['hydro_pump_cap'][:, hp_a], cost=0.001)
    hs = b.block((T, H), h_hi, h_lo, cost=0.0)
    hw_ub = np.broadcast_to(h_hi.max(axis=0) + d['hydro_inflow'].max(axis=0) * 24.0 + 1e5, (T, H))
    hw = b.block((T, H), hw_ub, 0.0, cost=0.0001)

    bat_a = np.flatnonzero((d['battery_energy'] > 1e-8) & (d['battery_power'] > 1e-8))
    bc = b.block((T, len(bat_a)), d['battery_power'][bat_a], cost=0.001)
    bd = b.block((T, len(bat_a)), d['battery_discharge_power'][bat_a], cost=0.001)
    bs = b.block((T, len(bat_a)), d['battery_energy'][bat_a], cost=0.0)

    flow = b.block((T, E), d['edge_cap'], cost=0.0001)
    ds = b.block((T, D_n), dc, cost=2000.0)
    iconsume = b.block(ibase.shape, iupper, cost=0.0)

    f_zone = d['flex_zone']
    f_cap = d['flex_cap']
    f_price = d['flex_price']
    K_f = len(f_cap)
    flex_blk = b.block((T, K_f), np.broadcast_to(f_cap, (T, K_f)), cost=np.broadcast_to(-f_price, (T, K_f))) if K_f else np.empty((T, 0), dtype=np.int64)

    for k in range(ibase.shape[1]):
        labels, inv = np.unique(iwindow[:, k], return_inverse=True)
        rhs_w = np.bincount(inv, weights=ibase[:, k], minlength=len(labels))
        st = b.ne
        b.rows([], rhs_w)
        b.er.append(st + inv); b.ec.append(iconsume[:, k]); b.ev.append(np.ones(T))

    bal_rhs = eff_demand - d['vre'] - d['ror'] - fixed_r0 - ibase_node + delta_d
    bal_start = b.ne
    b.rows([(gas, 1), (spill, -1), (uns, 1)], bal_rhs)
    for arr, zn, sgn in [
        (h2, h2_a, 1), (ext, ext_a, 1), (bc, bat_a, -1), (bd, bat_a, 1),
        (thermal, d['thermal_zone'], 1), (hg, d['hydro_zone'], 1), (hp, d['hydro_zone'][hp_a], -1),
        (ds, dz, 1), (flow, d['edge_to'], 1), (flow, d['edge_from'], -1),
        (iconsume, izone, -1), (flex_blk, f_zone, -1),
    ]:
        if arr.size:
            b.er.append((np.arange(T)[:, None] * Z + zn[None, :] + bal_start).ravel())
            b.ec.append(arr.ravel()); b.ev.append(np.full(arr.size, float(sgn)))

    if ibase.shape[1] > 0:
        idsr_ub_start = b.nu
        b.rows([(uns, 1)], np.maximum(0.0, eff_demand + delta_d - ibase_node), eq=False)
        b.ur.append((np.arange(T)[:, None] * Z + izone[None, :] + idsr_ub_start).ravel())
        b.uc.append(iconsume.ravel()); b.uv.append(-np.ones(iconsume.size))

    hrhs = d['hydro_inflow'].copy()
    hrhs[0] += h_init
    st_h = b.ne
    b.rows([(hs, 1), (hg, 1), (hw, 1)], hrhs)
    if len(hp_a):
        b.er.append((np.arange(T)[:, None] * H + hp_a[None, :] + st_h).ravel())
        b.ec.append(hp.ravel()); b.ev.append(np.full(hp.size, -float(d['pump_eta'])))
    b.er.append((st_h + np.arange(H, T * H)).ravel()); b.ec.append(hs[:-1].ravel()); b.ev.append(np.full((T - 1) * H, -1.0))
    b.rows([(hs[-1], 1)], h_term)

    eb = float(d['battery_eta'])
    if len(bat_a):
        b.rows([(bs, 1), (np.roll(bs, 1, axis=0), -1), (bc, -eb), (bd, 1.0 / eb)], np.zeros((T, len(bat_a))))
        b.rows([(bs[-1], 1)], 0.5 * d['battery_energy'][bat_a])

    if D_n:
        b.rows([(ds.reshape(T // 24, 24, D_n).transpose(0, 2, 1).reshape(-1, 24), 1)], np.tile(dc * dh, T // 24), eq=False)

    for name, ext_s, in_s, out_s in [('net_import_cap', 1, 1, -1), ('net_export_cap', -1, -1, 1), ('gross_import_cap', 1, 1, 0), ('gross_export_cap', 0, 0, 1)]:
        cap = d[name]
        fin = cap < 9e6
        if not fin.any():
            continue
        st_l = b.nu
        b.rows([], cap[fin], eq=False)
        rids = np.full((T, Z), -1, dtype=np.int64)
        rids[fin] = np.arange(fin.sum()) + st_l
        if ext_s and len(ext_a):
            rr = rids[:, ext_a]; kp = rr >= 0
            b.ur.append(rr[kp]); b.uc.append(ext[kp]); b.uv.append(np.full(int(kp.sum()), float(ext_s)))
        for nodes, sgn in [(d['edge_to'], in_s), (d['edge_from'], out_s)]:
            if not sgn:
                continue
            rr = rids[:, nodes]; kp = rr >= 0
            b.ur.append(rr[kp]); b.uc.append(flow[kp]); b.uv.append(np.full(int(kp.sum()), float(sgn)))

    A_eq, b_eq, A_ub, b_ub, cost, bounds = b.matrices()
    res = linprog(
        cost, A_ub=A_ub, b_ub=b_ub if A_ub is not None else None,
        A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs',
        options={'primal_feasibility_tolerance': 1e-7, 'dual_feasibility_tolerance': 1e-7},
    )
    if not res.success:
        raise RuntimeError(f'HiGHS LP failed: {res.message}')

    x = res.x
    tech = np.asarray(d['thermal_technology'])
    eff = np.asarray(d['thermal_efficiency'])
    td = x[thermal]
    fuel = {'gas': float((x[gas] / d['gas_efficiency'][None, :]).sum())}
    gen = {'gas': float(x[gas].sum()), 'Nuclear': float(td[:, tech == 'Nuclear'].sum())}
    for fk in ['Lignite', 'Hard coal', 'Light oil', 'Heavy oil', 'Shale oil']:
        ix = tech == fk
        fuel[fk] = float((td[:, ix] / eff[ix][None, :]).sum()) if ix.any() else 0.0
    f_type = np.asarray(d['flex_type'])
    fc = x[flex_blk] if K_f else np.zeros((T, 0))
    el_mwh = float(fc[:, f_type == 'Electrolyser'].sum()) if K_f else 0.0
    return dict(
        fuel=fuel,
        gen=gen,
        curtailment_MWh=float(x[spill].sum()),
        electrolyser_MWh=el_mwh,
    )


def main():
    with np.load(DATA_PATH, allow_pickle=False) as f:
        d = {k: f[k].copy() for k in f.files}

    ef_map = json.loads(str(d['ef_gwp100_json'].item()))
    ref = json.loads(str(d['copt_reference_json'].item()))

    # Case 1: Europe-30 Central Sustainable AD (475.48 TWh_raw/yr -> 40% efficiency on-site power)
    r0 = solve_46zone_state(d)
    q_ce = d['q_central_raw_hourly']
    u_ce = solve_46zone_state(d, delta_gen_mwh=0.40 * q_ce)
    B_ce = float(q_ce.sum())
    D_ce = sum(r0['fuel'][k] - u_ce['fuel'][k] for k in ef_map) / B_ce
    a_ce = sum(ef_map[k] * (r0['fuel'][k] - u_ce['fuel'][k]) for k in ef_map) / B_ce
    el_share = (u_ce['electrolyser_MWh'] - r0['electrolyser_MWh']) / (0.40 * B_ce)

    # Case 2: Coupled Existing Biogas Fleet Repurposing (161.91 TWh_raw/yr: retire -0.40 B_raw + add +0.028224 B_raw load)
    q_fl = d['q_fleet_raw_hourly']
    fo_ret = d['fixed_other'] - 0.40 * q_fl
    d_ret = dict(d)
    d_ret['hydro_initial'] = d['hydro_initial_ret']
    d_ret['hydro_terminal'] = d['hydro_terminal_ret']
    r_ret = solve_46zone_state(d_ret, fixed_other_override=fo_ret)
    u_fl_grd = solve_46zone_state(d_ret, fixed_other_override=fo_ret, delta_gen_mwh=-(0.03 * 0.9408) * q_fl)
    B_fl = float(q_fl.sum())
    D_fl_ret = sum(r_ret['fuel'][k] - r0['fuel'][k] for k in ef_map) / B_fl
    a_fl_ret = sum(ef_map[k] * (r_ret['fuel'][k] - r0['fuel'][k]) for k in ef_map) / B_fl
    upg_co2_fl = sum(ef_map[k] * (u_fl_grd['fuel'][k] - r_ret['fuel'][k]) for k in ef_map) / B_fl
    repurpose_gain_per_MWh_raw = 0.9408 * ef_map['gas'] - upg_co2_fl - a_fl_ret

    ok1 = abs(D_ce - ref['central']['D']) < 1e-4 and abs(a_ce - ref['central']['avoided_GWP100']) < 1e-4
    ok2 = abs(D_fl_ret - ref['fleet_repurpose']['D_ret']) < 1e-4 and abs(repurpose_gain_per_MWh_raw - ref['fleet_repurpose']['gain_per_MWh_raw']) < 1e-4

    out1 = dict(
        case='central_raw_46zone_2035_ws03_april_168h',
        zones=int(d['demand'].shape[1]),
        hours=int(d['demand'].shape[0]),
        D_per_MWh_raw=D_ce,
        avoided_tCO2e_per_MWh_raw=a_ce,
        electrolyser_sink_share=el_share,
        verified_against_copt=bool(ok1),
    )
    out2 = dict(
        case='fleet_repurpose_46zone_2035_ws03_april_168h',
        zones=int(d['demand'].shape[1]),
        hours=int(d['demand'].shape[0]),
        D_retirement_per_MWh_raw=D_fl_ret,
        avoided_retirement_tCO2e_per_MWh_raw=a_fl_ret,
        repurpose_gain_tCO2e_per_MWh_raw=repurpose_gain_per_MWh_raw,
        verified_against_copt=bool(ok2),
    )
    print(json.dumps(out1))
    print(json.dumps(out2))
    if not (ok1 and ok2):
        sys.exit(1)


if __name__ == '__main__':
    main()
