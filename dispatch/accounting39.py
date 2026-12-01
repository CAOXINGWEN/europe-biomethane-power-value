"""Pan-European paired dispatch & multi-feedstock LCA accounting (V39, Europe-30, 46 bidding zones).

Extends V37 accounting37.py with 'Shale oil' in FOSSIL/THERMAL (present in Estonia EE00) and
integrates RED II/III upstream feedstock emissions alongside energy-stage marginal displacement.
"""
from __future__ import annotations
from pathlib import Path
import sys, json
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from common39 import HERE, V36

_NP_LOCAL = Path(__file__).resolve().parent / 'nonpower_parameters.json'
P36 = json.loads((_NP_LOCAL if _NP_LOCAL.is_file() else (V36 / 'inputs/nonpower_parameters.json')).read_text())
FOSSIL = ['gas', 'Lignite', 'Hard coal', 'Light oil', 'Heavy oil', 'Shale oil']
COMB = {
    'gas': P36['gas_combustion_t_per_MWh'],   # 0.20196
    'Lignite': 0.3636,
    'Hard coal': 0.34056,
    'Light oil': 0.26676,
    'Heavy oil': 0.27864,
    'Shale oil': 0.3852,                      # IPCC 2006 stationary combustion oil shale 107 kg CO2/GJ = 0.3852 t/MWh
}
UP_FIXED = {
    'Lignite': 0.010,
    'Hard coal': 0.038,
    'Light oil': 0.07884,
    'Heavy oil': 0.02052,
    'Shale oil': 0.020,
}


def gas_upstream(h):
    v = P36['gas_upstream_inventory_g_per_MJ']; g = P36[h]
    return (v['CO2'] + v['CH4'] * g['fossil_CH4'] + v['N2O'] * g['N2O']) * 0.0036


EF = {h: {k: COMB[k] + (gas_upstream(h) if k == 'gas' else UP_FIXED[k]) for k in FOSSIL} for h in ['GWP100', 'GWP20']}
THERMAL = ['Nuclear', 'Biofuel', 'Lignite', 'Hard coal', 'Light oil', 'Heavy oil', 'Shale oil']


def generation(a):
    gen = {'gas': float(a['gas'].sum())}
    fuel = {'gas': float((a['gas'] / a['gas_efficiency'][None, :]).sum())}
    tech = np.asarray(a['thermal_technology'])
    eff = np.asarray(a['thermal_efficiency'])
    td = a['thermal_dispatch']
    for t in THERMAL:
        ix = tech == t
        gen[t] = float(td[:, ix].sum()) if ix.any() else 0.0
        if t in FOSSIL:
            fuel[t] = float((td[:, ix] / eff[ix][None, :]).sum()) if ix.any() else 0.0
    return gen, fuel


def pair_metrics(u, r, B_MWh: float | None = None):
    gu, fu = generation(u); g0, f0 = generation(r)
    B = float(B_MWh if B_MWh is not None else u['resource_q_hourly'].sum())
    dF = {k: f0[k] - fu[k] for k in FOSSIL}
    d = dict(biomethane_MWh=B, **{f'delta_fuel_{k}_MWh': v for k, v in dF.items()})
    d['fossil_fuel_displaced_MWh'] = sum(dF.values())
    for h in ['GWP100', 'GWP20']:
        d[f'avoided_{h}_t'] = sum(dF[k] * EF[h][k] for k in FOSSIL)
    d['avoided_combustion_t'] = sum(dF[k] * COMB[k] for k in FOSSIL)

    went = {f'reduced_{k}': g0[k] - gu[k] for k in ['gas'] + THERMAL}
    for k in ['hydrogen', 'external_import', 'hydro_generation', 'existing_battery_discharge', 'dsr', 'unserved']:
        went[f'reduced_{k}'] = float(r[k].sum() - u[k].sum())
    for k in ['curtailment', 'hydro_pumping', 'existing_battery_charge']:
        went[f'increased_{k}'] = float(u[k].sum() - r[k].sum())
    went['increased_idsr_consumption'] = float(u['idsr_consumption'].sum() - r['idsr_consumption'].sum())
    if 'flex_consumption' in u and 'flex_consumption' in r:
        typ = np.asarray(u['flex_type']); eff = np.asarray(u['flex_eff'])
        dc = u['flex_consumption'].sum(axis=0) - r['flex_consumption'].sum(axis=0)
        went['increased_electrolyser_consumption'] = float(dc[typ == 'Electrolyser'].sum())
        went['increased_power_to_heat_consumption'] = float(dc[typ == 'Power to heat'].sum())
        d['extra_hydrogen_MWh'] = float((dc * eff)[typ == 'Electrolyser'].sum())
    d.update({f'balance_{k}_MWh': v for k, v in went.items()})
    d['fossil_generation_reduction_MWh'] = sum(g0[k] - gu[k] for k in FOSSIL)
    d['delta_EENS_MWh'] = float(r['unserved'].sum() - u['unserved'].sum())

    # Domestic vs cross-border fossil displacement by country
    countries = np.asarray(u['countries'])
    th_zone = np.asarray(u['thermal_zone'])
    th_tech = np.asarray(u['thermal_technology'])
    th_eff = np.asarray(u['thermal_efficiency'])
    dom_map = {}
    for c in np.unique(countries):
        z_mask = countries == c
        gas_df = float(((r['gas'][:, z_mask] - u['gas'][:, z_mask]) / u['gas_efficiency'][z_mask][None, :]).sum())
        oth_df = 0.0
        for t in FOSSIL:
            if t == 'gas': continue
            t_mask = (th_tech == t) & np.isin(th_zone, np.flatnonzero(z_mask))
            if t_mask.any():
                oth_df += float(((r['thermal_dispatch'][:, t_mask] - u['thermal_dispatch'][:, t_mask]) / th_eff[t_mask][None, :]).sum())
        dom_map[str(c)] = gas_df + oth_df
    d['country_fossil_displaced_MWh'] = dom_map
    return d


def finish_u1(d, site_eff=0.40):
    B = d['biomethane_MWh']; site = site_eff * B
    out = dict(site_generation_MWh=site)
    out['D_fossil_per_MWh'] = d['fossil_fuel_displaced_MWh'] / B
    for h in ['GWP100', 'GWP20']:
        out[f'avoided_{h}_t_per_MWh'] = d[f'avoided_{h}_t'] / B
    out['s_f'] = d['fossil_generation_reduction_MWh'] / site
    out['m_t_per_MWh_e'] = d['avoided_GWP100_t'] / d['fossil_generation_reduction_MWh'] if abs(d['fossil_generation_reduction_MWh']) > 1e-6 else np.nan
    out['MEF_t_per_MWh_e'] = d['avoided_GWP100_t'] / site
    bal = sum(v for k, v in d.items() if k.startswith('balance_'))
    out['balance_residual_MWh'] = site - bal
    out['balance_residual_relative'] = (site - bal) / site
    return out
