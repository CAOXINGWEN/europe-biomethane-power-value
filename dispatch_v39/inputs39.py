"""Build 46-zone (Europe-30: EU-27 + UK + NO + CH) chronological ERAA 2025 system & thermal inputs across 2028, 2030, 2033, 2035 and WS01-WS36.

Includes an automated 24-zone V37 backward-reproduction check (--verify-v37) before building the 46-zone inputs.
"""
from __future__ import annotations
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys, os, re, math, json, hashlib, argparse
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from common39 import (
    HERE, ROOT, DS, RAW_ERAA, DASH, DEMAND_RAW, RES_RAW, OTHER_RAW, COMMON_RAW, NTC_RAW, ETIP_RAW,
    EVA_XLSX, LUO_STATION, V36, V37, YEARS, YI, WEATHERS, TRAIN_WEATHERS, COUNTRIES, ZONES, ZONE_TO_COUNTRY,
    now, sha, dump, arrays, save_arrays
)

THERMAL_TECHS = ('Natural gas', 'Hard coal', 'Lignite', 'Light oil', 'Heavy oil', 'Shale oil', 'Nuclear', 'Biofuel')
SPLIT_TECHS = ['Nuclear', 'Lignite', 'Hard coal', 'Light oil', 'Heavy oil', 'Shale oil', 'Biofuel']

THERMAL_TO_FOR = {
    'Natural gas': 'Gas',
    'Light oil': 'Oil',
    'Heavy oil': 'Oil',
    'Shale oil': 'Oil',
    'Hard coal': 'Coal',
    'Lignite': 'Lignite',
    'Nuclear': 'Nuclear',
    'Biofuel': 'OtherNon-RES',
    'Hydrogen': 'Hydrogen',
}
THERMAL_TO_MAINT = {
    'Natural gas': 'Gas',
    'Light oil': 'Light oil',
    'Heavy oil': 'Heavy oil',
    'Shale oil': 'Shale oil',
    'Hard coal': 'Hard coal',
    'Lignite': 'Lignite',
    'Nuclear': 'Nuclear',
    'Hydrogen': 'Hydrogen',
}
ETA_SPLIT = {'Nuclear': .33, 'Lignite': .40, 'Hard coal': .40, 'Light oil': .35, 'Heavy oil': .40, 'Shale oil': .35, 'Biofuel': .40}
EF_SPLIT = {'Nuclear': 0., 'Lignite': .3636, 'Hard coal': .34056, 'Light oil': .26676, 'Heavy oil': .27864, 'Shale oil': .3852, 'Biofuel': 0.}
VOM_SPLIT = {'Nuclear': 9., 'Lignite': 3.3, 'Hard coal': 3.3, 'Light oil': 1.1, 'Heavy oil': 3.3, 'Shale oil': 3.3, 'Biofuel': 25.}

HYDRO_CODE_TO_TECH = {
    'HCL': 'Closed loop pumping',
    'HOL': 'Open loop pumping',
    'HPI': 'Pondage',
    'HRI': 'Reservoir',
    'HRR': 'Run of river',
}
VRE_TECH_MAP = {
    'Wind onshore': ('Wind_Onshore', 'wind'),
    'Wind offshore': ('Wind_Offshore', 'wind'),
    'Wind offshore fixed': ('Wind_Offshore', 'wind'),
    'Wind offshore floating': ('Wind_Offshore', 'wind'),
    'Solar PV rooftop residential': ('PV_residential_rooftop', 'solar'),
    'Solar PV rooftop industrial': ('PV_industrial_rooftop', 'solar'),
    'Solar PV utility non-tracking': ('PV_utility_fixed', 'solar'),
    'Solar PV utility tracking': ('PV_utility_tracking', 'solar'),
}

UTC_ZERO_ZONES = {'UK00', 'UKNI', 'PT00', 'IE00'}
UTC_TWO_ZONES = {'BG00', 'GR00', 'GR03', 'RO00', 'CY00', 'EE00', 'FI00', 'LT00', 'LV00'}


def calendar_for_year(year: int) -> pd.DatetimeIndex:
    idx = pd.date_range(f'{year}-01-01', f'{year}-12-31 23:00:00', freq='h')
    return idx[~((idx.month == 2) & (idx.day == 29))]


def eva_class_of(name: str) -> str:
    lo = name.lower()
    if 'hydrogen' in lo: return 'Hydrogen'
    if 'shale' in lo: return 'Shale oil'
    if 'gas' in lo: return 'Natural gas'
    for tech in ('Hard coal', 'Lignite', 'Heavy oil', 'Light oil', 'Nuclear', 'Biofuel'):
        if tech.lower() in lo: return tech
    if name in ('DSR', 'Battery'): return name
    raise ValueError('Unclassified EVA technology: ' + str(name))


def _load_zone_year_demand_vre(args):
    zone, year, vre_caps = args
    ws_cols = [f'WS{w:02d}' for w in range(1, 37)]
    dem_path = DEMAND_RAW / f'Demand timeseries/{zone}_Demand_total_{year}_National Trends.csv'
    dem_df = pd.read_csv(dem_path, usecols=ws_cols)
    assert len(dem_df) == 8760, f'Unexpected demand rows {dem_path}: {len(dem_df)}'
    dem = dem_df.to_numpy(dtype=np.float32).T   # (36, 8760)

    wind = np.zeros((36, 8760), dtype=np.float32)
    solar = np.zeros((36, 8760), dtype=np.float32)
    res_dir = RES_RAW / 'Capacity Factors_250716'
    all_res = {p.name.lower(): p for p in res_dir.glob(f'{zone}_CapacityFactors_*_{year}.csv')}
    for (cf_stem, domain), cap_mw in vre_caps.items():
        if cap_mw <= 0:
            continue
        fn = f'{zone}_capacityfactors_{cf_stem}_{year}.csv'.lower()
        p = all_res[fn]
        # Find Date, header line
        with p.open('r', encoding='utf-8-sig') as f:
            skip = next(i for i, line in enumerate(f) if line.startswith('Date,'))
        cf_df = pd.read_csv(p, skiprows=skip, usecols=ws_cols)
        assert len(cf_df) == 8760, f'Unexpected CF rows {p}: {len(cf_df)}'
        gen = cf_df.to_numpy(dtype=np.float32).T * np.float32(cap_mw)
        if domain == 'wind':
            wind += gen
        else:
            solar += gen
    return zone, year, dem, wind, solar


def _parse_ntc_year(args):
    year, zones = args
    z_set = set(zones)
    z_idx = {z: i for i, z in enumerate(zones)}
    Z = len(zones)
    T = 8760
    cal = calendar_for_year(year)
    p = NTC_RAW / f'NTCs Consolidated TY{year}.xlsx'

    internal_ntc = np.zeros((T, Z, Z), dtype=np.float32)
    external_in = np.zeros((T, Z), dtype=np.float32)

    for sh in ('HVAC', 'HVDC'):
        df = pd.read_excel(p, sheet_name=sh, header=None)
        from_row = df.iloc[8]
        to_row = df.iloc[9]
        for_row = df.iloc[12]
        body = df.iloc[16:].copy()
        leap = body.iloc[:, 0].astype(str).str.strip().eq('29.02.')
        body = body[~leap]
        assert len(body) == T, f'{year} {sh} rows={len(body)}'
        rawtime = pd.to_datetime(body.iloc[:, 0].astype(str).str.strip() + str(year), format='%d.%m.%Y') + pd.to_timedelta(pd.to_numeric(body.iloc[:, 1]) - 1, unit='h')
        assert np.array_equal(rawtime.to_numpy(), cal.to_numpy())

        for col in range(2, df.shape[1]):
            fz = str(from_row.iloc[col] or '').strip()
            tz = str(to_row.iloc[col] or '').strip()
            if not fz or not tz or fz == 'nan' or tz == 'nan':
                continue
            in_f, in_t = fz in z_set, tz in z_set
            if not in_f and not in_t:
                continue
            vals = pd.to_numeric(body.iloc[:, col], errors='coerce').fillna(0.0).to_numpy(dtype=np.float32)
            for_pct = pd.to_numeric(pd.Series([for_row.iloc[col]]), errors='coerce').fillna(0.0).iloc[0]
            avail = vals * np.float32(1.0 - float(for_pct) / 100.0)
            if in_f and in_t:
                internal_ntc[:, z_idx[fz], z_idx[tz]] += avail
            elif (not in_f) and in_t:
                external_in[:, z_idx[tz]] += avail

    # Parse Limits sheet (explicit net/gross import/export limits)
    lim_df = pd.read_excel(p, sheet_name='Limits', header=None)
    mapping = {
        'Net import limit': 'net_import_cap',
        'Net export limit': 'net_export_cap',
        'Gross import limit': 'gross_import_cap',
        'Gross export limit': 'gross_export_cap',
    }
    limits = {v: np.full((T, Z), 1e7, dtype=np.float64) for v in mapping.values()}
    body_l = lim_df.iloc[10:].copy()
    leap_l = body_l.iloc[:, 0].astype(str).str.strip().eq('29.02.')
    body_l = body_l[~leap_l]
    assert len(body_l) == T
    for col in range(2, lim_df.shape[1]):
        node = str(lim_df.iloc[7, col] or '').split(' - ', 1)[0].strip()
        kind = str(lim_df.iloc[8, col] or '').strip()
        if node not in z_set or kind not in mapping:
            continue
        vals = pd.to_numeric(body_l.iloc[:, col], errors='coerce').to_numpy(dtype=np.float64)
        if not np.isfinite(vals).all():
            raise ValueError(f'Missing NTC limit {year} {node} {kind}')
        limits[mapping[kind]][:, z_idx[node]] = np.minimum(limits[mapping[kind]][:, z_idx[node]], vals)

    return year, internal_ntc, external_in, limits


def compute_h72_events(demand: np.ndarray, wind: np.ndarray, solar: np.ndarray,
                       wind_cap: np.ndarray, solar_cap: np.ndarray, zones: list[str], zone_to_country: dict[str, str]) -> np.ndarray:
    """Exact V1/V3/V7 H72 climatology-normalized joint low-VRE + high net-load pressure coincidence (>=3 countries, >=72h).
    demand, wind, solar: (Y, W, T, Z); wind_cap, solar_cap: (Y, Z). Returns bool mask (Y, W, T).
    """
    Y_n, W_n, T_n, _ = demand.shape
    countries = sorted({zone_to_country[z] for z in zones})
    z_country = np.array([zone_to_country[z] for z in zones])
    events_out = np.zeros((Y_n, W_n, T_n), dtype=bool)
    window = 72

    def rsum2d(a):
        p = np.concatenate([np.zeros((a.shape[0], 1), dtype=np.float64), np.cumsum(a, axis=1, dtype=np.float64)], axis=1)
        return p[:, window:] - p[:, :-window]

    def rsum1d(a):
        p = np.concatenate([[0.0], np.cumsum(a, dtype=np.float64)])
        return p[window:] - p[:-window]

    for yi in range(Y_n):
        coinc = np.zeros((W_n, T_n), dtype=np.int16)
        for c in countries:
            ix = z_country == c
            c_dem = demand[yi, :, :, :][:, :, ix].sum(axis=2, dtype=np.float64)
            c_wnd = wind[yi, :, :, :][:, :, ix].sum(axis=2, dtype=np.float64)
            c_sol = solar[yi, :, :, :][:, :, ix].sum(axis=2, dtype=np.float64)
            w_cap = float(wind_cap[yi, ix].sum())
            s_cap = float(solar_cap[yi, ix].sum())
            w_cf = c_wnd / w_cap if w_cap > 0 else np.full_like(c_wnd, np.nan)
            s_cf = c_sol / s_cap if s_cap > 0 else np.full_like(c_sol, np.nan)
            net = c_dem - c_wnd - c_sol

            w_clim = np.nanmean(w_cf, axis=0)
            s_clim = np.nanmean(s_cf, axis=0)
            w_sum = rsum2d(w_cf); s_sum = rsum2d(s_cf); n_mean = rsum2d(net) / window
            ew_sum = rsum1d(w_clim); es_sum = rsum1d(s_clim)

            w_idx = np.full_like(w_sum, np.nan); np.divide(w_sum, ew_sum[None, :], out=w_idx, where=ew_sum[None, :] > 1e-12)
            s_idx = np.full_like(s_sum, np.nan); np.divide(s_sum, es_sum[None, :], out=s_idx, where=es_sum[None, :] > 1e-12)

            if not np.isfinite(w_idx).any() or not np.isfinite(s_idx).any():
                continue
            wt = float(np.quantile(w_idx[np.isfinite(w_idx)], 0.20))
            st = float(np.quantile(s_idx[np.isfinite(s_idx)], 0.20))
            pt = float(np.quantile(n_mean[np.isfinite(n_mean)], 0.90))
            qual = np.isfinite(w_idx) & np.isfinite(s_idx) & np.isfinite(n_mean) & (w_idx <= wt) & (s_idx <= st) & (n_mean >= pt)

            for wi in range(W_n):
                starts = np.flatnonzero(qual[wi])
                if starts.size == 0:
                    continue
                chg = np.zeros(T_n + 1, dtype=np.int32)
                np.add.at(chg, starts, 1)
                np.add.at(chg, starts + window, -1)
                coinc[wi] += (np.cumsum(chg[:-1]) > 0).astype(np.int16)

        for wi in range(W_n):
            raw_m = coinc[wi] >= 3
            padded = np.pad(raw_m.astype(np.int8), (1, 1))
            tr = np.diff(padded)
            for s, e in zip(np.flatnonzero(tr == 1), np.flatnonzero(tr == -1)):
                if e - s >= 72:
                    events_out[yi, wi, s:e] = True
    return events_out


def profile_from_constraint(path: Path | None, default_turb: float, default_pump: float):
    turb = np.full(8760, default_turb, dtype=np.float32)
    pump = np.full(8760, default_pump, dtype=np.float32)
    smin = np.zeros(8760, dtype=np.float32)
    smax = np.ones(8760, dtype=np.float32)
    if path is None or not path.exists():
        return turb, pump, smin, smax
    frame = pd.read_csv(path)
    if 'DAY' in frame.columns:
        slices = [(int(d - 1) * 24, min(int(d) * 24, 8760)) for d in frame['DAY'].to_numpy()]
    else:
        slices = [(int(w - 1) * 168, min(int(w) * 168, 8760)) for w in frame['WEEK'].to_numpy()]
    for (st, en), row in zip(slices, frame.itertuples(index=False)):
        rd = row._asdict()
        if 'MAX_TURB' in rd and pd.notna(rd['MAX_TURB']):
            turb[st:en] = min(default_turb, float(rd['MAX_TURB']) * 1000.0)
        if 'MAX_PUMP' in rd and pd.notna(rd['MAX_PUMP']):
            pump[st:en] = min(default_pump, float(rd['MAX_PUMP']) * 1000.0)
        if 'MIN_RES' in rd and pd.notna(rd['MIN_RES']):
            smin[st:en] = float(rd['MIN_RES'])
        if 'MAX_RES' in rd and pd.notna(rd['MAX_RES']):
            smax[st:en] = float(rd['MAX_RES'])
    return turb, pump, smin, smax


def hourly_inflow(path: Path | None) -> np.ndarray:
    res = np.zeros((36, 8760), dtype=np.float32)
    if path is None or not path.exists():
        return res
    frame = pd.read_csv(path)
    if 'DAY' in frame.columns:
        slices = [(int(d - 1) * 24, min(int(d) * 24, 8760)) for d in frame['DAY'].to_numpy()]
    else:
        slices = [(int(w - 1) * 168, min(int(w) * 168, 8760)) for w in frame['WEEK'].to_numpy()]
    ws_cols = [f'WS{w:02d}' for w in range(1, 37)]
    mat = frame[ws_cols].to_numpy(dtype=np.float32)
    for row_idx, (st, en) in enumerate(slices):
        dur = en - st
        if dur > 0:
            vals = np.where(np.isnan(mat[row_idx]), 0.0, mat[row_idx]) / np.float32(dur)
            res[:, st:en] = vals[:, None]
    return res


def common_eva_params(common_df: pd.DataFrame, technology: str):
    cands = []
    for i in range(48, 75):
        fuel, sub = str(common_df.iloc[i, 2]), str(common_df.iloc[i, 3])
        label = fuel if sub == '-' else f'{fuel} {sub}'
        if label.lower() == technology.lower():
            cands.append(i)
        if technology.lower().startswith('hydrogen') and label.lower() == technology.lower().replace(' new', ''):
            cands.append(i)
    if not cands:
        raise ValueError('No Common Data availability mapping for ' + technology)
    i = cands[0]
    return float(common_df.iloc[i, 4]), float(common_df.iloc[i, 6])


def build_all_for_scope(zones: list[str], zone_to_country: dict[str, str], years: list[int], out_dir: Path | None = None):
    Z = len(zones); z_idx = {z: i for i, z in enumerate(zones)}
    countries_arr = np.array([zone_to_country[z] for z in zones], dtype='U4')

    gc_all = pd.read_csv(DASH / 'GenerationCapacities.csv')
    gc_all = gc_all[gc_all.data_version.eq('ERAA 2025 final') & gc_all.Market_Node.isin(zones) & gc_all['Target year'].isin(years)].copy()
    gc_mkt = gc_all[gc_all.Operational_Status.eq('Available on market')].copy()

    # 1. Parallel load Demand & VRE across (zone, year)
    vre_tasks = []
    wind_cap = np.zeros((len(years), Z), dtype=np.float64)
    solar_cap = np.zeros((len(years), Z), dtype=np.float64)
    for yi, y in enumerate(years):
        sub_y = gc_mkt[gc_mkt['Target year'].eq(y)]
        for zi, z in enumerate(zones):
            sub_z = sub_y[sub_y.Market_Node.eq(z)]
            vcaps = {}
            for _, r in sub_z.iterrows():
                tk = r['Technology'].strip()
                if tk in VRE_TECH_MAP:
                    stem, dom = VRE_TECH_MAP[tk]
                    val = float(r['Value'])
                    vcaps[(stem, dom)] = vcaps.get((stem, dom), 0.0) + val
                    if dom == 'wind': wind_cap[yi, zi] += val
                    else: solar_cap[yi, zi] += val
            vre_tasks.append((z, y, vcaps))

    demand_all = np.zeros((len(years), 36, 8760, Z), dtype=np.float32)
    wind_all = np.zeros_like(demand_all)
    solar_all = np.zeros_like(demand_all)
    y_lookup = {y: i for i, y in enumerate(years)}
    with ProcessPoolExecutor(max_workers=min(32, len(vre_tasks))) as ex:
        for z, y, dem, wnd, sol in ex.map(_load_zone_year_demand_vre, vre_tasks):
            yi, zi = y_lookup[y], z_idx[z]
            demand_all[yi, :, :, zi] = dem
            wind_all[yi, :, :, zi] = wnd
            solar_all[yi, :, :, zi] = sol
    vre_all = wind_all + solar_all

    # 2. H72 multi-country event masks
    events_all = compute_h72_events(demand_all, wind_all, solar_all, wind_cap, solar_cap, zones, zone_to_country)

    # 3. Parallel parse NTC workbooks
    ntc_by_year = {}
    with ProcessPoolExecutor(max_workers=len(years)) as ex:
        for y, int_ntc, ext_in, lims in ex.map(_parse_ntc_year, [(y, zones) for y in years]):
            ntc_by_year[y] = (int_ntc, ext_in, lims)

    # 4. Preload auxiliary tables
    for_raw = pd.read_csv(OTHER_RAW / 'Forced_outage_rate_extraction.csv')
    for_raw = for_raw[for_raw.MARKET_NODE.isin(zones) & for_raw.TARGET_YEAR.isin(years)].copy()
    maint_raw = pd.read_csv(DASH / 'Maintenance_profile.csv')
    maint_raw = maint_raw[maint_raw['Bidding Zone'].isin(zones)].copy()
    maint_raw['date_iso'] = pd.to_datetime(maint_raw['Date'], format='%d/%m/%Y').dt.strftime('%Y-%m-%d')

    hydro_info = pd.read_csv(DASH / 'Hydro additional information.csv')
    hydro_info = hydro_info[hydro_info.MARKET_NODE.isin(zones) & hydro_info.TARGET_YEAR.isin(years)].set_index(['MARKET_NODE', 'TARGET_YEAR', 'PEMMDB_PLANT_TYPE']).sort_index()
    res_levels = pd.read_csv(OTHER_RAW / 'Reservoir Levels.csv').set_index(['MARKET_NODE', 'TECHNOLOGY']).sort_index()

    bat_raw = pd.read_csv(DASH / 'Batteries additional information.csv')
    bat_raw = bat_raw[bat_raw.data_version.eq('ERAA 2025 final') & bat_raw.OP_STAT.eq('Available on market') & bat_raw.MARKET_NODE.isin(zones)]

    eva_all = pd.read_excel(EVA_XLSX, sheet_name='Cost Based')
    eva_all = eva_all[eva_all.Node.isin(zones) & eva_all.Year.isin(years)].copy()
    eva_all['mapped_class'] = eva_all.Technology.map(eva_class_of)

    common_df = pd.read_excel(COMMON_RAW / 'Common Data.xlsx', sheet_name='Common Data', header=None)
    price_df = pd.read_excel(DASH / 'Commodity Prices.xlsx', sheet_name='Commodity Prices')
    dsr_det = pd.read_csv(OTHER_RAW / 'Explicit DSR detailed.csv')
    etip_act = pd.read_excel(ETIP_RAW / 'Economic and technical investment parameters_Default.xlsx', sheet_name='Activation Limit')
    idsr_ratio_df = pd.read_csv(DEMAND_RAW / 'iDSR_ratio.csv')

    # Legacy V25 base-pool mapping on the 24 legacy zones (zero on newly added 22 zones)
    qtab_v25 = pd.read_csv(DS / '37_base_supply_boost_v25/application/eraa_resource_allocation.csv')
    luo_df = pd.read_csv(LUO_STATION)

    built_sample = {}
    thermal_splits = {}
    zone_weights = {}

    for yi, y in enumerate(years):
        cal = calendar_for_year(y)
        dates_str = cal.strftime('%Y-%m-%d').tolist()
        date_df = pd.DataFrame({'date_iso': dates_str, 'h': np.arange(8760)})

        # --- Thermal scheduled profiles before EVA ---
        th_cap = gc_mkt[gc_mkt['Target year'].eq(y) & gc_mkt.Technology_Simplified.eq('Thermal') & gc_mkt.Technology.isin(THERMAL_TECHS)].copy()
        for_y = for_raw[for_raw.TARGET_YEAR.eq(y)]
        # Weighted zone-tech FOR, fallback to target-year median, then overall median
        for_zt = {}
        for (bz, tk), grp in for_y.groupby(['MARKET_NODE', 'Technology']):
            for_zt[(bz, tk)] = float(np.average(grp['Weighted Average Forced Outage Rate'], weights=np.maximum(grp['MAX CAPACITY (MW)'], 1e-9)))
        for_med_y = for_y.groupby('Technology')['Weighted Average Forced Outage Rate'].median().to_dict()
        for_med_all = for_raw.groupby('Technology')['Weighted Average Forced Outage Rate'].median().to_dict()

        maint_y = maint_raw[maint_raw.date_iso.str.startswith(str(y))].groupby(['Bidding Zone', 'date_iso', 'Technology'], as_index=False)['Maintenance (GW)'].sum()

        existing_sched = {(z, tk): np.zeros(8760, dtype=np.float64) for z in zones for tk in THERMAL_TECHS}
        existing_nom = {(z, tk): 0.0 for z in zones for tk in THERMAL_TECHS}
        gas_cap_base = np.zeros((8760, Z), dtype=np.float64)
        other_cap_base = np.zeros((8760, Z), dtype=np.float64)
        bio_cap_base = np.zeros((8760, Z), dtype=np.float64)

        for _, r in th_cap.iterrows():
            z = r['Market_Node']; tk = r['Technology']; cap_mw = float(r['Value'])
            f_cls = THERMAL_TO_FOR[tk]
            fr = for_zt.get((z, f_cls), for_med_y.get(f_cls, for_med_all.get(f_cls, 0.08)))
            m_cls = THERMAL_TO_MAINT.get(tk)
            if m_cls is None:
                m_hr = np.zeros(8760, dtype=np.float32)
            else:
                rel = maint_y[(maint_y['Bidding Zone'] == z) & (maint_y['Technology'] == m_cls)][['date_iso', 'Maintenance (GW)']]
                m_hr = (date_df.merge(rel, on='date_iso', how='left')['Maintenance (GW)'].fillna(0.0).to_numpy(dtype=np.float32) * np.float32(1000.0))
            sched = np.maximum(np.float32(cap_mw) - m_hr, np.float32(0.0)).astype(np.float64) * (1.0 - fr)
            existing_sched[(z, tk)] += sched
            existing_nom[(z, tk)] += cap_mw
            zi = z_idx[z]
            if tk == 'Natural gas': gas_cap_base[:, zi] += sched
            else: other_cap_base[:, zi] += sched
            if tk == 'Biofuel': bio_cap_base[:, zi] += sched

        # Others RES & Inelastic natural gas
        gc_y = gc_all[gc_all['Target year'].eq(y)]
        statuses = gc_y.Operational_Status.fillna('')
        included = gc_y[statuses.eq('Available on market') | statuses.str.contains('Inelastic supply', case=False)]
        other_res = included[included.Technology_Simplified.eq('Others RES')]
        fixed_res = np.zeros(Z, dtype=np.float64); small_bio = np.zeros(Z, dtype=np.float64)
        for _, r in other_res.iterrows():
            zi = z_idx[r['Market_Node']]; val = float(r['Value']) * 0.85
            fixed_res[zi] += val
            if r['Technology'] == 'Small biomass': small_bio[zi] += val

        inelastic_gas = np.zeros(Z, dtype=np.float64)
        fgas = included[included.Technology.eq('Natural gas') & included.Operational_Status.str.contains('Inelastic', na=False)]
        for _, r in fgas.iterrows():
            zi = z_idx[r['Market_Node']]
            inelastic_gas[zi] += float(r['Value']) * 0.92
            gas_cap_base[:, zi] += float(r['Value']) * 0.92

        # V25 legacy base-pool subtraction (only nonzero on the 24 legacy zones, 0 on the 22 new zones)
        qt_y = qtab_v25[qtab_v25.target_year.eq(y) & qtab_v25.resource.eq('Central')].set_index('zone')
        q_v25 = qt_y.upgraded_q_MW_fuel.reindex(zones, fill_value=0.0).to_numpy(dtype=np.float64)
        base_v25 = 0.4 * 0.75 * q_v25
        from_small = np.minimum(base_v25, small_bio)
        from_bio = base_v25 - from_small
        assert (bio_cap_base.min(axis=0) + 1e-8 >= from_bio).all()
        other_cap_base -= from_bio[None, :]
        fixed_other_arr = np.broadcast_to(fixed_res - from_small + base_v25, (8760, Z)).copy()

        # --- EVA adjustments (weather-invariant) ---
        eva_y = eva_all[eva_all.Year.eq(y)]
        pr_y = price_df[price_df.Year.eq(y) & price_df.data_version.eq('ERAA 2025 final')]
        prices_map = {str(r.Fuel).strip(): float(r.Value) for r in pr_y.itertuples()}
        h2_price = prices_map['Hydrogen']
        h2_low = h2_price * 3.6 / 0.60 + 1.6
        h2_high = h2_price * 3.6 / 0.42 + 1.6

        h2_cap = np.zeros((8760, Z), dtype=np.float64)
        h2_cost_num = np.zeros((8760, Z), dtype=np.float64)
        gas_cap_final = gas_cap_base.copy()
        other_cap_final = other_cap_base.copy()
        asset_profiles, asset_zones, asset_techs = [], [], []

        for j, z in enumerate(zones):
            for tk in THERMAL_TECHS + ('Hydrogen',):
                if tk == 'Hydrogen':
                    nom = float(gc_mkt[gc_mkt['Target year'].eq(y) & gc_mkt.Market_Node.eq(z) & gc_mkt.Technology.eq('Hydrogen')].Value.sum())
                    rel_m = maint_y[(maint_y['Bidding Zone'] == z) & (maint_y['Technology'] == 'Hydrogen')][['date_iso', 'Maintenance (GW)']]
                    mt = date_df.merge(rel_m, on='date_iso', how='left')['Maintenance (GW)'].fillna(0.0).to_numpy(dtype=np.float64) * 1000.0
                    fr_h2 = for_zt.get((z, 'Hydrogen'), 0.05)
                    exist = np.maximum(nom - mt, 0.0) * (1.0 - fr_h2)
                else:
                    nom = existing_nom[(z, tk)]
                    exist = existing_sched[(z, tk)]

                ee = eva_y[eva_y.Node.eq(z) & eva_y.mapped_class.eq(tk)]
                neg = float(ee['Capacity Change'].clip(upper=0).sum())
                ret_frac = max(nom + neg, 0.0) / nom if nom > 0 else 0.0
                retained = exist * ret_frac
                if tk == 'Hydrogen':
                    h2_cap[:, j] += retained
                    h2_cost_num[:, j] += retained * h2_high
                else:
                    if tk == 'Natural gas': gas_cap_final[:, j] += retained - exist
                    else: other_cap_final[:, j] += retained - exist

                for _, erow in ee[ee['Capacity Change'] > 0].iterrows():
                    amt = float(erow['Capacity Change'])
                    d_for, m_days = common_eva_params(common_df, erow['Technology'])
                    avail = amt * (1.0 - d_for) * (1.0 - m_days / 365.0)
                    asset_profiles.append(np.full(8760, avail, dtype=np.float64))
                    asset_zones.append(j); asset_techs.append(tk)
                    if tk == 'Hydrogen':
                        h2_cap[:, j] += avail
                        h2_cost_num[:, j] += avail * (h2_low if 'CCGT' in erow['Technology'] else h2_high)
                    else:
                        if tk == 'Natural gas': gas_cap_final[:, j] += avail
                        else: other_cap_final[:, j] += avail

                if nom > 0 or neg < 0:
                    asset_profiles.append(retained.copy())
                    asset_zones.append(j); asset_techs.append(tk)

        h2_cost = np.divide(h2_cost_num, h2_cap, out=np.full_like(h2_cap, h2_high), where=h2_cap > 0)
        audit_th_avail = np.array(asset_profiles, dtype=np.float64).T
        audit_th_zone = np.array(asset_zones, dtype=int)
        audit_th_tech = np.array(asset_techs, dtype='U20')

        # --- Batteries & Explicit DSR ---
        bat_y = bat_raw[bat_raw.TARGET_YEAR.eq(y)].groupby('MARKET_NODE')[['MAX LOAD CAP (MW)', 'STORAGE CAPACITY (MWh)']].sum().reindex(zones, fill_value=0.0)
        bat_power = bat_y['MAX LOAD CAP (MW)'].to_numpy(dtype=np.float64)
        bat_energy = bat_y['STORAGE CAPACITY (MWh)'].to_numpy(dtype=np.float64)
        bat_dis = included[included.Technology.str.startswith('Battery')].groupby('Market_Node').Value.sum().reindex(zones, fill_value=0.0).to_numpy(dtype=np.float64)
        for z_b, rows_b in eva_y[eva_y.mapped_class.eq('Battery')].groupby('Node'):
            jb = z_idx[z_b]; chg_b = float(rows_b['Capacity Change'].sum())
            bat_power[jb] += chg_b; bat_dis[jb] += chg_b; bat_energy[jb] += 6.0 * chg_b

        dsr_y = dsr_det[dsr_det.TARGET_YEAR.eq(y)].sort_values(['MARKET_NODE', 'DA activation price (EUR/MWh)'])
        ev_dsr = eva_y[eva_y.mapped_class.eq('DSR')].groupby('Node')['Capacity Change'].sum()
        base_dsr = gc_mkt[gc_mkt['Target year'].eq(y) & gc_mkt.Technology.eq('DSR')].groupby('Market_Node').Value.sum()
        ycol = next(c for c in etip_act.columns if str(c).strip() == str(y))
        def_h = float(etip_act[etip_act['PEMMDB Technology'].eq('DSR')][ycol].median())
        dsr_z, dsr_c, dsr_h = [], [], []
        for j, z in enumerate(zones):
            ff = dsr_y[dsr_y.MARKET_NODE.eq(z) & dsr_y['MAX CAP (MW)'].gt(0)]
            orig_d = float(ff['MAX CAP (MW)'].sum())
            targ_d = max(float(base_dsr.get(z, 0.0)) + float(ev_dsr.get(z, 0.0)), 0.0)
            if orig_d > 0 and targ_d > 0:
                fac = targ_d / orig_d
                for _, dr in ff.iterrows():
                    dsr_z.append(j); dsr_c.append(float(dr['MAX CAP (MW)']) * fac)
                    dsr_h.append(min(float(dr['Max hours dispatched per day [h]']), 24.0))
            elif targ_d > 0:
                dsr_z.append(j); dsr_c.append(targ_d); dsr_h.append(def_h)

        # --- Hydro assets (RoR + explicit storage hydro rows) ---
        hy_cap = gc_mkt[gc_mkt['Target year'].eq(y) & gc_mkt.Technology_Simplified.eq('Hydro')].groupby(['Market_Node', 'Technology'], as_index=False)['Value'].sum()
        ror_yw = np.zeros((36, 8760, Z), dtype=np.float32)
        h_inflow_list, h_gcap_list, h_pcap_list, h_min_list, h_max_list, h_z_list, h_init_list, h_term_list, h_cap_list = [], [], [], [], [], [], [], [], []
        for _, hr in hy_cap.iterrows():
            z = hr['Market_Node']; tk = hr['Technology']; name_mw = float(hr['Value'])
            if tk not in HYDRO_CODE_TO_TECH.values():
                continue
            code = next(k for k, v in HYDRO_CODE_TO_TECH.items() if v == tk)
            zi = z_idx[z]
            irow = None
            if (z, y, tk) in hydro_info.index:
                cand = hydro_info.loc[(z, y, tk)]
                irow = cand.iloc[0] if isinstance(cand, pd.DataFrame) else cand
            pump_mw = float(irow['MAX PUMPING CAP (MW)']) if irow is not None and pd.notna(irow['MAX PUMPING CAP (MW)']) else 0.0
            rep_twh = float(irow['Storage Capacity [TWh]']) if irow is not None and pd.notna(irow['Storage Capacity [TWh]']) else 0.0
            c_path = RES_RAW / f'Hydro Constraints_250716/{z}_Hydro_Constraints_{code}_{y}.csv'
            i_path = RES_RAW / f'Hydro Inflows_250704/{z}_Hydro_Inflows_{code}_{y}.csv'
            turb_p, pump_p, min_f, max_f = profile_from_constraint(c_path if c_path.exists() else None, name_mw, pump_mw)
            inf_36 = hourly_inflow(i_path if i_path.exists() else None)
            if tk == 'Run of river':
                ror_yw[:, :, zi] += np.minimum(inf_36, turb_p[None, :])
            else:
                st_mwh = rep_twh * 1_000_000.0
                if st_mwh <= 0.0 and name_mw > 0.0:
                    st_mwh = name_mw * 6.0
                lrow = None
                if (z, tk) in res_levels.index:
                    cand_l = res_levels.loc[(z, tk)]
                    lrow = cand_l.iloc[0] if isinstance(cand_l, pd.DataFrame) else cand_l
                st_f = float(lrow['RESERVOIR_LEVEL_START']) if lrow is not None else 0.5
                en_f = float(lrow['RESERVOIR_LEVEL_END']) if lrow is not None else st_f
                h_inflow_list.append(inf_36)
                h_gcap_list.append(turb_p.astype(np.float64))
                h_pcap_list.append(pump_p.astype(np.float64))
                h_min_list.append((min_f * st_mwh).astype(np.float64))
                h_max_list.append((max_f * st_mwh).astype(np.float64))
                h_z_list.append(zi)
                h_init_list.append(st_f * st_mwh)
                h_term_list.append(en_f * st_mwh)
                h_cap_list.append(st_mwh)

        # --- NTC edges & limits ---
        int_ntc, ext_in, lims_y = ntc_by_year[y]
        edge = np.argwhere(int_ntc.max(axis=0) > 0)
        edge_from = edge[:, 0]; edge_to = edge[:, 1]
        edge_cap = int_ntc[:, edge_from, edge_to].astype(np.float64)

        # --- Preload BTM & iDSR raw files across all 36 weathers for this year ---
        ws_cols = [f'WS{w:02d}' for w in range(1, 37)]
        btm_pv_yw = np.zeros((36, 8760, Z), dtype=np.float64)
        btm_bat_yw = np.zeros((36, 8760, Z), dtype=np.float64)
        for j, z in enumerate(zones):
            for kind, folder, dest in [('PV', 'PV', btm_pv_yw), ('Batteries', 'Batteries', btm_bat_yw)]:
                bp = DEMAND_RAW / f'Behind the meter PV-Battery system additions/{folder}/{z}_{kind}_{y}_National Trends.csv'
                if bp.exists():
                    dest[:, :, j] = pd.read_csv(bp, usecols=ws_cols).to_numpy(dtype=np.float64).T

        # iDSR
        ratio_y = idsr_ratio_df[idsr_ratio_df.TARGET_YEAR.eq(y)].set_index('MARKET_NODE')
        idsr_raw_profiles = []
        for j, z in enumerate(zones):
            off = 0 if z in UTC_ZERO_ZONES else (2 if z in UTC_TWO_ZONES else 1)
            h_arr = np.arange(8760); loc = (h_arr - off) % 8760; day = loc // 24; hr = loc % 24
            for kind, col in [('EV', 'Ratio of price-sensitive consumer - Evs'), ('HP', 'Ratio of price-sensitive consumer - Heat Pumps')]:
                r_val = float(ratio_y.loc[z, col])
                if r_val <= 0:
                    continue
                ip = DEMAND_RAW / f'Detailed demand/{z}_Demand_{kind}part_{y}_National Trends.csv'
                prof_all = pd.read_csv(ip, usecols=ws_cols).to_numpy(dtype=np.float64).T * r_val
                if kind == 'HP':
                    win = ((loc - 5) % 8760 // 6).astype(int)
                else:
                    oday = np.where(hr < 7, (day - 1) % 365, day)
                    slot = np.where((hr >= 7) & (hr < 13), 0, np.where((hr >= 13) & (hr < 19), 1, 2))
                    win = (oday * 3 + slot).astype(int)
                idsr_raw_profiles.append((j, kind, prof_all, win))

        # --- Thermal split & dispatch costs (exact prepare37 logic + Shale oil) ---
        cap_split = np.zeros((8760, Z, len(SPLIT_TECHS)), dtype=np.float64)
        gas_chk = np.zeros((8760, Z), dtype=np.float64)
        for k, (zi_t, tk_t) in enumerate(zip(audit_th_zone, audit_th_tech)):
            if tk_t == 'Hydrogen': continue
            if tk_t == 'Natural gas': gas_chk[:, zi_t] += audit_th_avail[:, k]
            else: cap_split[:, zi_t, SPLIT_TECHS.index(str(tk_t))] += audit_th_avail[:, k]
        for z_i in range(Z):
            gas_chk[:, z_i] += inelastic_gas[z_i]
            resid = other_cap_final[:, z_i] - cap_split[:, z_i, :].sum(axis=1)
            if abs(resid).max() > 1e-7:
                cap_split[:, z_i, SPLIT_TECHS.index('Biofuel')] += resid
        assert abs(gas_chk - gas_cap_final).max() <= 1e-6 and abs(cap_split.sum(axis=2) - other_cap_final).max() <= 1e-6
        cap_split = np.maximum(cap_split, 0.0)

        carbon = prices_map['CO2 price']
        th_cols, th_costs, th_zs, th_names, th_effs, th_efs = [], [], [], [], [], []
        for z_i, z_name in enumerate(zones):
            ctry = str(countries_arr[z_i])
            grp = 1 if ctry in ('BG', 'CZ') else 3 if ctry in ('SI', 'RO', 'HU') else 4 if ctry == 'GR' else 2
            lig_p = next(v for k, v in prices_map.items() if k.startswith('Lignite G' + str(grp)))
            for k_t, t_name in enumerate(SPLIT_TECHS):
                if cap_split[:, z_i, k_t].max() < 1e-8:
                    continue
                fuel_p = lig_p if t_name == 'Lignite' else prices_map.get(t_name, 0.0)
                mc = fuel_p * 3.6 / ETA_SPLIT[t_name] + EF_SPLIT[t_name] / ETA_SPLIT[t_name] * carbon + VOM_SPLIT[t_name]
                th_cols.append(cap_split[:, z_i, k_t])
                th_costs.append(mc); th_zs.append(z_i); th_names.append(t_name)
                th_effs.append(ETA_SPLIT[t_name]); th_efs.append(EF_SPLIT[t_name])

        thermal_splits[y] = dict(
            zones=np.array(zones),
            thermal_cap=np.array(th_cols, dtype=np.float64).T,
            thermal_zone=np.array(th_zs, dtype=int),
            thermal_technology=np.array(th_names, dtype='U20'),
            thermal_efficiency=np.array(th_effs, dtype=np.float64),
            thermal_combustion_ef=np.array(th_efs, dtype=np.float64),
            thermal_cost=np.array(th_costs, dtype=np.float64),
            gas_efficiency=np.full(Z, 0.50, dtype=np.float64),
            gas_cost=np.full(Z, (prices_map['Gas'] * 3.6 + 0.20196 * carbon) / 0.50 + 1.6, dtype=np.float64),
        )

        # Zone demand-share weights within each country (with UKNI/UK00 exact V36 split)
        gross_mean = demand_all[yi].mean(axis=(0, 1), dtype=np.float64)
        wts = np.zeros(Z, dtype=np.float64)
        for ctry in np.unique(countries_arr):
            ix = countries_arr == ctry
            wts[ix] = gross_mean[ix] / gross_mean[ix].sum()
        if 'UK00' in z_idx and 'UKNI' in z_idx:
            u = pd.read_csv(V36 / 'inputs/uk_resource_v36.csv')
            u = u[u['case'].eq('primary_mean_2021_2022') & u.scenario.eq('Central')].iloc[0]
            wts[z_idx['UKNI']] = u.UKNI_MW / u.MW_fuel_mean
            wts[z_idx['UK00']] = u.UK00_MW / u.MW_fuel_mean
        zone_weights[y] = dict(zones=np.array(zones), countries=countries_arr, weights=wts, mean_gross_demand_MW=gross_mean)

        # Assemble per-weather dictionaries
        ts_ns = cal.astype('int64').to_numpy()
        h_gcap_arr = np.array(h_gcap_list, dtype=np.float64).T
        h_pcap_arr = np.array(h_pcap_list, dtype=np.float64).T
        h_min_arr = np.array(h_min_list, dtype=np.float64).T
        h_max_arr = np.array(h_max_list, dtype=np.float64).T
        h_z_arr = np.array(h_z_list, dtype=int)
        h_init_arr = np.array(h_init_list, dtype=np.float64)
        h_term_arr = np.array(h_term_list, dtype=np.float64)
        h_cap_arr = np.array(h_cap_list, dtype=np.float64)

        weathers_to_build = [13] if out_dir is None else WEATHERS
        for w in weathers_to_build:
            wi = w - 1
            g_split = 'train' if w in TRAIN_WEATHERS else 'holdout'
            x_luo = luo_df.observed_biogas_m3_customer_h.to_numpy()[slice(0, 240) if g_split == 'train' else slice(240, 480)]
            phase = np.array([int(hashlib.sha256(str(z).encode()).hexdigest()[:8], 16) % len(x_luo) for z in zones])
            idx_luo = (np.arange(8760)[:, None] + phase) % len(x_luo)
            raw_luo = x_luo[idx_luo]
            q_hr = raw_luo / raw_luo.mean(axis=0) * q_v25[None, :]

            gross_d = demand_all[yi, wi].astype(np.float64)
            net_d = gross_d - btm_pv_yw[wi] - btm_bat_yw[wi]
            # Clip any tiny negative net demand (<0 MW from out-of-market rooftop PV exceeding small zone load) into supply-side fixed_other
            neg_d = np.minimum(net_d, 0.0)
            net_d_clipped = net_d - neg_d   # >= 0 everywhere
            fixed_other_w = fixed_other_arr - neg_d

            # iDSR for weather w
            ib_l, iu_l, iw_l, iz_l, it_l = [], [], [], [], []
            for j_i, kind_i, prof_all_i, win_i in idsr_raw_profiles:
                pw = prof_all_i[wi]
                if pw.max() <= 0:
                    continue
                up = np.zeros(8760, dtype=np.float64)
                for wid in np.unique(win_i):
                    up[win_i == wid] = pw[win_i == wid].max()
                ib_l.append(pw); iu_l.append(up); iw_l.append(win_i); iz_l.append(j_i); it_l.append(kind_i)

            h_inf_w = np.array([inf[wi] for inf in h_inflow_list], dtype=np.float64).T

            d_w = dict(
                demand=net_d_clipped,
                gross_demand=gross_d,
                btm_pv=btm_pv_yw[wi],
                btm_battery_signed=btm_bat_yw[wi],
                vre=vre_all[yi, wi].astype(np.float64),
                ror=ror_yw[wi].astype(np.float64),
                gas_cap=gas_cap_final,
                other_thermal_cap=other_cap_final,
                fixed_other=fixed_other_w,
                q=q_v25,
                base=base_v25,
                q_hourly=q_hr,
                zones=np.array(zones),
                countries=countries_arr,
                hydro_inflow=h_inf_w,
                hydro_gen_cap=h_gcap_arr,
                hydro_pump_cap=h_pcap_arr,
                hydro_min=h_min_arr,
                hydro_max=h_max_arr,
                hydro_zone=h_z_arr,
                hydro_initial=h_init_arr,
                hydro_terminal=h_term_arr,
                hydro_capacity=h_cap_arr,
                battery_power=bat_power,
                battery_energy=bat_energy,
                battery_discharge_power=bat_dis,
                edge_from=edge_from,
                edge_to=edge_to,
                edge_cap=edge_cap,
                external_cap=ext_in.astype(np.float64),
                net_import_cap=lims_y['net_import_cap'],
                net_export_cap=lims_y['net_export_cap'],
                gross_import_cap=lims_y['gross_import_cap'],
                gross_export_cap=lims_y['gross_export_cap'],
                dsr_zone=np.array(dsr_z, dtype=int),
                dsr_cap=np.array(dsr_c, dtype=np.float64),
                dsr_hours=np.array(dsr_h, dtype=np.float64),
                idsr_baseline=np.array(ib_l, dtype=np.float64).T if ib_l else np.empty((8760, 0)),
                idsr_upper=np.array(iu_l, dtype=np.float64).T if iu_l else np.empty((8760, 0)),
                idsr_window=np.array(iw_l, dtype=int).T if iw_l else np.empty((8760, 0), dtype=int),
                idsr_zone=np.array(iz_l, dtype=int),
                idsr_type=np.array(it_l, dtype='U2'),
                hydrogen_cap=h2_cap,
                hydrogen_cost_eur_per_MWh=h2_cost,
                event=events_all[yi, wi],
                year=np.array(y),
                weather=np.array(w),
                gas_split=np.array(g_split),
                timestamp_ns=ts_ns,
                compression_kappa=np.array(0.03),
                eta_bio=np.array(0.40),
                beta=np.array(0.75),
                battery_eta=np.array(np.sqrt(0.90)),
                pump_eta=np.array(0.80),
            )
            if out_dir is None:
                built_sample[(y, w)] = d_w
            else:
                save_arrays(out_dir / f'{y}_WS{w:02d}.npz', d_w, overwrite=True)

        if out_dir is not None:
            save_arrays(out_dir / f'thermal_split_{y}.npz', thermal_splits[y], overwrite=True)
            save_arrays(out_dir / f'resource_zone_weights_{y}.npz', zone_weights[y], overwrite=True)
            print(f'[V39 inputs] Saved year {y}: 36 weather NPZs + thermal_split + zone_weights (Z={Z})', flush=True)

    return built_sample, thermal_splits, zone_weights


def verify_against_v37():
    v2_zones_df = pd.read_csv(DS / '13_central_adequacy_v2/01_inputs_compact/active_eraa24_zone_order_v2.csv')
    z24 = v2_zones_df.bidding_zone.tolist()
    z2c_24 = dict(zip(v2_zones_df.bidding_zone, v2_zones_df.country_code))
    sample, th_sp, zw = build_all_for_scope(z24, z2c_24, [2028, 2035], out_dir=None)

    report = {}
    for y in [2028, 2035]:
        ref_in = arrays(V37 / f'inputs/system/{y}_WS13.npz' if y != 2035 else DS / '44_followup_corrected_system_v32/stage_b/inputs/2035_WS13.npz')
        ref_th = arrays(V37 / f'inputs/system/thermal_split_{y}.npz' if y != 2035 else V36 / 'inputs/thermal_split_2035.npz')
        new_in = sample[(y, 13)]
        new_th = th_sp[y]
        diffs = {}
        for k in ['demand', 'vre', 'ror', 'gas_cap', 'other_thermal_cap', 'fixed_other', 'hydrogen_cap',
                  'hydro_inflow', 'hydro_gen_cap', 'hydro_pump_cap', 'battery_power', 'battery_energy',
                  'edge_cap', 'external_cap', 'net_import_cap', 'net_export_cap', 'dsr_cap', 'idsr_baseline']:
            diffs[k] = float(np.abs(np.asarray(new_in[k], float) - np.asarray(ref_in[k], float)).max())
        diffs['event_mismatch_hours'] = int((new_in['event'] != ref_in['event']).sum())
        diffs['thermal_cap'] = float(np.abs(new_th['thermal_cap'] - ref_th['thermal_cap']).max())
        diffs['thermal_cost'] = float(np.abs(new_th['thermal_cost'] - ref_th['thermal_cost']).max())
        diffs['gas_cost'] = float(np.abs(new_th['gas_cost'] - ref_th['gas_cost']).max())
        report[str(y)] = diffs
        print(f'[Verify 24-zone vs V37 {y} WS13] max diff:', max(v for k, v in diffs.items() if k != 'event_mismatch_hours'), 'event_mismatch:', diffs['event_mismatch_hours'], diffs, flush=True)
    passed = all(
        max(v for k, v in r.items() if k != 'event_mismatch_hours') < 5e-2 and r['event_mismatch_hours'] == 0
        for r in report.values()
    )
    dump(HERE / 'qa/reproduce_v37_24zone_check.json', dict(passed=passed, utc=now(), report=report))
    if not passed:
        raise RuntimeError('24-zone V37 reproduction check failed: ' + json.dumps(report))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--verify-only', action='store_true')
    ap.add_argument('--skip-verify', action='store_true')
    args = ap.parse_args()

    if not args.skip_verify:
        verify_against_v37()
    if args.verify_only:
        return

    out_dir = HERE / 'inputs/system'
    out_dir.mkdir(parents=True, exist_ok=True)
    build_all_for_scope(ZONES, ZONE_TO_COUNTRY, YEARS, out_dir=out_dir)
    dump(HERE / 'qa/inputs_v39_46zone_manifest.json', dict(
        passed=True, utc=now(), countries=len(COUNTRIES), zones=len(ZONES), years=YEARS, weathers=len(WEATHERS),
        sample_2035_WS13_sha256=sha(out_dir / '2035_WS13.npz'),
        thermal_2035_sha256=sha(out_dir / 'thermal_split_2035.npz'),
    ))


if __name__ == '__main__':
    main()
