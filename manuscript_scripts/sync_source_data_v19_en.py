"""Synchronize V39 Pan-European LP outputs and 46-zone ERAA 2025 diagnostics into manuscript/revision_v19_en/source_data/."""
from __future__ import annotations
from pathlib import Path
import sys, json, hashlib, shutil
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
V39 = ROOT / 'dataset_one/53_pan_europe_biomethane_v39'
V18 = Path(__file__).resolve().parents[1]
SD = V18 / 'source_data'
sys.path.insert(0, str(V39 / 'scripts'))

from common39 import DASH, EVA_XLSX, ZONES, COUNTRIES, YEARS, WEATHERS, LEGACY15_COUNTRIES, COUNTRY_ZONES
import inputs39


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build_capacities(zlist: list[str]) -> pd.DataFrame:
    gc = pd.read_csv(DASH / 'GenerationCapacities.csv')
    gc = gc[gc.data_version.eq('ERAA 2025 final') & gc.Market_Node.isin(zlist) & gc['Target year'].isin(YEARS)].copy()
    st = gc.Operational_Status.fillna('')
    mkt = gc[st.eq('Available on market')].copy()
    inc = gc[st.eq('Available on market') | st.str.contains('Inelastic supply', case=False)].copy()

    rows = {k: [] for k in ['Batteries', 'Coal and lignite', 'Gas', 'Hydrogen turbines', 'Hydropower', 'Nuclear', 'Solar', 'Wind']}
    for y in YEARS:
        my = mkt[mkt['Target year'].eq(y)]
        iy = inc[inc['Target year'].eq(y)]
        rows['Batteries'].append(float(my[my.Technology.eq('Battery utility scale')]['Value'].sum()) / 1000.0)
        rows['Coal and lignite'].append(float(my[my.Technology.isin(['Hard coal', 'Lignite'])]['Value'].sum()) / 1000.0)
        rows['Gas'].append(float(iy[iy.Technology.eq('Natural gas')]['Value'].sum()) / 1000.0)
        rows['Hydrogen turbines'].append(float(my[my.Technology.eq('Hydrogen')]['Value'].sum()) / 1000.0)
        rows['Hydropower'].append(float(my[my.Technology_Simplified.eq('Hydro')]['Value'].sum()) / 1000.0)
        rows['Nuclear'].append(float(my[my.Technology.eq('Nuclear')]['Value'].sum()) / 1000.0)
        rows['Solar'].append(float(my[my.Technology_Simplified.eq('Solar')]['Value'].sum()) / 1000.0)
        rows['Wind'].append(float(my[my.Technology_Simplified.eq('Wind')]['Value'].sum()) / 1000.0)

    df = pd.DataFrame(rows, index=YEARS).T.round(3)
    df.index.name = 'technology'
    df.columns = [str(y) for y in YEARS]
    return df


def main():
    SD.mkdir(parents=True, exist_ok=True)
    # 1. Verify 24-zone capacity reproduction against v17_en
    z24 = [z for c in LEGACY15_COUNTRIES for z in COUNTRY_ZONES[c]]
    c24 = build_capacities(z24)
    ref24 = pd.read_csv(ROOT / 'manuscript/revision_v17_en/source_data/eraa_capacities_24zones.csv').set_index('technology')
    diff24 = float((c24.loc[ref24.index] - ref24).abs().max().max())
    assert diff24 <= 0.002, f'24-zone capacity check failed: max diff = {diff24}'

    c46 = build_capacities(ZONES)
    c46.to_csv(SD / 'eraa_capacities_46zones.csv')

    # 2. Copy all V39 report CSVs + resource inputs
    rep_dir = V39 / 'report'
    for p in sorted(rep_dir.glob('*.csv')):
        shutil.copy2(p, SD / p.name)
    shutil.copy2(V39 / 'inputs/resource_v39_pan_europe.csv', SD / 'resource_v39_pan_europe.csv')
    shutil.copy2(V39 / 'inputs/observed_biogas_and_gas_2023_eu30.csv', SD / 'observed_biogas_and_gas_2023_eu30.csv')
    shutil.copy2(V39 / 'inputs/feedstock_lca_parameters_v39.json', SD / 'feedstock_lca_parameters_v39.json')
    qa_mono = V39 / 'qa/monolithic_vs_monthly_anchor_qa.json'
    if qa_mono.is_file():
        shutil.copy2(qa_mono, SD / 'monolithic_vs_monthly_anchor_qa.json')

    # 3. Build 46-zone counterfactual fossil-share & curtailment-rate table + month-by-hour curtailment matrix from core_*.json!
    cf_rows = []
    mh_rows = []
    for y in YEARS:
        curt_mh_sum = np.zeros((12, 24), dtype=np.float64)
        for w in WEATHERS:
            j = json.loads((V39 / f'results/core_{y}_WS{w:02d}.json').read_text())
            r0 = j['r0']
            cf_rows.append(dict(
                year=y, weather=w,
                demand_TWh=float(r0['demand_TWh']),
                vre_TWh=float(r0['vre_TWh']),
                curtail_TWh=float(r0['curtailment_TWh_e']),
                fossil_TWh=float(r0['fossil_TWh_e']),
                curtail_rate=float(r0['curtail_rate']),
                fossil_share=float(r0['fossil_share']),
                EENS_MWh=float(r0['EENS_MWh']),
            ))
            curt_mh_sum += np.asarray(r0['curtail_mh_gw_12x24'], dtype=np.float64)
        curt_mh_mean = curt_mh_sum / len(WEATHERS)
        for m_i in range(12):
            for h_i in range(24):
                mh_rows.append(dict(year=y, month=m_i, hour=h_i, curtail_GW=float(curt_mh_mean[m_i, h_i])))

    pd.DataFrame(cf_rows).to_csv(SD / 'counterfactual_46zones.csv', index=False)
    pd.DataFrame(mh_rows).to_csv(SD / 'month_hour_46zones.csv', index=False)

    # 4. Build 30x30 Cross-Border Fossil Displacement Spillover Matrix in 2035 from ctry_2035_*.json
    sp_accum = {c_inj: {c_dst: [] for c_dst in COUNTRIES} for c_inj in COUNTRIES}
    for p in sorted((V39 / 'results').glob('ctry_2035_*.json')):
        j = json.loads(p.read_text())
        for rec in j['u1_records']:
            if rec.get('family') == 'country' and 'country_fossil_displaced_MWh' in rec:
                cinj = rec['country']
                cmap = rec['country_fossil_displaced_MWh']
                for cdst in COUNTRIES:
                    sp_accum[cinj][cdst].append(float(cmap.get(cdst, 0.0)))
    sp_rows = []
    for cinj in COUNTRIES:
        row_d = {'injecting_country': cinj}
        for cdst in COUNTRIES:
            vals = sp_accum[cinj][cdst]
            row_d[cdst] = float(np.mean(vals)) if vals else 0.0
        sp_rows.append(row_d)
    pd.DataFrame(sp_rows).to_csv(SD / 'spillover_30x30_2035.csv', index=False)

    # 5. Write SHA-256 source_manifest.json
    manifest = {}
    for p in sorted(SD.rglob('*')):
        if p.is_file() and p.name != 'source_manifest.json':
            rel = str(p.relative_to(SD))
            manifest[rel] = {'sha256': sha256(p), 'bytes': p.stat().st_size}
    (SD / 'source_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    print(f'Synchronized {len(manifest)} source_data files into {SD} (24-zone capacity diff = {diff24:.5f} GW)')


if __name__ == '__main__':
    main()
