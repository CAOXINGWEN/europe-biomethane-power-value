"""Build 30-country multi-feedstock pan-European biomethane supply, observed biogas fleet, gas-sink capacity, and RED II/III LCA inventory.

Primary data sources:
1. JRC ENSPRESO - BIOMASS (ENSPRESO_BIOMASS.xlsx, ENER - NUTS0 EnergyCom & COST - NUTS0 EnergyCom):
   - MINBIOGAS1: Collectable solid & liquid livestock manure (raw biogas potential, PJ_LHV)
   - MINBIOAGRW1: Collectable agricultural crop & pruning residues (primary biomass LHV, PJ_LHV)
   - MINBIOMUN1 + MINBIOSLU1: Municipal waste (50% biodegradable organic fraction) + sewage sludge (primary LHV, PJ_LHV)
   - MINBIOFRSR1a + MINBIOWOOW1 + MINBIOWOOW1a: Landscape-care & secondary wood residues for thermal-gasification bio-SNG sensitivity
2. Eurostat official energy balances (2023):
   - nrg_bal_peh (R5300 GEP): Observed gross electricity generation from biogases -> fuel equivalent at eta_e = 0.40
   - nrg_bal_c (R5300 PPRD, TI_EHG_E; G3000 IC_CAL): Observed total biogas primary production & natural gas inland consumption
3. UK DESNZ DUKES 6.4 (2026 release, 2023 values) & Swiss SFOE Renewable Energy Statistics (2023) for non-Eurostat GB/CH series.
4. Legacy bottom-up source-separated food-waste series (V37 resource_v37_country_year.csv + Eurostat env_wasmun/demo_pjan/proj_23np for the 15 new countries) retained as an explicit nested waste sub-benchmark.
"""
from pathlib import Path
import sys, json
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from common39 import (HERE, ROOT, DS, V36, V37, COUNTRIES, COUNTRY_NAMES, EU27_COUNTRIES, EU28_COUNTRIES,
                      LEGACY15_COUNTRIES, YEARS, now, sha, dump)

RAW = HERE / 'inputs/raw'
V37_RAW = V37 / 'inputs/raw'

# Frozen V37 anaerobic-digestion parasitic, pretreatment, upgrading, and grid/plant delivery retention chain:
# digester net energy retention (0.85) * pretreatment (0.995) * upgrading methane recovery (0.98) * delivery (0.96) = 0.7956816
UPGRADE_CHAIN = 0.85 * 0.995 * 0.98 * 0.96

# Biochemical conversion from primary dry-matter biomass LHV to raw biogas LHV before UPGRADE_CHAIN
# (DEA Renewable Fuels Technology Catalogue & JRC EUR 29752 EN):
AD_YIELD_AGRI = 0.55        # cereal straw, maize stover, agricultural residues -> raw biogas LHV
AD_YIELD_BIOWASTE = 0.60    # biodegradable municipal waste & sewage sludge -> raw biogas LHV
MUN_ORGANIC_SHARE = 0.50    # biodegradable organic share of municipal renewable waste suitable for AD
SNG_YIELD_WOODY = 0.65 * 0.96  # thermal gasification + methanation (DEA Bio-SNG 65% LHV) * 96% grid delivery

# Feedstock-specific upstream non-combustion GHG intensities (t CO2e / MWh_CH4,LHV, GWP100)
# Derived from EU RED II/III Annex VI (Directive (EU) 2018/2001 & 2023/2413) closed-digestate biomethane pathways
# (1 g CO2e/MJ = 0.0036 t CO2e/MWh; fugitive CH4 slip at digester/upgrading is accounted separately via leakage lambda!):
# Note:Upstream terms cancel identically in (Gas-grid injection minus On-site power), while governing absolute full-LCA net emissions.
FEEDSTOCK_LCA = {
    'manure': {
        'label': 'Livestock manure (AD)',
        'enspreso_codes': ['MINBIOGAS1'],
        'upstream_cultivation_collection_t_per_MWh': 0.012,     # ~3.3 gCO2e/MJ transport & handling
        'avoided_raw_manure_credit_t_per_MWh': -0.162,          # RED II/III -45 gCO2e/MJ (-0.162 t/MWh) avoided open-lagoon CH4/N2O bonus
        'net_upstream_ex_leakage_t_per_MWh': -0.150,
        'red_reference': 'RED II/III Annex VI Part B, wet manure closed digestate (-45 gCO2e/MJ esca credit)',
    },
    'agri_residues': {
        'label': 'Agricultural residues & straw (AD)',
        'enspreso_codes': ['MINBIOAGRW1'],
        'upstream_cultivation_collection_t_per_MWh': 0.022,     # ~6.1 gCO2e/MJ baling, transport & steam/mechanical pretreatment
        'avoided_raw_manure_credit_t_per_MWh': 0.0,
        'net_upstream_ex_leakage_t_per_MWh': 0.022,
        'red_reference': 'RED II/III Annex VI & JRC EUR 29937 EN cereal-straw biomethane collection/pretreatment',
    },
    'biowaste_sludge': {
        'label': 'Municipal biowaste & sewage sludge (AD)',
        'enspreso_codes': ['MINBIOMUN1', 'MINBIOSLU1'],
        'upstream_cultivation_collection_t_per_MWh': 0.014,     # ~3.9 gCO2e/MJ separate collection & pre-sorting (waste = zero upstream burden at point of generation)
        'avoided_raw_manure_credit_t_per_MWh': 0.0,
        'net_upstream_ex_leakage_t_per_MWh': 0.014,
        'red_reference': 'RED II/III Annex VI biowaste closed digestate (zero upstream waste allocation before collection)',
    },
    'woody_biosng': {
        'label': 'Woody & landscape residues (Bio-SNG gasification)',
        'enspreso_codes': ['MINBIOFRSR1a', 'MINBIOWOOW1', 'MINBIOWOOW1a'],
        'upstream_cultivation_collection_t_per_MWh': 0.026,     # ~7.2 gCO2e/MJ chipping, drying & logistics
        'avoided_raw_manure_credit_t_per_MWh': 0.0,
        'net_upstream_ex_leakage_t_per_MWh': 0.026,
        'red_reference': 'JRC Alternative Fuels / DEA 2024 catalytic methanation of wood residues',
    },
}


def jsonstat(path, dims):
    j = json.loads(Path(path).read_text())
    ids = j['id']; size = j['size']
    idx = {d: j['dimension'][d]['category']['index'] for d in ids}
    inv = {d: {i: c for c, i in idx[d].items()} for d in ids}
    out = {}
    for k, v in j['value'].items():
        k = int(k); pos = []
        for s in reversed(size):
            pos.append(k % s); k //= s
        pos = pos[::-1]
        key = {d: inv[d][p] for d, p in zip(ids, pos)}
        out[tuple(key[d] for d in dims)] = float(v)
    return out


def estat_code(c):
    if c == 'GR': return 'EL'
    if c == 'GB': return 'UK'
    return c


def load_enspreso():
    ens_path = RAW / 'jrc_enspreso/ENSPRESO_BIOMASS.xlsx'
    e0 = pd.read_excel(ens_path, sheet_name='ENER - NUTS0 EnergyCom')
    c0 = pd.read_excel(ens_path, sheet_name='COST - NUTS0 EnergyCom')

    scen_map = {'Low': 'ENS_Low', 'Central': 'ENS_Med', 'High': 'ENS_High'}
    needed_comms = ['MINBIOGAS1', 'MINBIOAGRW1', 'MINBIOMUN1', 'MINBIOSLU1', 'MINBIOFRSR1a', 'MINBIOWOOW1', 'MINBIOWOOW1a']
    e0 = e0[e0['Scenario'].isin(scen_map.values()) & e0['Year'].isin([2020, 2030, 2040]) & e0['Energy Commodity'].isin(needed_comms)].copy()

    piv = e0.pivot_table(index=['Scenario', 'NUTS0', 'Energy Commodity'], columns='Year', values='Value', aggfunc='sum').fillna(0.0)
    # Convert PJ to TWh_primary (/ 3.6) and interpolate linearly to 2028, 2030, 2033, 2035
    records = []
    for scen_label, ens_scen in scen_map.items():
        for c in COUNTRIES:
            ec = estat_code(c)
            for y in YEARS:
                def interp_twh(comm):
                    if (ens_scen, ec, comm) not in piv.index:
                        return 0.0
                    row = piv.loc[(ens_scen, ec, comm)]
                    if y <= 2030:
                        w = (y - 2020) / 10.0
                        pj = (1.0 - w) * row.get(2020, 0.0) + w * row.get(2030, 0.0)
                    else:
                        w = (y - 2030) / 10.0
                        pj = (1.0 - w) * row.get(2030, 0.0) + w * row.get(2040, 0.0)
                    return float(max(pj, 0.0) / 3.6)

                manure_raw = interp_twh('MINBIOGAS1')
                agri_raw = interp_twh('MINBIOAGRW1')
                mun_raw = interp_twh('MINBIOMUN1')
                slu_raw = interp_twh('MINBIOSLU1')
                wood_raw = interp_twh('MINBIOFRSR1a') + interp_twh('MINBIOWOOW1') + interp_twh('MINBIOWOOW1a')

                manure_ch4 = manure_raw * UPGRADE_CHAIN
                agri_ch4 = agri_raw * AD_YIELD_AGRI * UPGRADE_CHAIN
                biowaste_ch4 = (MUN_ORGANIC_SHARE * mun_raw + slu_raw) * AD_YIELD_BIOWASTE * UPGRADE_CHAIN
                woody_sng_ch4 = wood_raw * SNG_YIELD_WOODY

                ad_total = manure_ch4 + agri_ch4 + biowaste_ch4
                all_bio_total = ad_total + woody_sng_ch4

                # Quantity-weighted upstream non-leakage LCA intensity (t CO2e / MWh_CH4)
                if ad_total > 1e-12:
                    up_ad = (
                        manure_ch4 * FEEDSTOCK_LCA['manure']['net_upstream_ex_leakage_t_per_MWh']
                        + agri_ch4 * FEEDSTOCK_LCA['agri_residues']['net_upstream_ex_leakage_t_per_MWh']
                        + biowaste_ch4 * FEEDSTOCK_LCA['biowaste_sludge']['net_upstream_ex_leakage_t_per_MWh']
                    ) / ad_total
                else:
                    up_ad = 0.0

                records.append(dict(
                    country_code=c,
                    country_name=COUNTRY_NAMES[c],
                    eu27=c in EU27_COUNTRIES,
                    eu28=c in EU28_COUNTRIES,
                    legacy15=c in LEGACY15_COUNTRIES,
                    year=y,
                    scenario=scen_label,
                    enspreso_scenario=ens_scen,
                    manure_TWh=manure_ch4,
                    agri_residues_TWh=agri_ch4,
                    biowaste_sludge_TWh=biowaste_ch4,
                    sustainable_ad_TWh=ad_total,
                    woody_biosng_TWh=woody_sng_ch4,
                    total_with_biosng_TWh=all_bio_total,
                    MW_fuel_mean_ad=ad_total * 1e6 / 8760.0,
                    upstream_net_ex_leakage_tCO2_per_MWh=up_ad,
                ))
    return pd.DataFrame(records), c0


def load_observed_fleet_and_gas():
    peh = jsonstat(RAW / 'eurostat/nrg_bal_peh_biogas_all.json', ['nrg_bal', 'geo', 'time'])
    balc = jsonstat(RAW / 'eurostat/nrg_bal_c_gic.json', ['siec', 'nrg_bal', 'geo', 'time'])

    # UK DUKES 6.4 (2023 biogas electricity fuel = 20.881214 TWh, exact V37 value)
    d64 = pd.read_excel(V37_RAW / 'dukes/DUKES_6.4_2026.xlsx', '6.4', header=None)
    yrs = [str(v).split('.')[0] for v in d64.iloc[4].tolist()]
    brow = d64[d64.iloc[:, 0].astype(str).str.strip().eq('Biogas')].iloc[0]
    uk_fleet_fuel_twh = float(brow.iloc[yrs.index('2023')]) * 11.63 / 1000.0

    # Legacy 15 food-waste Central series from V37 (plus population/biowaste scaling for remaining 15 countries as reference benchmark)
    v37_res = pd.read_csv(V37 / 'inputs/resource_v37_country_year.csv')
    v37_fw = v37_res[v37_res.scenario.eq('Central')].set_index(['country_code', 'year'])['deliverable_TWh'].to_dict()

    rows = []
    for c in COUNTRIES:
        ec = estat_code(c)
        if c == 'GB':
            fleet_fuel = uk_fleet_fuel_twh
            gep_gwh = uk_fleet_fuel_twh * 0.40 * 1000.0
            pprd_biogas_twh = 31.80      # UK DESNZ DUKES 2024 Chapter 6 total plant/landfill/sewage biogas & biomethane (~2,734 ktoe)
            natgas_ic_twh = 715.0        # UK DESNZ DUKES 4.1 2023 natural gas inland consumption (~715 TWh)
            fleet_src = 'UK DESNZ DUKES 6.4 (2023 biogas fuel for electricity, 11.63 GWh/ktoe)'
        elif c == 'CH':
            # SFOE Schweizerische Statistik der erneuerbaren Energien 2023: biogas gross electricity = 442 GWh_e; total biogas = 1.65 TWh; gas demand = 31.2 TWh
            gep_gwh = 442.0
            fleet_fuel = gep_gwh / 0.40 / 1000.0
            pprd_biogas_twh = 1.65
            natgas_ic_twh = 31.2
            fleet_src = 'Swiss Federal Office of Energy (SFOE) Renewable Energy Statistics 2023 (442 GWh_e / 0.40)'
        else:
            gep_gwh = peh.get(('GEP', ec, '2023'), peh.get(('GEP', ec, '2022'), 0.0))
            fleet_fuel = gep_gwh / 0.40 / 1000.0
            pprd_biogas_twh = balc.get(('R5300', 'PPRD', ec, '2023'), 0.0) / 1000.0
            natgas_ic_twh = balc.get(('G3000', 'GIC', ec, '2023'), 0.0) / 1000.0
            fleet_src = 'Eurostat nrg_bal_peh R5300 GEP 2023 / 0.40'

        rows.append(dict(
            country_code=c,
            country_name=COUNTRY_NAMES[c],
            eu27=c in EU27_COUNTRIES,
            eu28=c in EU28_COUNTRIES,
            legacy15=c in LEGACY15_COUNTRIES,
            observed_biogas_GEP_2023_GWh=gep_gwh,
            fleet_fuel_TWh=fleet_fuel,
            observed_all_biogases_2023_TWh=pprd_biogas_twh,
            observed_natgas_consumption_2023_TWh=natgas_ic_twh,
            foodwaste_v37_2035_TWh=v37_fw.get((c, 2035), np.nan),
            fleet_source=fleet_src,
        ))
    return pd.DataFrame(rows)


def main():
    ens_df, _ = load_enspreso()
    obs_df = load_observed_fleet_and_gas()

    # Verify exact reproduction of V37 15-country fleet total (151.414916 TWh)
    v37_res = pd.read_csv(V37 / 'inputs/resource_v37_country_year.csv')
    v37_fleet = v37_res[(v37_res.scenario == 'fleet') & (v37_res.year == 2035)].set_index('country_code')['fleet_fuel_TWh']
    obs_15 = obs_df[obs_df.legacy15].set_index('country_code')['fleet_fuel_TWh']
    fleet_diff = float((obs_15 - v37_fleet.reindex(obs_15.index)).abs().max())
    assert fleet_diff < 1e-9, f'Legacy 15 fleet mismatch: {fleet_diff}'

    # Merge observed columns into multi-year resource table for convenient downstream lookup
    merged = ens_df.merge(
        obs_df[['country_code', 'fleet_fuel_TWh', 'observed_all_biogases_2023_TWh',
                'observed_natgas_consumption_2023_TWh', 'foodwaste_v37_2035_TWh']],
        on='country_code', how='left'
    )
    merged['ad_share_of_2023_natgas'] = np.where(
        merged['observed_natgas_consumption_2023_TWh'] > 0,
        merged['sustainable_ad_TWh'] / merged['observed_natgas_consumption_2023_TWh'],
        np.nan
    )

    out_dir = HERE / 'inputs'
    rep_dir = HERE / 'report'
    qa_dir = HERE / 'qa'
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)
    qa_dir.mkdir(parents=True, exist_ok=True)

    res_csv = out_dir / 'resource_v39_pan_europe.csv'
    obs_csv = out_dir / 'observed_biogas_and_gas_2023_eu30.csv'
    lca_json = out_dir / 'feedstock_lca_parameters_v39.json'
    merged.to_csv(res_csv, index=False)
    obs_df.to_csv(obs_csv, index=False)
    dump(lca_json, dict(
        created_utc=now(),
        upgrade_chain=UPGRADE_CHAIN,
        ad_yield_agri=AD_YIELD_AGRI,
        ad_yield_biowaste=AD_YIELD_BIOWASTE,
        municipal_organic_share=MUN_ORGANIC_SHARE,
        sng_yield_woody=SNG_YIELD_WOODY,
        feedstocks=FEEDSTOCK_LCA,
    ))

    # Build clean summary across scopes
    summary_rows = []
    for scope_name, mask_col in [('Europe30', None), ('EU28', 'eu28'), ('EU27', 'eu27'), ('Legacy15', 'legacy15')]:
        sub = merged if mask_col is None else merged[merged[mask_col]]
        obs_sub = obs_df if mask_col is None else obs_df[obs_df[mask_col]]
        for scen in ['Low', 'Central', 'High']:
            for y in YEARS:
                sy = sub[(sub.scenario == scen) & (sub.year == y)]
                summary_rows.append(dict(
                    scope=scope_name, scenario=scen, year=y,
                    n_countries=int(sy.country_code.nunique()),
                    manure_TWh=float(sy.manure_TWh.sum()),
                    agri_residues_TWh=float(sy.agri_residues_TWh.sum()),
                    biowaste_sludge_TWh=float(sy.biowaste_sludge_TWh.sum()),
                    sustainable_ad_TWh=float(sy.sustainable_ad_TWh.sum()),
                    sustainable_ad_bcm_equiv=float(sy.sustainable_ad_TWh.sum() / 9.9722),
                    woody_biosng_TWh=float(sy.woody_biosng_TWh.sum()),
                    total_with_biosng_TWh=float(sy.total_with_biosng_TWh.sum()),
                    observed_fleet_fuel_2023_TWh=float(obs_sub.fleet_fuel_TWh.sum()),
                    observed_all_biogases_2023_TWh=float(obs_sub.observed_all_biogases_2023_TWh.sum()),
                    observed_natgas_2023_TWh=float(obs_sub.observed_natgas_consumption_2023_TWh.sum()),
                ))
    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(rep_dir / 'resource_scope_summary_v39.csv', index=False)

    dump(qa_dir / 'resource_v39_qa.json', dict(
        passed=True,
        utc=now(),
        legacy15_fleet_max_abs_diff_TWh=fleet_diff,
        countries_total=len(COUNTRIES),
        eu27_central_2030_ad_TWh=float(sum_df[(sum_df.scope == 'EU27') & (sum_df.scenario == 'Central') & (sum_df.year == 2030)].sustainable_ad_TWh.iloc[0]),
        eu27_central_2030_ad_bcm=float(sum_df[(sum_df.scope == 'EU27') & (sum_df.scenario == 'Central') & (sum_df.year == 2030)].sustainable_ad_bcm_equiv.iloc[0]),
        europe30_central_2035_ad_TWh=float(sum_df[(sum_df.scope == 'Europe30') & (sum_df.scenario == 'Central') & (sum_df.year == 2035)].sustainable_ad_TWh.iloc[0]),
        europe30_fleet_2023_TWh=float(obs_df.fleet_fuel_TWh.sum()),
        europe30_all_biogases_2023_TWh=float(obs_df.observed_all_biogases_2023_TWh.sum()),
        outputs_sha256={
            'resource_v39_pan_europe.csv': sha(res_csv),
            'observed_biogas_and_gas_2023_eu30.csv': sha(obs_csv),
            'feedstock_lca_parameters_v39.json': sha(lca_json),
        }
    ))
    print(sum_df[sum_df.year.isin([2028, 2030, 2035])].round(2).to_string(index=False))
    print('\nTop 10 Europe30 countries in 2035 Central sustainable_ad_TWh:')
    c35 = merged[(merged.scenario == 'Central') & (merged.year == 2035)].sort_values('sustainable_ad_TWh', ascending=False)
    print(c35[['country_code', 'manure_TWh', 'agri_residues_TWh', 'biowaste_sludge_TWh', 'sustainable_ad_TWh', 'fleet_fuel_TWh', 'observed_natgas_consumption_2023_TWh']].head(12).round(2).to_string(index=False))


if __name__ == '__main__':
    main()
