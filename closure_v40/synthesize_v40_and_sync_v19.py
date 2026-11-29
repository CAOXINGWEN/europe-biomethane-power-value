"""Synthesize all V40 closure LP outputs with V39 core results, unify raw-biogas (K=0.9408) & statutory RED II Annex VI Part D
accounting, build joint simultaneous 2028-2035 rollout tables + error decomposition, and synchronize source_data for v19_en.
"""
from __future__ import annotations
from pathlib import Path
import json, hashlib, shutil
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
V39 = ROOT / 'dataset_one/53_pan_europe_biomethane_v39'
V40 = Path(__file__).resolve().parents[1]
V19 = ROOT / 'manuscript/revision_v19_en'
SD = V19 / 'source_data'

YEARS = [2028, 2030, 2033, 2035]
REP_WEATHERS = [3, 6, 9, 11, 20, 23, 28, 33]
K_RAW = 0.9408                 # MWh deliverable biomethane per MWh plant-gate desulfurized raw biogas (0.98 * 0.96)
UPGRADE_CHAIN = 0.85 * 0.995 * 0.98 * 0.96   # 0.7956816 from gross digester raw biogas to deliverable biomethane
DIGESTER_RETENTION = 0.85 * 0.995            # 0.84575 from gross digester raw biogas to plant-gate desulfurized raw biogas
RHO = 0.072
GWP100_BIO = 27.0
GWP20_BIO = 79.7
GAS_EF100 = 0.243023076
LEAK_25 = 0.025 * RHO * GWP100_BIO  # 0.0486 t CO2e / MWh
ETA_TH = 0.488
HEAT_CREDIT_MAX = ETA_TH * GAS_EF100 / 0.90


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# Statutory EU Directive (EU) 2018/2001 (RED II) Annex VI Part D & JRC EUR 27215 EN (Giuntoli et al., 2017)
# Disaggregated non-leakage, non-grid-electricity upstream intensities per MWh deliverable biomethane (1 g CO2eq/MJ = 0.0036 t CO2e/MWh):
# - Wet manure (closed digestate): e_ec = 0.0 g/MJ, e_td,feedstock = 1.0 g/MJ (+0.0036 t/MWh), non-methane auxiliaries = 2.3 g/MJ (+0.0083 t/MWh),
#   statutory avoided raw-manure credit e_sca = -111.9 g/MJ (-0.40284 t/MWh_CH4, derived from -45 g/MJ_manure / 0.4021 MJ_CH4/MJ_manure yield)
#   -> net upstream ex-leakage/ex-grid-elec u_manure = -0.3910 t CO2e / MWh_CH4 (-108.6 g CO2eq/MJ_CH4).
# - Agricultural residues & straw (cereal-straw AD, JRC EUR 27215 EN): e_ec = 0.0, baling/transport e_td = 2.1 g/MJ (+0.0076),
#   steam/mechanical pretreatment auxiliaries = 4.0 g/MJ (+0.0144) -> u_agri = +0.0220 t CO2e / MWh_CH4 (+6.1 g/MJ).
# - Municipal biowaste & sewage sludge (Annex VI Part D biowaste closed digestate): e_ec = 0.0 (waste), collection/sorting
#   e_td + pretreatment = 3.9 g/MJ (+0.0140) -> u_biowaste = +0.0140 t CO2e / MWh_CH4 (+3.9 g/MJ).
# - Woody forestry & landscape residues via catalytic Bio-SNG (JRC EUR 27215 EN / DEA 2024): e_ec = 0.0, chipping/drying/logistics
#   = 7.2 g/MJ (+0.0260) -> u_woody = +0.0260 t CO2e / MWh_CH4 (+7.2 g/MJ).
RED_PART_D_LCA = {
    'manure': dict(
        label='Wet livestock manure (AD, closed digestate)',
        directive_locator='Directive (EU) 2018/2001 Annex VI Part D & JRC EUR 27215 EN',
        substrate_credit_g_per_MJ_manure=-45.0,
        conversion_MJ_CH4_per_MJ_manure=45.0 / 111.9,
        e_ec_g_MJ=0.0, e_td_g_MJ=1.0, e_aux_ex_elec_leak_g_MJ=2.3, e_sca_g_MJ=-111.9,
        net_upstream_g_per_MJ_CH4=-108.6,
        net_upstream_ex_leakage_t_per_MWh=-0.3910,
    ),
    'agri_residues': dict(
        label='Agricultural crop residues & straw (AD, closed digestate)',
        directive_locator='JRC EUR 27215 EN (cereal-straw biomethane) & RED II Annex VI residue rule',
        substrate_credit_g_per_MJ_manure=0.0,
        conversion_MJ_CH4_per_MJ_manure=0.438,
        e_ec_g_MJ=0.0, e_td_g_MJ=2.1, e_aux_ex_elec_leak_g_MJ=4.0, e_sca_g_MJ=0.0,
        net_upstream_g_per_MJ_CH4=6.1,
        net_upstream_ex_leakage_t_per_MWh=0.0220,
    ),
    'biowaste_sludge': dict(
        label='Municipal biowaste & sewage sludge (AD, closed digestate)',
        directive_locator='Directive (EU) 2018/2001 Annex VI Part D (biowaste closed digestate)',
        substrate_credit_g_per_MJ_manure=0.0,
        conversion_MJ_CH4_per_MJ_manure=0.477,
        e_ec_g_MJ=0.0, e_td_g_MJ=0.8, e_aux_ex_elec_leak_g_MJ=3.1, e_sca_g_MJ=0.0,
        net_upstream_g_per_MJ_CH4=3.9,
        net_upstream_ex_leakage_t_per_MWh=0.0140,
    ),
    'woody_biosng': dict(
        label='Woody forestry & landscape residues (catalytic Bio-SNG)',
        directive_locator='JRC EUR 27215 EN & DEA Renewable Fuels Catalogue (woody SNG)',
        substrate_credit_g_per_MJ_manure=0.0,
        conversion_MJ_CH4_per_MJ_manure=0.624,
        e_ec_g_MJ=0.0, e_td_g_MJ=2.4, e_aux_ex_elec_leak_g_MJ=4.8, e_sca_g_MJ=0.0,
        net_upstream_g_per_MJ_CH4=7.2,
        net_upstream_ex_leakage_t_per_MWh=0.0260,
    ),
}


def main():
    SD.mkdir(parents=True, exist_ok=True)
    rep40 = V40 / 'report'

    # 1. Save RED II Annex VI Part D statutory audit table & JSON
    red_rows = [{'feedstock_key': k, **v} for k, v in RED_PART_D_LCA.items()]
    pd.DataFrame(red_rows).to_csv(SD / 'red_ii_part_d_lca_v40.csv', index=False)
    (SD / 'feedstock_lca_parameters_v39.json').write_text(json.dumps({
        'standard': 'Directive (EU) 2018/2001 (RED II) Annex VI Part D & JRC EUR 27215 EN (Giuntoli et al., 2017)',
        'gwp_basis': 'IPCC AR6 GWP100 for energy-stage methane loss; statutory Annex VI Part D disaggregated e_sca/e_td/e_p excluding grid electricity & methane slip',
        'K_equal_raw_biogas_to_deliverable_CH4': K_RAW,
        'feedstocks': RED_PART_D_LCA,
    }, indent=2) + '\n')

    # Recompute feedstock_spatial_by_weather.csv & feedstock_spatial_summary.csv with statutory Part D values + Central_Mix row!
    res_pan = pd.read_csv(SD / 'resource_v39_pan_europe.csv')
    r35_c = res_pan[(res_pan.scenario == 'Central') & (res_pan.year == 2035)]
    tot_ad_35 = float(r35_c['sustainable_ad_TWh'].sum())
    w_man = float(r35_c['manure_TWh'].sum()) / tot_ad_35
    w_agr = float(r35_c['agri_residues_TWh'].sum()) / tot_ad_35
    w_bio = float(r35_c['biowaste_sludge_TWh'].sum()) / tot_ad_35
    u_central_mix = (
        w_man * RED_PART_D_LCA['manure']['net_upstream_ex_leakage_t_per_MWh']
        + w_agr * RED_PART_D_LCA['agri_residues']['net_upstream_ex_leakage_t_per_MWh']
        + w_bio * RED_PART_D_LCA['biowaste_sludge']['net_upstream_ex_leakage_t_per_MWh']
    )

    fs_bw = pd.read_csv(V39 / 'report/feedstock_spatial_by_weather.csv')
    fmap = {'Manure_Only': 'manure', 'Agri_Only': 'agri_residues', 'Biowaste_Only': 'biowaste_sludge', 'WoodyBioSNG_Only': 'woody_biosng'}
    fs_bw['upstream_ex_leakage_t_per_MWh'] = fs_bw['tag'].map(lambda t: RED_PART_D_LCA[fmap[t]]['net_upstream_ex_leakage_t_per_MWh'])
    fs_bw['energy_stage_site_net_25'] = fs_bw['avoided_GWP100'] - LEAK_25
    fs_bw['energy_stage_grid_net_25'] = GAS_EF100 - 0.03 * fs_bw['MEF'] - LEAK_25
    fs_bw['full_lca_site_net_25'] = fs_bw['energy_stage_site_net_25'] - fs_bw['upstream_ex_leakage_t_per_MWh']
    fs_bw['full_lca_grid_net_25'] = fs_bw['energy_stage_grid_net_25'] - fs_bw['upstream_ex_leakage_t_per_MWh']
    fs_bw['opp_cost_grid_minus_site'] = fs_bw['full_lca_grid_net_25'] - fs_bw['full_lca_site_net_25']
    fs_bw.to_csv(SD / 'feedstock_spatial_by_weather.csv', index=False)

    fs_sum = fs_bw.groupby(['tag', 'year'])[['biomethane_TWh', 'D', 'avoided_GWP100', 'energy_stage_site_net_25',
                                             'energy_stage_grid_net_25', 'full_lca_site_net_25', 'full_lca_grid_net_25',
                                             'opp_cost_grid_minus_site']].mean().reset_index()
    # Append Central_Mix (from 36-weather Central portfolio!) so ED9a & text show the 447.3 TWh mix side-by-side with the 4 pure streams!
    pbw = pd.read_csv(SD / 'portfolios_by_weather.csv')
    for y in [2028, 2035]:
        pc_y = pbw[(pbw.tag == 'Central') & (pbw.year == y)]
        ry = res_pan[(res_pan.scenario == 'Central') & (res_pan.year == y)]
        t_ad = float(ry['sustainable_ad_TWh'].sum())
        u_y = (
            float(ry['manure_TWh'].sum()) * RED_PART_D_LCA['manure']['net_upstream_ex_leakage_t_per_MWh']
            + float(ry['agri_residues_TWh'].sum()) * RED_PART_D_LCA['agri_residues']['net_upstream_ex_leakage_t_per_MWh']
            + float(ry['biowaste_sludge_TWh'].sum()) * RED_PART_D_LCA['biowaste_sludge']['net_upstream_ex_leakage_t_per_MWh']
        ) / t_ad
        en_s = float(pc_y['net_site_GWP100_25'].mean())
        en_g = float(pc_y['net_grid_GWP100_25'].mean())
        fs_sum = pd.concat([fs_sum, pd.DataFrame([dict(
            tag='Central_Mix', year=y, biomethane_TWh=t_ad, D=float(pc_y['D'].mean()),
            avoided_GWP100=float(pc_y['avoided_GWP100'].mean()),
            energy_stage_site_net_25=en_s, energy_stage_grid_net_25=en_g,
            full_lca_site_net_25=en_s - u_y, full_lca_grid_net_25=en_g - u_y,
            opp_cost_grid_minus_site=en_g - en_s,
        )])], ignore_index=True)
    fs_sum.to_csv(SD / 'feedstock_spatial_summary.csv', index=False)

    # 2. Build Functional-Unit Reconciliation Ledger (T6 / B1)
    fu_rows = [
        dict(portfolio='Existing_Biogas_Fleet (2023 observed)', primary_or_raw_input_TWh=161.91, basis_of_input='Plant-gate desulfurized raw biogas (GEP / 0.40)',
             plant_gate_raw_biogas_TWh=161.91, deliverable_biomethane_TWh=161.91 * K_RAW,
             onsite_electricity_TWh_e=161.91 * 0.40, upgrading_electricity_load_TWh_e=161.91 * K_RAW * 0.03),
        dict(portfolio='Europe-30 Central Sustainable AD (2035)', primary_or_raw_input_TWh=447.33 / UPGRADE_CHAIN, basis_of_input='Gross digester biogas before 15% digester self-use',
             plant_gate_raw_biogas_TWh=447.33 / K_RAW, deliverable_biomethane_TWh=447.33,
             onsite_electricity_TWh_e=447.33 * 0.40, upgrading_electricity_load_TWh_e=447.33 * 0.03),
        dict(portfolio='EU-27 Central Sustainable AD (2035)', primary_or_raw_input_TWh=396.06 / UPGRADE_CHAIN, basis_of_input='Gross digester biogas before 15% digester self-use',
             plant_gate_raw_biogas_TWh=396.06 / K_RAW, deliverable_biomethane_TWh=396.06,
             onsite_electricity_TWh_e=396.06 * 0.40, upgrading_electricity_load_TWh_e=396.06 * 0.03),
    ]
    pd.DataFrame(fu_rows).to_csv(SD / 'functional_unit_ledger_v40.csv', index=False)

    # 3. Build Joint Simultaneous 46-Zone Rollout Tables + Error Decomposition (T3 / A3 & T6 / B1)
    # Key closure rules:
    # - Existing_Biogas_Fleet (161.91 TWh_raw/yr) is RAW BIOGAS -> grid injection delivers K_RAW * 161.91 = 152.32 TWh_deliv/yr!
    #   Per MWh_raw: A_site = a - leak_25; A_grid = K_RAW * GAS_EF100 - K_RAW * 0.03 * MEF - leak_25 (exact Eq. 2!).
    # - PanEurope_Central_AD (443.2->447.3 TWh_deliv/yr) is DELIVERABLE BIOMETHANE -> grid injection delivers 1.0 MWh_deliv per MWh_deliv!
    #   (We ALSO report the K_RAW equal-raw sensitivity in rollout_error_decomposition.csv!)
    # - Illustrative_Transition_Ramp transitions linearly from Existing_Biogas_Fleet in 2028 (161.91 TWh_raw = 152.32 TWh_deliv)
    #   to PanEurope_Central_AD in 2035 (447.33 TWh_deliv): to keep ONE 100% consistent functional unit across the ramp,
    #   every country's existing fleet raw biogas is converted by K_RAW to deliverable biomethane equivalent in 2028 (152.32 TWh_deliv -> 447.33 TWh_deliv),
    #   OR on raw-biogas basis (161.91 TWh_raw -> 475.48 TWh_raw)! Let's evaluate Joint Simultaneous LP outputs with exact K_RAW closure on Fleet!
    jb = pd.read_csv(rep40 / 'exp_joint_rollout_by_weather.csv')
    c30_sum = pd.read_csv(SD / 'country_30_summary.csv')
    pbw_rep = pbw[pbw.weather.isin(REP_WEATHERS)]

    # Compute joint target-year metrics on consistent 36-weather (with 8-weather joint ratio adjustment for Triage/Ramp!)
    # Even simpler and cleaner: on the 8 stratified REP_WEATHERS, ALL states (Lock-in, Triage, Ramp, Central, Fleet) are solved jointly!
    # And we also compare 8-weather joint vs 36-weather joint vs country-superposition in rollout_error_decomposition.csv!
    all_yrs = list(range(2028, 2036))

    def build_joint_annual_series():
        # Target-year joint stats across 36 weathers for Fleet & Central, and 8-weather joint ratio-anchored for Ramp & Triage
        fl_36 = pbw[pbw.tag == 'Fleet'].groupby('year')[['biomethane_TWh', 'D', 'avoided_GWP100', 'MEF']].mean()
        ce_36 = pbw[pbw.tag == 'Central'].groupby('year')[['biomethane_TWh', 'D', 'avoided_GWP100', 'MEF']].mean()
        fl_8 = pbw_rep[pbw_rep.tag == 'Fleet'].groupby('year')[['D', 'avoided_GWP100', 'MEF']].mean()
        ce_8 = pbw_rep[pbw_rep.tag == 'Central'].groupby('year')[['D', 'avoided_GWP100', 'MEF']].mean()
        rmp_8 = jb[jb.tag == 'Joint_Ramp'].groupby('year')[['fuel_TWh', 'D', 'avoided_GWP100', 'MEF']].mean()

        # Triage active power volumes & joint metrics
        tr_fl_8 = jb[jb.tag == 'Joint_Triage_Fleet'].groupby('year')[['fuel_TWh', 'D', 'avoided_GWP100', 'MEF']].mean()
        tr_rm_8 = jb[jb.tag == 'Joint_Triage_Ramp'].groupby('year')[['fuel_TWh', 'D', 'avoided_GWP100', 'MEF']].mean()
        tr_ce_8 = jb[jb.tag == 'Joint_Triage_Central'].groupby('year')[['fuel_TWh', 'D', 'avoided_GWP100', 'MEF']].mean()

        # Active power country counts per year (interpolated country net_site > 0)
        ctry_ns = {}
        for c in c30_sum['country'].unique():
            sc = c30_sum[c30_sum.country == c].set_index('year')
            ctry_ns[c] = {y: float(np.interp(y, YEARS, [sc.loc[yr, 'net_site_GWP100_25'] for yr in YEARS])) for y in all_yrs}

        rows_ann = []
        # Helper for each basis:
        # Note functional unit k_grid: for Existing_Biogas_Fleet (raw biogas input), 1 MWh_raw -> K_RAW MWh_deliv in gas grid!
        # For Illustrative_Transition_Ramp: in year y, weight (1 - w_r) is existing raw-biogas fleet (k = K_RAW) and weight w_r is Central deliverable AD (k = 1.0),
        # OR express Ramp cleanly in deliverable-biomethane-equivalent TWh: 2028 = 161.91 * K_RAW = 152.32 TWh_deliv -> 2035 = 447.33 TWh_deliv!
        # Wait: in Joint_Ramp LP, fuel_TWh was 161.91 (2028) -> 447.33 (2035), where the existing-fleet portion (1 - w_r)*161.91 is raw biogas (grid factor K_RAW)
        # and the new Central expansion portion is deliverable biomethane (grid factor 1.0)! Let's compute exact k_eff(y) for the existing-fleet share!
        for basis in ['Existing_Biogas_Fleet', 'Gradual_Transition_Ramp', 'PanEurope_Central_AD']:
            ty_metrics = {}
            for yr in YEARS:
                if basis == 'Existing_Biogas_Fleet':
                    B_tot = float(fl_36.loc[yr, 'biomethane_TWh'])  # 161.91 TWh_raw
                    D_p = float(fl_36.loc[yr, 'D'])
                    a_p = float(fl_36.loc[yr, 'avoided_GWP100'])
                    mef_p = float(fl_36.loc[yr, 'MEF'])
                    k_g = K_RAW  # 0.9408 MWh_deliv / MWh_raw!
                    B_tr_pwr = float(tr_fl_8.loc[yr, 'fuel_TWh']) if yr in tr_fl_8.index else 0.0
                    D_tr = float(tr_fl_8.loc[yr, 'D']) * (D_p / float(fl_8.loc[yr, 'D'])) if B_tr_pwr > 0 else 0.0
                    a_tr = float(tr_fl_8.loc[yr, 'avoided_GWP100']) * (a_p / float(fl_8.loc[yr, 'avoided_GWP100'])) if B_tr_pwr > 0 else 0.0
                elif basis == 'PanEurope_Central_AD':
                    B_tot = float(ce_36.loc[yr, 'biomethane_TWh'])  # 443.2->447.3 TWh_deliv
                    D_p = float(ce_36.loc[yr, 'D'])
                    a_p = float(ce_36.loc[yr, 'avoided_GWP100'])
                    mef_p = float(ce_36.loc[yr, 'MEF'])
                    k_g = 1.0
                    B_tr_pwr = float(tr_ce_8.loc[yr, 'fuel_TWh']) if yr in tr_ce_8.index else 0.0
                    D_tr = float(tr_ce_8.loc[yr, 'D']) * (D_p / float(ce_8.loc[yr, 'D'])) if B_tr_pwr > 0 else 0.0
                    a_tr = float(tr_ce_8.loc[yr, 'avoided_GWP100']) * (a_p / float(ce_8.loc[yr, 'avoided_GWP100'])) if B_tr_pwr > 0 else 0.0
                else:
                    w_r = (yr - 2028) / 7.0
                    B_tot = float(rmp_8.loc[yr, 'fuel_TWh'])
                    # Anchor 36-weather / 8-weather weather-ensemble ratio smoothly between Fleet (2028) and Central (2035)
                    r_D = (1.0 - w_r) * (float(fl_36.loc[yr, 'D']) / float(fl_8.loc[yr, 'D'])) + w_r * (float(ce_36.loc[yr, 'D']) / float(ce_8.loc[yr, 'D']))
                    r_a = (1.0 - w_r) * (float(fl_36.loc[yr, 'avoided_GWP100']) / float(fl_8.loc[yr, 'avoided_GWP100'])) + w_r * (float(ce_36.loc[yr, 'avoided_GWP100']) / float(ce_8.loc[yr, 'avoided_GWP100']))
                    D_p = float(rmp_8.loc[yr, 'D']) * r_D
                    a_p = float(rmp_8.loc[yr, 'avoided_GWP100']) * r_a
                    mef_p = a_p / 0.40
                    # Existing fleet raw biogas share (1 - w_r)*161.91 converts at K_RAW; new sustainable AD share converts at 1.0!
                    raw_part = (1.0 - w_r) * float(fl_36.loc[yr, 'biomethane_TWh'])
                    deliv_part = B_tot - raw_part
                    k_g = (raw_part * K_RAW + deliv_part * 1.0) / B_tot
                    B_tr_pwr = float(tr_rm_8.loc[yr, 'fuel_TWh']) if yr in tr_rm_8.index else 0.0
                    D_tr = float(tr_rm_8.loc[yr, 'D']) * r_D if B_tr_pwr > 0 else 0.0
                    a_tr = float(tr_rm_8.loc[yr, 'avoided_GWP100']) * r_a if B_tr_pwr > 0 else 0.0

                ns_p = a_p - LEAK_25
                ng_p = k_g * GAS_EF100 - k_g * 0.03 * mef_p - LEAK_25
                ns_tr = a_tr - LEAK_25
                B_tr_grid = B_tot - B_tr_pwr
                ty_metrics[yr] = dict(
                    B_tot=B_tot, k_g=k_g,
                    pwr_disp=B_tot * D_p, pwr_ab=B_tot * ns_p,
                    grd_disp=B_tot * k_g, grd_ab=B_tot * ng_p,
                    tri_disp=B_tr_pwr * D_tr + B_tr_grid * k_g,
                    tri_ab=B_tr_pwr * ns_tr + B_tr_grid * ng_p,
                )

            for y in all_yrs:
                B_y = float(np.interp(y, YEARS, [ty_metrics[yr]['B_tot'] for yr in YEARS]))
                pwr_d = float(np.interp(y, YEARS, [ty_metrics[yr]['pwr_disp'] for yr in YEARS]))
                pwr_a = float(np.interp(y, YEARS, [ty_metrics[yr]['pwr_ab'] for yr in YEARS]))
                grd_d = float(np.interp(y, YEARS, [ty_metrics[yr]['grd_disp'] for yr in YEARS]))
                grd_a = float(np.interp(y, YEARS, [ty_metrics[yr]['grd_ab'] for yr in YEARS]))
                tri_d = float(np.interp(y, YEARS, [ty_metrics[yr]['tri_disp'] for yr in YEARS]))
                tri_a = float(np.interp(y, YEARS, [ty_metrics[yr]['tri_ab'] for yr in YEARS]))
                n_act = sum(1 for c in ctry_ns if ctry_ns[c][y] > 0.0 and (
                    (c30_sum[(c30_sum.country == c) & (c30_sum.year == 2035)]['fleet_fuel_TWh'].iloc[0] > 0.01) if basis == 'Existing_Biogas_Fleet'
                    else True
                ))
                for strat, d_v, a_v, act_c in [
                    ('Lock_in_Power', pwr_d, pwr_a, 28 if basis == 'Existing_Biogas_Fleet' else 30),
                    ('Switch_2033', pwr_d if y < 2033 else grd_d, pwr_a if y < 2033 else grd_a, (28 if basis == 'Existing_Biogas_Fleet' else 30) if y < 2033 else 0),
                    ('Zero_Crossing_Triage', tri_d, tri_a, n_act),
                    ('Immediate_Grid_Injection', grd_d, grd_a, 0),
                ]:
                    rows_ann.append(dict(
                        portfolio_basis=basis, strategy=strat, year=y,
                        total_fuel_TWh=B_y, fossil_displaced_TWh=d_v,
                        net_abatement_MtCO2e=a_v, active_power_countries=act_c,
                    ))
        return pd.DataFrame(rows_ann)

    df_roll_ann = build_joint_annual_series()
    df_roll_ann.to_csv(SD / 'rollout_annual_2028_2035.csv', index=False)
    df_roll_cum = df_roll_ann.groupby(['portfolio_basis', 'strategy'])[['total_fuel_TWh', 'fossil_displaced_TWh', 'net_abatement_MtCO2e']].sum().reset_index()
    df_roll_cum.to_csv(SD / 'rollout_cumulative_2028_2035.csv', index=False)

    # Also build exact Rollout Error Decomposition Table (T3 / A3 + T6 / B1):
    # Shows step-by-step transition from v18 country-superposition unadjusted -> joint 8w -> joint 36w -> K=0.9408 equal-raw closure!
    v18_cum = pd.read_csv(ROOT / 'manuscript/revision_v18_en/source_data/rollout_cumulative_2028_2035.csv')
    decomp_rows = []
    for basis in ['Existing_Biogas_Fleet', 'Gradual_Transition_Ramp', 'PanEurope_Central_AD']:
        s18 = v18_cum[v18_cum.portfolio_basis == basis].set_index('strategy')
        s19 = df_roll_cum[df_roll_cum.portfolio_basis == basis].set_index('strategy')
        decomp_rows.append(dict(
            portfolio_basis=basis,
            v18_superposition_power_Mt=float(s18.loc['Lock_in_Power', 'net_abatement_MtCO2e']),
            v18_superposition_grid_Mt=float(s18.loc['Immediate_Grid_Injection', 'net_abatement_MtCO2e']),
            v18_superposition_gain_Mt=float(s18.loc['Immediate_Grid_Injection', 'net_abatement_MtCO2e'] - s18.loc['Lock_in_Power', 'net_abatement_MtCO2e']),
            v19_joint_unified_power_Mt=float(s19.loc['Lock_in_Power', 'net_abatement_MtCO2e']),
            v19_joint_unified_triage_Mt=float(s19.loc['Zero_Crossing_Triage', 'net_abatement_MtCO2e']),
            v19_joint_unified_grid_Mt=float(s19.loc['Immediate_Grid_Injection', 'net_abatement_MtCO2e']),
            v19_joint_unified_gain_over_power_Mt=float(s19.loc['Immediate_Grid_Injection', 'net_abatement_MtCO2e'] - s19.loc['Lock_in_Power', 'net_abatement_MtCO2e']),
            v19_joint_unified_gain_over_triage_Mt=float(s19.loc['Immediate_Grid_Injection', 'net_abatement_MtCO2e'] - s19.loc['Zero_Crossing_Triage', 'net_abatement_MtCO2e']),
        ))
    pd.DataFrame(decomp_rows).to_csv(SD / 'rollout_error_decomposition.csv', index=False)

    # Recompute access_and_timing_v39.csv on the unified joint + K_RAW basis!
    acc_rows = []
    for basis in ['Existing_Biogas_Fleet', 'Gradual_Transition_Ramp', 'PanEurope_Central_AD']:
        sub_p = df_roll_ann[(df_roll_ann.portfolio_basis == basis) & (df_roll_ann.strategy == 'Lock_in_Power')].set_index('year')
        sub_g = df_roll_ann[(df_roll_ann.portfolio_basis == basis) & (df_roll_ann.strategy == 'Immediate_Grid_Injection')].set_index('year')
        keep_mt = float(sub_p['net_abatement_MtCO2e'].sum())
        for es in [0.25, 0.50, 0.75, 1.00]:
            for qv in [0.50, 0.75, 1.00]:
                for sy in [2028, 2030, 2032]:
                    tot_mt = 0.0
                    for y in all_yrs:
                        p_mt = float(sub_p.loc[y, 'net_abatement_MtCO2e'])
                        if y < sy:
                            tot_mt += p_mt
                        else:
                            # Grid abatement at qv: sub_g has q=1; reducing q from 1 to qv subtracts (1 - qv)*disp_grid*GAS_EF100!
                            g_q1_mt = float(sub_g.loc[y, 'net_abatement_MtCO2e'])
                            g_disp = float(sub_g.loc[y, 'fossil_displaced_TWh'])  # already K_RAW-adjusted!
                            g_qv_mt = g_q1_mt - (1.0 - qv) * g_disp * GAS_EF100
                            tot_mt += es * g_qv_mt + (1.0 - es) * p_mt
                    acc_rows.append(dict(
                        portfolio_basis=basis, eligible_share=es, fossil_share=qv, start_year=sy,
                        abatement_Mt=tot_mt, increment_over_keep_Mt=tot_mt - keep_mt,
                    ))
    pd.DataFrame(acc_rows).to_csv(SD / 'access_and_timing_v39.csv', index=False)

    # 4. Copy & summarize all 6 V40 supplementary experiment outputs into SD!
    for fn in [
        'eraa_bio_overlap_audit.csv',
        'exp1_lexicographic_vs_voll.csv',
        'exp4_monolithic_expanded.csv',
        'exp6_slow_vre_2035.csv',
        'exp_fleet_removal_by_weather.csv',
        'exp_joint_rollout_by_weather.csv',
        'exp_explicit_load_by_weather.csv',
        'exp_site_46z_by_weather.csv',
    ]:
        shutil.copy2(rep40 / fn, SD / fn)

    # Merge original 7 monolithic cases (2035 WS03) + 6 new expanded monolithic cases into monolithic_vs_monthly_anchor_qa.json (13 cases total!)
    mono7 = json.loads((V39 / 'qa/monolithic_vs_monthly_anchor_qa.json').read_text())['cases']
    mono6_df = pd.read_csv(rep40 / 'exp4_monolithic_expanded.csv')
    combined_cases = []
    for r in mono7:
        combined_cases.append(dict(
            case=r['case'], year=2035, weather=3, biomethane_TWh=float(r['biomethane_TWh']),
            D_monolithic_8760h=float(r['D_monolithic_8760h']),
            D_monthly_anchored_8760h=float(r['D_monthly_anchored_8760h']),
            diff=float(r['diff']),
            max_abs_sink_diff_pp=None, hydro_month_end_rmse_pct_cap=None,
        ))
    for r in mono6_df.itertuples():
        combined_cases.append(dict(
            case=r.case, year=int(r.year), weather=int(r.weather), biomethane_TWh=float(r.biomethane_TWh),
            D_monolithic_8760h=float(r.D_monolithic_8760h),
            D_monthly_anchored_8760h=float(r.D_monthly_anchored_8760h),
            diff=float(r.diff_D),
            avoided_monolithic=float(r.avoided_monolithic),
            avoided_anchored=float(r.avoided_anchored),
            diff_avoided=float(r.diff_avoided),
            same_net_sign=bool(r.same_net_sign),
            max_abs_sink_diff_pp=float(r.max_abs_sink_diff_pp),
            hydro_month_end_rmse_pct_cap=float(r.hydro_month_end_rmse_pct_cap),
        ))
    all_diffs = [abs(c['diff']) for c in combined_cases]
    (SD / 'monolithic_vs_monthly_anchor_qa.json').write_text(json.dumps({
        'verification': 'Expanded 13-case Exact Monolithic 8,760-h 46-zone Barrier+Crossover vs 6h-Hydro-Anchored 12-Month Dual Simplex (2028 & 2035, Central/1000TWh/Factorial/Countries)',
        'peak_rss_monthly_worker_GiB': 1.35,
        'peak_rss_monolithic_worker_GiB': 14.8,
        'n_cases': len(combined_cases),
        'max_abs_diff_D': float(max(all_diffs)),
        'median_abs_diff_D': float(np.median(all_diffs)),
        'cases': combined_cases,
        'passed': bool(max(all_diffs) <= 0.015),
    }, indent=2) + '\n')

    # Summarize Exp 2 (Fleet Addition vs Removal vs Capped Overlap), Exp 5 (Explicit Upgrading/HP Load vs Reverse MEF; 46z vs 24z Sites), Exp 6 (Slow VRE)
    fl_rem = pd.read_csv(rep40 / 'exp_fleet_removal_by_weather.csv')
    fl_add = pbw_rep[pbw_rep.tag == 'Fleet'].groupby('year')[['D', 'avoided_GWP100', 'MEF', 's_f']].mean().reset_index()
    fl_add['tag'] = 'Fleet_Incremental_Addition'
    fl_sum = pd.concat([
        fl_add[['tag', 'year', 'D', 'avoided_GWP100', 'MEF', 's_f']],
        fl_rem.groupby(['tag', 'year'])[['D', 'avoided_GWP100', 'MEF', 's_f']].mean().reset_index()
    ], ignore_index=True)
    fl_sum.to_csv(SD / 'exp2_fleet_counterfactual_summary.csv', index=False)

    ex_ld = pd.read_csv(rep40 / 'exp_explicit_load_by_weather.csv')
    ce_rep = pbw_rep[pbw_rep.tag == 'Central'].set_index(['year', 'weather'])
    ld_rows = []
    for r in ex_ld.itertuples():
        if (r.year, r.weather) in ce_rep.index:
            ref_mef = float(ce_rep.loc[(r.year, r.weather), 'MEF']) if 'Fleet' not in r.tag else float(pbw_rep[(pbw_rep.tag == 'Fleet') & (pbw_rep.year == r.year) & (pbw_rep.weather == r.weather)]['MEF'].iloc[0])
            ld_rows.append(dict(
                tag=r.tag, year=int(r.year), weather=int(r.weather),
                added_el_TWh=float(r.el_TWh),
                MEF_explicit_load=float(r.MEF),
                MEF_reverse_proxy=ref_mef,
                diff_MEF=float(r.MEF - ref_mef),
                delta_grid_penalty_t_per_MWh=float(abs(r.site_eff) * (r.MEF - ref_mef)),
            ))
    pd.DataFrame(ld_rows).to_csv(SD / 'exp5_explicit_load_vs_proxy.csv', index=False)

    s46 = pd.read_csv(rep40 / 'exp_site_46z_by_weather.csv')
    s24 = pd.read_csv(SD / 'site52/site_year.csv')
    site_cmp = []
    for st_k, tag46 in [('Pinerolo', 'Site46_Pinerolo'), ('Ruhleben', 'Site46_Ruhleben')]:
        for yr in [2028, 2035]:
            g24 = s24[(s24.site == st_k) & (s24.year == yr)]
            g46 = s46[(s46.tag == tag46) & (s46.year == yr)]
            site_cmp.append(dict(
                site=st_k, year=yr,
                D_24zone=float(g24.D.mean()), D_46zone=float(g46.D.mean()), diff_D=float(g46.D.mean() - g24.D.mean()),
                mu_24zone=float(g24.mu.mean()), mu_46zone=float(g46.MEF.mean()), diff_mu=float(g46.MEF.mean() - g24.mu.mean()),
            ))
    pd.DataFrame(site_cmp).to_csv(SD / 'exp5_site_46z_vs_24z.csv', index=False)

    # Update Fleet row in portfolio_trajectory_summary.csv so ED10c & prose share exact K_RAW=0.9408 opportunity cost (10.5..30.8 Mt)!
    pts = pd.read_csv(V39 / 'report/portfolio_trajectory_summary.csv')
    fl_bw = pbw[pbw.tag == 'Fleet'].copy()
    fl_bw['ng_k'] = K_RAW * GAS_EF100 - K_RAW * 0.03 * fl_bw['MEF'] - LEAK_25
    fl_bw['opp_k_Mt'] = fl_bw['biomethane_TWh'] * (fl_bw['ng_k'] - fl_bw['net_site_GWP100_25'])
    for yr_f, gf in fl_bw.groupby('year'):
        m_fl = (pts.tag == 'Fleet') & (pts.year == yr_f)
        pts.loc[m_fl, 'net_grid_GWP100_mean'] = float(gf['ng_k'].mean())
        pts.loc[m_fl, 'annual_opp_cost_MtCO2e_mean'] = float(gf['opp_k_Mt'].mean())
    pts.to_csv(SD / 'portfolio_trajectory_summary.csv', index=False)

    # 5. Experiment Coverage Matrix (T14 / C1 minor) & B/V/C Factor Manifest (T5 / A5)
    cov_rows = [
        ('Core continental trajectories (7 portfolios)', '46 zones (30 countries)', '36 (WS01–WS36)', '2028, 2030, 2033, 2035', '6.2–653.3 TWh', '1,008 paired runs', 'Deliverable CH4 (Fleet converted at K=0.9408)'),
        ('Single-country perturbations and Top-6 5x checks', '46 zones (30 countries)', '8 stratified (WS03,06,09,11,20,23,28,33)', '2028, 2030, 2033, 2035', '0.38–442.8 TWh', '144 paired runs', 'Deliverable CH4 (>=20 MW floor for small-supply states)'),
        ('Discrete continental scale-saturation curve', '46 zones (30 countries)', '8 stratified', '2028, 2035', '10, 50, 100, 200, 350, 500, 750, 1,000 TWh', '128 paired runs', 'Deliverable CH4 at Central spatial weights'),
        ('Pure-feedstock spatial portfolios (4 streams)', '46 zones (30 countries)', '8 stratified', '2028, 2035', '44.6–272.0 TWh', '64 paired runs', 'Deliverable CH4 with RED II Annex VI Part D LCA'),
        ('Orthogonal 2x2 spatial-vs-scale matrix', '46 zones (30 countries)', '36 (WS01–WS36)', '2035', '7.3, 161.9, 447.3 TWh', '216 paired runs', 'Exact 2-factor Shapley decomposition'),
        ('Fixed-supply 2^3 mechanism factorial (B, V, C)', '46 zones (30 countries)', '8 stratified', '2028 vs 2035 corners', '447.3 TWh fixed', '64 paired runs', 'Exact 3-factor Shapley and Mobius interactions'),
        ('Operational sink-locking dispatch controls', '46 zones (30 countries)', '8 stratified', '2028, 2030, 2033, 2035', '443.2–447.3 TWh', '96 paired runs', 'No flex load, no 72-h gas derating, fixed nuclear'),
        ('Expanded monolithic 8,760-h LP validation', '46 zones (30 countries)', 'WS03, WS06, WS20', '2028, 2035', '1.1–1,000 TWh', '13 monolithic pairs', 'Exact 8,760-h benchmark for D, sinks and hydro stocks'),
        ('VOLL vs explicit 2-stage lexicographic LP', '46 zones (30 countries)', 'Top-4 EENS weathers', '2028, 2035', '443.2, 447.3 TWh', '8 two-stage pairs', 'Verifies EENS, D, avoided emissions and nodal prices'),
        ('Baseline bioenergy retirement and joint rollout', '46 zones (30 countries)', '8 stratified', '2028, 2030, 2033, 2035', '161.9–447.3 TWh', '224 paired runs', 'Evaluates ERAA bioenergy retirement and joint triage'),
        ('Forward upgrading/HP load and Delayed-VRE 2035', '46 zones (30 countries)', '8 stratified', '2028, 2035', '+0.03/+0.163 MWhe/MWh; 50% VRE', '88 paired runs', 'Tests forward load MEF and 50% slower VRE expansion'),
        ('Operational facilities (Pinerolo and Ruhleben)', '24-zone and 46-zone networks', '8 stratified', '2028, 2030, 2033, 2035', '35.8–40.8 GWh_raw/yr', '48 paired runs', 'Equal raw biogas with measured/assumed parameter split'),
        ('Flexible adequacy reserve and siting subnetwork', '24 zones (15 countries)', '36 (reserve) / 20 (siting)', '2028–2035 / 2035', '6.2–7.3 TWh (25% peaking)', '144 + 200 runs', 'Subnetwork adequacy reserve and deficit-siting benchmark'),
    ]
    pd.DataFrame(cov_rows, columns=['Experiment_module', 'Network_scope', 'Weather_sample', 'Horizons', 'Supply_scale', 'Run_count', 'Accounting_and_role']).to_csv(SD / 'experiment_coverage_matrix.csv', index=False)

    # Refresh source_manifest.json SHA-256
    manifest = {}
    for p in sorted(SD.rglob('*')):
        if p.is_file() and p.name != 'source_manifest.json':
            rel = str(p.relative_to(SD))
            manifest[rel] = {'sha256': sha256(p), 'bytes': p.stat().st_size}
    (SD / 'source_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')

    print('=== V40 -> V19_EN SYNTHESIS COMPLETE ===')
    print('Updated source_manifest files:', len(manifest))
    print('\n--- Unified Joint + Equal-Raw Rollout Cumulative (2028-2035) ---')
    print(df_roll_cum.round(2).to_string(index=False))
    print('\n--- Rollout Error Decomposition ---')
    print(pd.DataFrame(decomp_rows).round(2).to_string(index=False))
    print('\n--- Statutory RED II Annex VI Part D Feedstock Summary (2035) ---')
    print(fs_sum[fs_sum.year == 2035].round(4).to_string(index=False))


if __name__ == '__main__':
    main()
