"""Build English LaTeX tables (S1-S13) for v20_en (unified plant-gate raw ledger, Flex-CHP sensitivities & full TEA parameters)."""
from __future__ import annotations
from pathlib import Path
import json
import re
import numpy as np
import pandas as pd

V = Path(__file__).resolve().parents[1]
SD = V / 'source_data'
T = V / 'tables'
T.mkdir(parents=True, exist_ok=True)


def _math_minus_outside_dollars(s: str) -> str:
    parts = s.split('$')
    for i in range(0, len(parts), 2):
        parts[i] = re.sub(r'(^|[\s(/,{:])-(?=\d)', r'\1$-$', parts[i])
    return '$'.join(parts)


def write_table(name, headers, rows, align):
    out = [r'\begin{tabular}{' + align + '}', r'\toprule', ' & '.join(headers) + r' \\', r'\midrule']
    for r in rows:
        if r == 'MIDRULE':
            out.append(r'\midrule')
        else:
            out.append(' & '.join(_math_minus_outside_dollars(str(x)) for x in r) + r' \\')
    out += [r'\bottomrule', r'\end{tabular}']
    (T / f'{name}.tex').write_text('\n'.join(out) + '\n')


# =============================================================================
# S1 (tab:resource): Pan-European 30-Country Sustainable Biomethane & Fleet Supply (2035 Central, TWh yr^-1)
# =============================================================================
res = pd.read_csv(SD / 'resource_v39_pan_europe.csv')
r35 = res[(res.scenario == 'Central') & (res.year == 2035)].sort_values('country_code')
rows = []
for row in r35.itertuples():
    cc = 'UK' if row.country_code == 'GB' else row.country_code
    rows.append([
        f'{cc} ({row.country_name})',
        f'{row.manure_TWh:.2f}',
        f'{row.agri_residues_TWh:.2f}',
        f'{row.biowaste_sludge_TWh:.2f}',
        f'{row.sustainable_ad_TWh:.2f}',
        f'{row.sustainable_ad_TWh / 0.9408:.2f}',
        f'{row.woody_biosng_TWh:.2f}',
        f'{row.fleet_fuel_TWh:.2f}',
    ])
rows.append('MIDRULE')
for grp_lab, msk in [('EU-27 total', r35.eu27), ('Europe-30 total', np.ones(len(r35), dtype=bool))]:
    sub = r35[msk]
    rows.append([
        f'\\textbf{{{grp_lab}}}',
        f'\\textbf{{{sub.manure_TWh.sum():.2f}}}',
        f'\\textbf{{{sub.agri_residues_TWh.sum():.2f}}}',
        f'\\textbf{{{sub.biowaste_sludge_TWh.sum():.2f}}}',
        f'\\textbf{{{sub.sustainable_ad_TWh.sum():.2f}}}',
        f'\\textbf{{{sub.sustainable_ad_TWh.sum() / 0.9408:.2f}}}',
        f'\\textbf{{{sub.woody_biosng_TWh.sum():.2f}}}',
        f'\\textbf{{{sub.fleet_fuel_TWh.sum():.2f}}}',
    ])
write_table(
    'resource_table',
    ['Country', 'Manure', 'Agri. res.', 'Biowaste', 'Deliv. AD', 'Raw AD', 'Deliv. SNG', '2023 fleet raw'],
    rows, 'lrrrrrrr'
)

# =============================================================================
# S2 (tab:overlap): ERAA 2025 Bioenergy Overlap Audit & Fleet Retirement vs Addition Counterfactuals (Closes P0 A.1)
# =============================================================================
ov = pd.read_csv(SD / 'eraa_bio_overlap_audit.csv')
fl_cf = pd.read_csv(SD / 'exp2_fleet_counterfactual_summary.csv')
ov_rows = []
tag_labels = [
    ('Fleet_Removal_Reanchored_36w', '100\\% retirement, warm-start hydro (36w primary)'),
    ('Fleet_Removal_Reanchored', '100\\% retirement, re-solved hydro (8w)'),
    ('Fleet_Removal_FixedAnchors', '100\\% removal, fixed hydro (8w)'),
    ('Fleet_CappedBio_Removal', 'Country-capped ERAA bio removal (8w)'),
    ('Fleet_Incremental_Addition_8w', '0\\% overlap incremental addition (8w)'),
]
for yr in [2028, 2030, 2033, 2035]:
    ovy = ov[ov.year == yr]
    sb_sum = ovy['eraa_small_biomass_TWh_e'].sum()
    bf_sum = ovy['eraa_dispatchable_biofuel_avail_TWh_e'].sum()
    cap_sum = ovy['capped_bio_overlap_TWh_e'].sum()
    for t_key, t_lab in tag_labels:
        r_cf = fl_cf[(fl_cf.tag == t_key) & (fl_cf.year == yr)].iloc[0]
        net_s = float(r_cf.avoided_GWP100 - 0.0486)
        ov_rows.append([
            yr,
            t_lab,
            f'{sb_sum:.1f} / {bf_sum:.1f}',
            f'{cap_sum:.2f}',
            f'{r_cf.D:.4f}',
            f'{r_cf.avoided_GWP100:.4f}',
            f'{net_s:+.4f}',
        ])
    if yr != 2035:
        ov_rows.append('MIDRULE')
write_table(
    'overlap_table',
    ['Year', 'Fleet counterfactual regime', 'ERAA SmBio/Biofuel', 'Max overlap', 'Mean $D$', 'Mean $a$', 'Energy net'],
    ov_rows, 'rlrrrrr'
)

# =============================================================================
# S3 (tab:factorial): 46-Zone Fixed-2035-Supply 2^3 Mechanism Factorial Summary
# =============================================================================
m = pd.read_csv(SD / 'mechanism_2x3_by_weather.csv')
rows = []
for key, g in m.groupby(['background_year', 'vre_year', 'price_year']):
    rows.append([
        *[int(k) for k in key],
        f'{g.D.mean():.4f}',
        f'{g.D.min():.4f}--{g.D.max():.4f}',
        f'{g.avoided_GWP100.mean():.4f}',
        f'{g.s_f.mean()*100:.1f}\\%',
    ])
write_table('factorial_table', ['B', 'V', 'C', 'Mean $D$', '$D$ span', 'Mean $a$', 'Mean $s_f$'], rows, 'rrrrlrr')

# =============================================================================
# S4 (tab:validation): Expanded 13-Case Monolithic 8,760-h & Two-Stage Lexicographic LP Validation (Closes Minor A-minor-2)
# =============================================================================
mono_qa = json.loads((SD / 'monolithic_vs_monthly_anchor_qa.json').read_text())
lex_df = pd.read_csv(SD / 'exp1_lexicographic_vs_voll.csv')
val_rows = []
mono_name_map = {
    'Legacy15_FoodWaste': 'Municipal food waste (15-nation)',
    'Fleet': 'Existing biogas fleet',
    'PL': 'Poland (PL)', 'DE': 'Germany (DE)', 'FR': 'France (FR)', 'AT': 'Austria (AT)', 'CY': 'Cyprus (CY)',
    'Central_2028_WS06_dry': 'Central AD (2028, dry)',
    'Central_2028_WS20_wet_curt': 'Central AD (2028, wet)',
    'Central_2035_WS03_median': 'Central AD (2035, median)',
    'Central_2035_WS20_high_curt': 'Central AD (2035, high VRE)',
    'Scale_1000TWh_2035_WS06': '1,000 TWh scale (2035)',
    'Scale1000TWh_2035_WS06': '1,000 TWh scale (2035)',
    'Fact_B2035_V2028_C2035_WS03': 'Factorial B35/V28/C35',
    'Factorial_B35_V28_C35_WS03': 'Factorial B35/V28/C35',
}
for c_rec in mono_qa['cases']:
    cname = mono_name_map.get(str(c_rec['case']), str(c_rec['case']).replace('_', ' '))
    sk_str = f"{c_rec['max_abs_sink_diff_pp']:.2f} pp" if c_rec.get('max_abs_sink_diff_pp') is not None else '---'
    hy_str = f"{c_rec['hydro_month_end_rmse_pct_cap']:.2f}\\%" if c_rec.get('hydro_month_end_rmse_pct_cap') is not None else '---'
    val_rows.append([
        cname,
        f"{c_rec['year']} WS{int(c_rec['weather']):02d}",
        f"{c_rec['biomethane_TWh']:.1f}",
        f"{c_rec['D_monolithic_8760h']:.4f}",
        f"{c_rec['D_monthly_anchored_8760h']:.4f}",
        f"{c_rec['diff']:+.4f}",
        f"{sk_str} / {hy_str}",
    ])
val_rows.append('MIDRULE')
for yr_l in [2028, 2035]:
    sub_l = lex_df[lex_df.year == yr_l]
    max_deens = float(np.abs(sub_l['diff_EENS_R0_MWh']).max())
    val_rows.append([
        f'2-stage Lex vs VOLL ($n={len(sub_l)}$)',
        f'{yr_l} top-EENS',
        f"{443.2 if yr_l == 2028 else 447.3:.1f}",
        f"{sub_l['D_Lex'].mean():.4f}",
        f"{sub_l['D_VOLL'].mean():.4f}",
        f"{(sub_l['D_VOLL'] - sub_l['D_Lex']).mean():+.5f}",
        f"$|\\Delta\\mathrm{{EENS}}|\\le {max_deens:.4f}$ MWh",
    ])
write_table(
    'validation_table',
    ['Benchmark case', 'Horizon', 'TWh', 'Ref. $D$', 'Model $D$', '$\\Delta D$', 'Sink diff. / Hydro RMSE'],
    val_rows, 'llrrrrr'
)

# =============================================================================
# S5 (tab:sites): Operational German (Berlin Ruhleben) & Italian (Pinerolo) Plants (24z + 46z cross-check)
# =============================================================================
sy = pd.read_csv(SD / 'site52/site_year.csv')
it_t = pd.read_csv(SD / 'site52/pinerolo_thresholds.csv')
de_t = pd.read_csv(SD / 'site52/ruhleben_thresholds.csv')
s46_cmp = pd.read_csv(SD / 'exp5_site_46z_vs_24z.csv').set_index(['site', 'year'])
site_rows = []
for st_k, st_name, z_code in [('Pinerolo', 'Pinerolo (Italy)', 'ITN1'), ('Ruhleben', 'Berlin Ruhleben (Germany)', 'DE00')]:
    for yr in [2028, 2035]:
        gs = sy[(sy.site == st_k) & (sy.year == yr)]
        d24_str = f'{gs.D.mean():.3f} ({gs.D.min():.3f}--{gs.D.max():.3f})'
        d46_val = float(s46_cmp.loc[(st_k, yr), 'D_46zone'])
        mu46_val = float(s46_cmp.loc[(st_k, yr), 'mu_46zone'])
        if st_k == 'Pinerolo':
            gt = it_t[(it_t.year == yr) & (it_t.gas_basis == 'adjusted_median') &
                      np.isclose(it_t.heat_delivery_fraction, 0.85) & np.isclose(it_t.leak_grid_minus_site, 0.0)]
            q_str = f'{gt.qstar.mean()*100:.1f}\\%'
            diff_str = f'{gt.grid_minus_chp_at_q1.mean():+.3f}'
        else:
            gt0 = de_t[(de_t.year == yr) & np.isclose(de_t.h, 0.0) & np.isclose(de_t.leak_grid_minus_site, 0.0)]
            gt5 = de_t[(de_t.year == yr) & np.isclose(de_t.h, 0.5) & np.isclose(de_t.leak_grid_minus_site, 0.0)]
            q_str = f'{gt0.qstar.median()*100:.1f}\\% ({gt5.qstar.median()*100:.1f}\\%)'
            diff_str = f'{de_t[de_t.year == yr].grid_minus_chp_at_q1.median():+.3f}'
        site_rows.append([st_name, z_code, yr, d24_str, f'{d46_val:.3f} ({mu46_val:.3f})', q_str, diff_str])
write_table(
    'site_table',
    ['Facility', 'Zone', 'Year', '24-zone $D$ (span)', '46-zone $D$ ($\\mu$)', 'Parity $q^*$', 'Grid$-$CHP'],
    site_rows, 'llrlrrr'
)

# =============================================================================
# S6 (tab:scale): 2035 36-Weather Orthogonal 2x2 Spatial Composition vs Volume Scale (Homogeneous TWh_raw!)
# =============================================================================
s22 = pd.read_csv(SD / 'scale_2x2_by_weather.csv')
pair_meta = [
    ('scale_FW_to_Fleet', 'Food waste (7.8) to Fleet (161.9 TWh$_{\\rm raw}$)'),
    ('scale_FW_to_Central', 'Food waste (7.8) to Central AD (475.5 TWh$_{\\rm raw}$)'),
    ('scale_Fleet_to_Central', 'Fleet (161.9) to Central AD (475.5 TWh$_{\\rm raw}$)'),
]
rows = []
for pk, plab in pair_meta:
    sub = s22[s22.pair == pk]
    tot_c = sub.total_change.mean()
    sh_mix = 100.0 * sub.phi_mix.mean() / tot_c if abs(tot_c) > 1e-9 else 0.0
    sh_vol = 100.0 * sub.phi_total.mean() / tot_c if abs(tot_c) > 1e-9 else 0.0
    rows.append([
        plab,
        f'{sub.D_00.mean():.4f}',
        f'{sub.D_01_vol_only.mean():.4f}',
        f'{sub.D_10_mix_only.mean():.4f}',
        f'{sub.D_11_both.mean():.4f}',
        f'{sub.phi_mix.mean():+.4f} ({sh_mix:.1f}\\%)',
        f'{sub.phi_total.mean():+.4f} ({sh_vol:.1f}\\%)',
    ])
write_table('scale_table', ['Portfolio transition ($n=36$)', '$D_{00}$', '$D_{01}$ (vol.)', '$D_{10}$ (mix)', '$D_{11}$', '$\\phi_{\\rm mix}$', '$\\phi_{\\rm vol}$'],
            rows, 'lrrrrrr')

# =============================================================================
# S7 (tab:lca_fu): Closed Plant-Gate Raw-Biogas Functional-Unit Ledger & Hybrid RED II Part D + JRC LCA (Closes P0 B.1 & Minor B-minor-1)
# =============================================================================
fu_df = pd.read_csv(SD / ('functional_unit_ledger.csv' if (SD / 'functional_unit_ledger.csv').is_file() else 'functional_unit_ledger_v40.csv'))
red_df = pd.read_csv(SD / ('red_ii_part_d_lca.csv' if (SD / 'red_ii_part_d_lca.csv').is_file() else 'red_ii_part_d_lca_v40.csv')).set_index('feedstock_key')
fs35 = pd.read_csv(SD / 'feedstock_spatial_summary.csv')
fs35 = fs35[fs35.year == 2035].set_index('tag')
lca_rows = []
f_order = [
    ('Central_Mix', 'Europe-30 Central AD mix (60.8\\% manure)', None),
    ('Manure_Only', 'Wet livestock manure (closed digestate)', 'manure'),
    ('Agri_Only', 'Agricultural crop residues and straw', 'agri_residues'),
    ('Biowaste_Only', 'Municipal biowaste and sewage sludge', 'biowaste_sludge'),
    ('WoodyBioSNG_Only', 'Woody residues (catalytic Bio-SNG)', 'woody_biosng'),
]
for tg, flab, rk in f_order:
    rf = fs35.loc[tg]
    u_raw = float(rf['energy_stage_site_net_25'] - rf['full_lca_site_net_25'])
    if rk is not None:
        esca_v = float(red_df.loc[rk, 'e_sca_statutory_g_MJ'])
        etd_v = float(red_df.loc[rk, 'e_td_statutory_g_MJ'])
        eeng_v = float(red_df.loc[rk, 'e_eng_td_g_MJ'] + red_df.loc[rk, 'e_eng_proc_ex_elec_leak_g_MJ'])
        esca_s = f'{esca_v:.1f}, {etd_v:.1f} / {eeng_v:+.1f}'
    else:
        # 2035 Central AD shares: 60.82% manure, 29.21% agri_residues, 9.97% biowaste_sludge
        w_m, w_a, w_b = 272.04 / 447.33, 130.67 / 447.33, 44.62 / 447.33
        esca_m = w_m * float(red_df.loc['manure', 'e_sca_statutory_g_MJ'])
        etd_m = w_m * float(red_df.loc['manure', 'e_td_statutory_g_MJ']) + w_b * float(red_df.loc['biowaste_sludge', 'e_td_statutory_g_MJ'])
        eeng_m = (
            w_m * float(red_df.loc['manure', 'e_eng_td_g_MJ'] + red_df.loc['manure', 'e_eng_proc_ex_elec_leak_g_MJ']) +
            w_a * float(red_df.loc['agri_residues', 'e_eng_td_g_MJ'] + red_df.loc['agri_residues', 'e_eng_proc_ex_elec_leak_g_MJ']) +
            w_b * float(red_df.loc['biowaste_sludge', 'e_eng_td_g_MJ'] + red_df.loc['biowaste_sludge', 'e_eng_proc_ex_elec_leak_g_MJ'])
        )
        esca_s = f'{esca_m:.1f}, {etd_m:.1f} / {eeng_m:+.1f}'
    lca_rows.append([
        flab,
        f"{rf['biomethane_TWh']:.1f} ({rf['deliverable_biomethane_TWh']:.1f})",
        esca_s,
        f'{u_raw:+.3f}',
        f"{rf['energy_stage_site_net_25']:+.3f} / {rf['full_lca_site_net_25']:+.3f}",
        f"{rf['energy_stage_grid_net_25']:+.3f} / {rf['full_lca_grid_net_25']:+.3f}",
        f"{rf['opp_cost_grid_minus_site']:+.3f}",
    ])
lca_rows.append('MIDRULE')
fu_label_map = {
    'Existing Biogas Fleet (2023 observed, retirement counterfactual)': 'Existing biogas fleet (2023 retirement)',
    'Illustrative Transition Ramp (2028 -> 2035 annual range)': 'Illustrative ramp (2035 endpoint)',
}
for r_fu in fu_df.itertuples():
    raw_p = str(r_fu.portfolio).replace('_', ' ')
    pname = fu_label_map.get(raw_p, raw_p.replace('->', '$\\to$'))
    if 'Existing biogas fleet' in pname:
        gross_str = f'Gross: {r_fu.plant_gate_raw_biogas_TWh / 0.995:.1f}$^*$'
    else:
        gross_str = f'Gross: {r_fu.gross_digester_biogas_TWh:.1f}'
    lca_rows.append([
        pname,
        f'{r_fu.plant_gate_raw_biogas_TWh:.2f} ({r_fu.route2_deliverable_biomethane_TWh:.2f})',
        gross_str,
        '$K=0.9408$',
        f'El: {r_fu.route1_onsite_electricity_TWh_e:.2f} TWh$_e$',
        f'Heat: {r_fu.route1_max_recoverable_heat_TWh_th:.1f} TWh$_{{\\rm th}}$',
        f'Upg: {r_fu.route2_upgrading_electricity_load_TWh_e:.2f} TWh$_e$',
    ])
write_table(
    'lca_fu_table',
    ['Feedstock stream or closed raw-biogas ledger', 'Raw (Deliv.) TWh', 'Stat. / Eng. (g MJ$^{-1}$)', '$u_{\\rm raw}$ (t/MWh)', 'Site En./LCA', 'Grid En./LCA', 'Grid$-$Site'],
    lca_rows, 'lrrrrrr'
)

# =============================================================================
# S8 (tab:sens_v40): Forward Upgrading/HP Load (Mean & Single-Run Max) & Slow-VRE 2035 (Closes Minor B-minor-2 & C-minor-1)
# =============================================================================
ld_df = pd.read_csv(SD / 'exp5_explicit_load_vs_proxy.csv')
sv_df = pd.read_csv(SD / 'exp6_slow_vre_2035.csv')
pbw = pd.read_csv(SD / 'portfolios_by_weather.csv')
rep_w = [3, 6, 9, 11, 20, 23, 28, 33]
pbw8 = pbw[pbw.weather.isin(rep_w)]
sens_rows = []
ld_labels = [
    ('Explicit_UpgLoad_Central', 'Central upgrading load ($+0.03$ MWh$_e$/MWh$_{\\rm CH_4}$)'),
    ('Explicit_UpgLoad_FleetRaw', 'Fleet raw upgrading load ($+0.0282$ MWh$_e$/MWh$_{\\rm raw}$)'),
    ('Explicit_HPLoad_Central', 'Central COP-3 heat-pump load (2028, 2035)'),
]
for t_k, t_l in ld_labels:
    sub_ld = ld_df[ld_df.tag == t_k]
    for yr_s in sorted(sub_ld.year.unique()):
        sy_ld = sub_ld[sub_ld.year == yr_s]
        mean_dp = float(np.abs(sy_ld['delta_grid_penalty_t_per_MWh'].mean()))
        max_dp = float(np.abs(sy_ld['delta_grid_penalty_t_per_MWh']).max())
        sens_rows.append([
            t_l,
            yr_s,
            f"{sy_ld['added_el_TWh'].mean():.2f} TWh$_e$",
            f"{sy_ld['MEF_reverse_proxy'].mean():.4f}",
            f"{sy_ld['MEF_explicit_load'].mean():.4f}",
            f"{sy_ld['diff_MEF'].mean():+.4f}",
            f"{mean_dp:.4f} (max {max_dp:.4f})",
        ])
sens_rows.append('MIDRULE')
for sv_tag, sv_lab in [
    ('Central_SlowVRE_2035', 'Slower 2035 VRE (50\\% growth): Central ($475.5$ TWh)'),
    ('FleetRet_SlowVRE_2035', 'Slower 2035 VRE (50\\% growth): Fleet ret. ($161.9$ TWh)'),
]:
    g_sv = sv_df[sv_df.tag == sv_tag]
    if len(g_sv):
        n_pos_sv = int((g_sv['net_site_energy_25'] > 0).sum())
        opp_sv = float(g_sv['opp_cost_equal_raw_25'].mean())
        base_d_same = float(g_sv['D_same_dose_base_2035'].mean())
        sens_rows.append([
            sv_lab,
            2035,
            f"{g_sv['biomethane_TWh'].mean():.1f} TWh",
            f"Base $D={base_d_same:.3f}$",
            f"Slow $D={g_sv['D'].mean():.3f}$",
            f"Site: {g_sv['net_site_energy_25'].mean():+.3f} ({n_pos_sv}/8$>$0)",
            f"Grid$-$Site: +{opp_sv:.3f}",
        ])
if (SD / 'flex_chp_summary.csv').is_file():
    flx_s = pd.read_csv(SD / 'flex_chp_summary.csv')
    flx35 = flx_s[flx_s.year == 2035].set_index('tag')
    sens_rows.append('MIDRULE')
    for ftag, flab in [
        ('Fleet_Flex_2x_24h', 'Price-responsive Flex-CHP: Fleet 2$\\times$ / 24 h'),
        ('Fleet_Flex_3x_48h', 'Price-responsive Flex-CHP: Fleet 3$\\times$ / 48 h'),
        ('Fleet_Flex_4x_168h', 'Price-responsive Flex-CHP: Fleet 4$\\times$ / 168 h'),
        ('Central_Flex_2x_24h', 'Price-responsive Flex-CHP: Central 2$\\times$ / 24 h'),
        ('Central_Flex_3x_48h', 'Price-responsive Flex-CHP: Central 3$\\times$ / 48 h'),
        ('Central_Flex_4x_168h', 'Price-responsive Flex-CHP: Central 4$\\times$ / 168 h'),
        ('DE_Fleet_Flex_2x_24h', 'Price-responsive Flex-CHP: Germany DE00 2$\\times$ / 24 h'),
        ('DE_Fleet_Flex_3x_48h', 'Price-responsive Flex-CHP: Germany DE00 3$\\times$ / 48 h'),
    ]:
        if ftag in flx35.index:
            rf = flx35.loc[ftag]
            n_pos_f = int(rf['n_weathers'] - rf['n_neg_weathers'])
            sens_rows.append([
                flab,
                2035,
                f"{rf['biomethane_TWh']:.1f} TWh",
                f"Base $D={rf['D_baseload']:.3f}$",
                f"Flex $D={rf['D']:.3f}$",
                f"Site: {rf['net_site_flex_25']:+.3f} ({n_pos_f}/8$>$0)",
                f"Grid$-$Flex: +{rf['grid_minus_flex_25']:.3f}",
            ])
write_table(
    'sens_v40_table',
    ['Sensitivity test ($n=8$ weathers)', 'Year', 'Perturbation', 'Baseline', 'Modified', 'Diff. / Site sign', '$|\\Delta|$ mean (max) / Lead'],
    sens_rows, 'lrlrrrr'
)

# =============================================================================
# S9 (tab:tea_params): Underlying Techno-Economic Parameters, Indexation & Sources
# =============================================================================
tea_rows = [
    ['Discount rate (WACC) and lifetimes', '7.0\\% (4--10\\%); 25 yr CHP/heat, 20 yr stations', 'Real EUR$_{2024}$ via EA20 HICP (2016: 1.258; 2019: 1.203; 2020: 1.200; 2021: 1.170; 2025: 0.979)', r'Eurostat HICP; DEA\citep{DEATechnology2026}'],
    ['Plant-gate raw biogas production', '66.0 EUR$_{2021}$/MWh$_{\\rm CH_4}$-eq (72.64 EUR$_{2024}$/MWh$_{\\rm raw}$)', 'Common to Routes 1--3; 84 total biomethane gate minus 18 upgrading ($K=0.9408$); cross-plant average', r'BIP TF4.2\citep{BIP2023TF4} (pp.~15, 42--44)'],
    ['Biogas upgrading (Routes 2--3)', '18.0 EUR$_{2021}$/MWh$_{\\rm CH_4}$ (10 cap. + 8 op.; 19.81/MWh$_{\\rm raw}$)', 'BIP TF4.2 Size Cat.~2; empirical OPEX includes external energy; total gate 92.45/MWh$_{\\rm raw}$', r'BIP TF4.2\citep{BIP2023TF4} (pp.~15, 42--44)'],
    ['On-site biogas CHP CAPEX and FOM', '1,132.7 kEUR/MW$_e$; 11.61 kEUR/MW$_e$-yr', '25 yr at 7\\% WACC; 5.44 EUR/MWh$_{\\rm raw}$ annualized at 8,000 FLH yr$^{-1}$; sunk/retrofit cases in Table~\\ref{tab:econ_lenses}', r'Danish Energy Agency\citep{DEATechnology2026}'],
    ['On-site biogas CHP variable O\\&M', '6.45 EUR/MWh$_e$ (2.58 EUR/MWh$_{\\rm raw}$)', 'At $\\eta_e=0.40$; total pre-offset Route 1 cost 80.66 EUR/MWh$_{\\rm raw}$ (72.64 + 8.02)', r'Danish Energy Agency\citep{DEATechnology2026}'],
    ['Route 1 LP electricity system value', '17.37, 20.04, 21.16, 20.10 EUR/MWh$_{\\rm raw}$ (2028--35)', 'Exact LP ex-ETS, ex-scarcity net value (resource savings + flex-load utility, $n=8$); all 4 lenses in Table~\\ref{tab:econ_lenses}', r'46-zone LP; ERAA\citep{ENTSOE2025ERAAMethodology}'],
    ['Grid-injection all-in fee', '5.0 EUR$_{2019}$ (6.02 EUR$_{2024}$/MWh$_{\\rm CH_4}$; 5.66/MWh$_{\\rm raw}$)', 'Range 3--7 EUR$_{2019}$/MWh; pre-fuel Route 2 cost 98.11 EUR/MWh$_{\\rm raw}$ (incl. compression)', r'BIP TF4.2\citep{BIP2023TF4} (Navigant 2019)'],
    ['Digester-heat boiler / HP proxy (sens.)', '+0.32 (boiler) / +1.71 (COP-3 HP) EUR/MWh$_{\\rm raw}$', 'DEA 2026 industrial heat (0.5--5 MW$_{\\rm th}$, EUR$_{2025}\\to$EUR$_{2024}$, 8,000 h) plus +2.45--2.75 HP elec.', r'DEA Process Heat\citep{DEA2026ProcessHeat}; SEAI\citep{SEAI2019AD}'],
    ['Rural gathering surcharge (stress)', '+20.0 EUR/MWh$_{\\rm CH_4}$ (+18.82 EUR/MWh$_{\\rm raw}$)', 'Conservative stress bound (16.3 kEUR/(Nm$^3$/h) at 8,000 h vs French 4.7 kEUR benchmark $\\approx$5.8--11.5 EUR/MWh)', r'BIP TF4.4\citep{BIP2024GridInjection} (pp.~9, 13--15)'],
    ['CNG refuelling station and compr.', '94.34 EUR/annual-MWh (11.74 fixed + 3.00 elec.)', '20 yr, 7\\% WACC, 3\\% FOM; 0.03 MWh$_e$/MWh$_{\\rm CH_4}$ at 100 EUR/MWh$_e$ (13.86/MWh$_{\\rm raw}$)', r'IEA Task 37\citep{Ammenberg2021IEAT37}'],
    ['LNG liquefaction and station', '14.04 liq. + 7.82 station (21.86 EUR/MWh$_{\\rm CH_4}$)', 'Liquefaction 9--15 EUR$_{2021}$/MWh all-in; station 62.90 EUR/annual-MWh (20.57/MWh$_{\\rm raw}$)', r'BIP TF4.2\citep{BIP2023TF4}; IEA T37\citep{Ammenberg2021IEAT37}'],
    ['Displaced natural gas price', '32.43, 34.62, 36.75, 38.17 EUR/MWh$_{\\rm LHV}$', '2028--2035 wholesale commodity prices (pre-tax, ETS carbon excluded from cost)', r'ENTSO-E ERAA 2025\citep{ENTSOE2025ERAAMethodology}'],
    ['Displaced road diesel proxy', '63.92, 65.72, 68.41, 70.21 EUR/MWh$_{\\rm LHV}$', 'ERAA Light oil commodity price; 0.7956 MWh$_{\\rm diesel}$/MWh$_{\\rm CNG}$ TTW parity', r'ERAA 2025; JEC v5\citep{JEC2020}'],
    ['Benchmark scarcity cost (VOLL)', '12,240 EUR/MWh (Extended Data Fig.~3c only)', 'German Member State VOLL benchmark; applied only to adequacy unserved energy', r'ACER (2023), Annex I\citep{ACER2023Security}'],
]
write_table(
    'tea_params_table',
    ['Parameter', 'Central value (EUR$_{2024}$)', 'Indexation, range and boundary basis', 'Source'],
    tea_rows,
    r'>{\raggedright\arraybackslash}p{35mm}>{\raggedright\arraybackslash}p{44mm}>{\raggedright\arraybackslash}p{51mm}>{\raggedright\arraybackslash}p{32mm}'
)

# =============================================================================
# S10 (tab:cost): Pan-European Central Pathway Net Costs & Energy-Stage vs Full-LCA AAC
# =============================================================================
R57 = SD / 'review57'
ps = pd.read_csv(SD / 'portfolio_trajectory_summary.csv')
cc = pd.read_csv(SD / 'cost_components.csv')
pe57 = pd.read_csv(R57 / 'power_economics_summary.csv')
s10_add = pd.read_csv(R57 / 'original_S10_full_LCA_addendum.csv')
pe_sys8 = pe57[(pe57.portfolio == 'Central_gate') & (pe57.asset == 'new_engine') &
               (pe57.valuation == 'system_ex_ETS_ex_scarcity')].set_index('year')
pc = ps[ps.tag == 'Central'].sort_values('year')
cost_rows = []
for row in pc.itertuples():
    y = int(row.year)
    r_p8 = pe_sys8.loc[y]
    c_grid = cc[(cc.year == y) & (cc.use == 'Grid injection')].iloc[0]
    s_g = s10_add[(s10_add.year == y) & (s10_add.pathway == 'Grid injection')].iloc[0]
    s_c = s10_add[(s10_add.year == y) & (s10_add.pathway == 'CNG truck (vs diesel)')].iloc[0]
    s_l = s10_add[(s10_add.year == y) & (s10_add.pathway == 'LNG truck (vs diesel)')].iloc[0]
    rur_nc = float(s_g.net_cost) + 20.0 * 0.9408
    entries_y = [
        ('On-site power (LP ex-scarcity, $n=8$)', float(r_p8.net_cost), float(r_p8.A), float(r_p8.A_full),
         f'{float(r_p8.cost_energy):.0f}' if pd.notna(r_p8.cost_energy) else '---', f'{float(r_p8.cost_full_LCA):.0f}'),
        ('Gas-grid injection ($K=0.9408$, $n=36$)', float(s_g.net_cost), float(s_g.A), float(s_g.A_full),
         f'{float(s_g.cost_energy):.0f}', f'{float(s_g.cost_full_LCA):.0f}'),
        ('Gas-grid (+20 EUR/MWh$_{\\rm CH_4}$ stress)', rur_nc, float(s_g.A), float(s_g.A_full),
         f'{rur_nc / float(s_g.A):.0f}', f'{rur_nc / float(s_g.A_full):.0f}'),
        ('CNG truck vs road diesel ($K=0.9408$)', float(s_c.net_cost), float(s_c.A), float(s_c.A_full),
         f'{float(s_c.cost_energy):.0f}', f'{float(s_c.cost_full_LCA):.0f}'),
        ('LNG truck vs road diesel ($K=0.9408$)', float(s_l.net_cost), float(s_l.A), float(s_l.A_full),
         f'{float(s_l.cost_energy):.0f}', f'{float(s_l.cost_full_LCA):.0f}'),
    ]
    for plab, nc, a_en, a_fu, aac_en, aac_fu in entries_y:
        cost_rows.append([y, plab, f'{nc:.1f}', f'{a_en:+.4f}', aac_en, f'{a_fu:+.4f}', aac_fu])
write_table(
    'cost_table',
    ['Year', 'Pathway (per MWh$_{\\rm raw}$)', 'Net cost', 'Energy $A$', 'Energy EUR/t', 'Full-LCA $A$', 'Full-LCA EUR/t'],
    cost_rows, 'rlrrrrr'
)

# =============================================================================
# S10 (tab:rollout_decomp): Coupled Simultaneous 2028-2035 Rollout, Direct 8w vs 36w Calibrated & 50% Access LP Check
# =============================================================================
dc_df = pd.read_csv(SD / 'rollout_error_decomposition.csv').set_index('portfolio_basis')
v50_df = pd.read_csv(SD / 'exp_50pct_access_lp_validation.csv')
roll_rows = []
basis_labels = [
    ('Existing_Biogas_Fleet', 'Existing fleet retirement (161.9 TWh$_{\\rm raw}$/yr)'),
    ('Gradual_Transition_Ramp', 'Illustrative raw ramp (161.9$\\to$475.5 TWh$_{\\rm raw}$/yr)'),
    ('PanEurope_Central_AD', 'Technical AD ceiling (471.1$\\to$475.5 TWh$_{\\rm raw}$/yr)'),
]
for b_key, b_lab in basis_labels:
    r_d = dc_df.loc[b_key]
    extra_note = f" (0\\% ovlp: +{r_d['zero_overlap_addition_gain_Mt']:.1f})" if pd.notna(r_d['zero_overlap_addition_gain_Mt']) else ''
    roll_rows.append([
        b_lab,
        f"{r_d['cumulative_raw_fuel_TWh']:.0f} ({r_d['cumulative_deliverable_CH4_TWh']:.0f})",
        f"+{r_d['direct_8w_gain_over_power_Mt']:.1f}",
        f"{r_d['calibrated_36w_power_Mt']:.1f}",
        f"{r_d['calibrated_36w_triage_Mt']:.1f}",
        f"{r_d['calibrated_36w_grid_Mt']:.1f}",
        f"\\textbf{{+{r_d['calibrated_36w_gain_over_power_Mt']:.1f}}} (+{r_d['calibrated_36w_gain_over_triage_Mt']:.1f}){extra_note}",
    ])
roll_rows.append('MIDRULE')
for q_chk in [1.00, 0.75]:
    sub50 = v50_df[np.isclose(v50_df.q_fossil_share, q_chk)].set_index('year')
    all_y = list(range(2028, 2036))
    lp_cum = sum(float(np.interp(y, [2028, 2030, 2033, 2035], [sub50.loc[yr, 'coupled_lp_50pct_Mt'] for yr in [2028, 2030, 2033, 2035]])) for y in all_y)
    mx_cum = sum(float(np.interp(y, [2028, 2030, 2033, 2035], [sub50.loc[yr, 'linear_mix_50pct_Mt'] for yr in [2028, 2030, 2033, 2035]])) for y in all_y)
    roll_rows.append([
        f'50\\% access benchmark: Ramp ($q={q_chk:.2f}$, 8w)',
        '2,550 (1,200 grid)',
        f'LP: {lp_cum:.1f}',
        f'Mix: {mx_cum:.1f}',
        f'$\\Delta$: {lp_cum - mx_cum:+.2f}',
        f'{100.0*(lp_cum - mx_cum)/max(abs(lp_cum),1e-6):+.2f}\\%',
        '46-zone LP vs linear mix',
    ])
write_table(
    'rollout_decomp_table',
    ['Supply trajectory (2028--2035)', 'Raw (Deliv.)', 'Direct 8w $\\Delta$', '36w Power', '36w Triage', '36w Grid', '36w Gain (vs Triage)'],
    roll_rows, 'lrrrrrr'
)

# =============================================================================
# S11 (tab:literature): Comparison with Representative Studies
# =============================================================================
lit_rows = [
    [r'Ruiz et al.\citep{Ruiz2019ENSPRESO}',
     'Harmonized pan-European spatial biomass potentials (JRC ENSPRESO) across manure, agricultural residues, biowaste and forestry.',
     'Couples zero-ILUC ENSPRESO potentials (475.5 TWh$_{\\rm raw}$ / 447.3 TWh$_{\\rm CH_4}$ AD) directly to 46-zone hourly paired dispatch across 36 weather years.'],
    [r'Millinger et al.\citep{Biomass2025Diversity}',
     'Long-horizon European cross-sectoral capacity optimization for scarce biogenic carbon and firm bioelectricity.',
     'Resolves 2028--2035 hourly average incremental displacement, 36-weather dispersion, continental nonlinear saturation and co-product parity bounds.'],
    [r'Negro et al.\citep{negro2025}',
     'Measured Pinerolo cogeneration and upgrading performance with static 2030 electricity mixes and heat thresholds.',
     'Couples 24-zone and 46-zone hourly paired dispatch, fixed-supply Shapley attribution and 2035 Pinerolo plus Berlin Ruhleben plant benchmarks.'],
    [r'Styles et al.\citep{Styles2016Biogas}',
     'Consequential life-cycle comparison of manure, food-waste and agricultural digestion across power and biomethane uses.',
     'Separates national spatial lock-in from 21--61-fold volume scale across 30 countries and contrasts RED II Annex VI full-LCA balances with energy-stage opportunity costs.'],
    [r'Pasciucco et al.\citep{pasciucco2023}',
     'Sludge and biowaste co-digestion pathways under prospective average electricity and transport counterfactuals.',
     'Replaces exogenous average grid factors with endogenous 30-country thermal, flexible-load, curtailment and cross-border clearing.'],
    [r'Ardolino et al.\citep{Ardolino2018Biowaste}',
     'Plant-level environmental comparison of municipal biowaste biomethane upgrading versus combined heat and power.',
     'Unifies net-zero heat recovery, gas-grid parity $h_*$ and minimum replacement $q^*$ onto a closed plant-gate raw-biogas ($K=0.9408$) ledger across 30 nations.'],
    [r'Keogh et al.\citep{keogh2024}',
     'Consequential appraisal of biomethane grid injection, heavy-duty gas trucks and seasonal distribution limits.',
     'Couples existing-fleet retirement, upgrading electricity loads and constrained rural access across simultaneous 46-zone 2028--2035 rollouts.'],
    [r'Bedoić et al.\citep{bedoi2020}',
     'Post-tariff transition strategies across continuous cogeneration, flexible power, upgrading and industrial heat.',
     'Links site-captured nodal price divergence and thermodynamic peaking ceilings to endogenous non-fossil sink substitution across 46 market zones.'],
    [r'Patterson et al.\citep{patterson2011}',
     'Regional life-cycle comparison of biogas infrastructure across cogeneration, transport fuel and heat supply.',
     r'Maps $30\times 30$ cross-border thermal spillovers and contrasts eastern European coal/gas pockets against clean western/Nordic hubs.']
]
write_table('literature_table', ['Study', 'Prior scope', 'Incremental contribution of this study'], lit_rows,
            r'>{\raggedright\arraybackslash}p{31mm}>{\raggedright\arraybackslash}p{58mm}>{\raggedright\arraybackslash}p{72mm}')

# =============================================================================
# S12 (tab:coverage): Complete Experimental Design & Simulation Coverage Matrix (Closes Minor C-minor-2)
# =============================================================================
def _tex_clean(s: str) -> str:
    s = str(s).replace('–', '--').replace(' & ', ' and ').replace('&', ' and ').replace('%', r'\%').replace('2^3', '$2^3$').replace('>=', '$\\ge$')
    s = s.replace('CH4', 'CH$_4$').replace('MWhe', 'MWh$_e$').replace('GWh_raw', 'GWh$_{\\rm raw}$')
    s = s.replace('Rret_DE', 'R$_{\\rm ret,DE}$').replace('Rret', 'R$_{\\rm ret}$')
    s = re.sub(r'([A-Z0-9]{2}),(?=[0-9]{2}\b)', r'\1, ', s)
    return s

cov_df = pd.read_csv(SD / 'experiment_coverage_matrix.csv')
cov_rows = []
for r_c in cov_df.itertuples():
    cov_rows.append([
        _tex_clean(r_c.Experiment_module),
        _tex_clean(r_c.Network_scope),
        _tex_clean(r_c.Weather_sample),
        _tex_clean(r_c.Horizons),
        _tex_clean(r_c.Run_count),
        _tex_clean(r_c.Accounting_and_role),
    ])
# Append coupled thermodynamic, import, economic and flow-profile sensitivity modules
cov_rows.extend([
    ['Digester parasitic heat and common gross-gas boundaries', '46 zones (30 countries)', '8 stratified (WS03--33)', '2028--2035 (4)', '768 annual runs (12-month LP)', 'Coupled 12/15\\% self-heat and COP-3 HP loads; Fleet, Central gate/gross, Ramp'],
    ['46-zone gas-linked external import pricing', '46 zones (30 countries)', 'All 36 (1982--2017)', '2035 (1)', '36 anchors + 72 annual runs', '175.89 vs 100 EUR MWh$^{-1}$ imports; tests 36/36 net-warming boundary (33/36)'],
    ['Multi-lens LP system valuation and sunk-CHP choice', '46 zones (30 countries)', '8 stratified (WS03--33)', '2028--2035 (4)', 'Objective audit on 768 runs', 'Ex-ETS resource, flex utility, scarcity penalty, wholesale rev.; sunk/retrofit CHP'],
    ['Delivery-retention and methane-fate stress scan', '46 zones + mass ledger', '8 stratified (WS03--33)', '2035 (1)', '336 annual runs + 1,200 cells', 'Retention 96--100\\% $\\times$ unburned $\\alpha$ 0--100\\% $\\times$ $\\lambda$ overlap (GWP$_{100/20}$)'],
    ['Flat baseload vs 480-h operational flow profile', '46 zones (30 countries)', '8 stratified (WS03--33)', '2028, 2035 (2)', '32 paired annual runs (Central, Fleet)', 'Tests sensitivity of $D$ and $A$ to hourly biogas flow-profile modulation'],
])
write_table(
    'coverage_table',
    ['Experiment module', 'Network', 'Weathers', 'Horizons', 'Baselines and evaluations', 'Accounting and analytical role'],
    cov_rows,
    r'>{\raggedright\arraybackslash}p{32mm}>{\raggedright\arraybackslash}p{20mm}>{\raggedright\arraybackslash}p{23mm}>{\raggedright\arraybackslash}p{18mm}>{\raggedright\arraybackslash}p{29mm}>{\raggedright\arraybackslash}p{34mm}'
)

# =============================================================================
# S14 (tab:heat_boundary): Digester Parasitic Heating, Unified Gross Gas, h*, q* & Paired 8w Rollout
# =============================================================================
hsum57 = pd.read_csv(R57 / 'heat_summary.csv')
rc57 = pd.read_csv(R57 / 'rollout_cumulative_summary.csv')
heat_rows = []
hmode_names = {
    'self12': 'Self-heat 12\\% fuel', 'self15': 'Self-heat 15\\% fuel',
    'hp12': 'COP-3 HP (12\\% eq.)', 'hp15': 'COP-3 HP (15\\% eq.)',
    'self_heat15': 'Self-heat ($H/S=15\\%$)', 'hp_heat15': 'COP-3 HP ($H/S=15\\%$)',
}
p_names57 = {'Fleet': 'Existing fleet', 'Central_gate': 'Central (gate raw)', 'Central_gross': 'Central (common gross)'}
for pk in ['Fleet', 'Central_gate', 'Central_gross']:
    for hk in ['self12', 'self15', 'hp12', 'hp15', 'self_heat15', 'hp_heat15']:
        sub = hsum57[(hsum57.year == 2035) & (hsum57.portfolio == pk) & (hsum57.heat_mode == hk)]
        if len(sub):
            r = sub.iloc[0]
            heat_rows.append([
                f'{p_names57[pk]} (2035): {hmode_names[hk]}',
                f'{r.raw_TWh:.1f}', f'{r.delivered_TWh:.1f}', f'{r.grid_load_TWh:.2f}',
                f'{r.gap:+.4f}', f'{r.h_star*100:.1f}\\%', f'{r.q_star*100:.1f}\\%',
            ])
heat_rows.append('MIDRULE')
for yr_h in [2028, 2030, 2033, 2035]:
    for hk in ['self15', 'hp15']:
        r = hsum57[(hsum57.year == yr_h) & (hsum57.portfolio == 'Fleet') & (hsum57.heat_mode == hk)].iloc[0]
        heat_rows.append([
            f'Existing fleet ({yr_h}): {hmode_names[hk]}',
            f'{r.raw_TWh:.1f}', f'{r.delivered_TWh:.1f}', f'{r.grid_load_TWh:.2f}',
            f'{r.gap:+.4f}', f'{r.h_star*100:.1f}\\%', f'{r.q_star*100:.1f}\\%',
        ])
heat_rows.append('MIDRULE')
for pk, plab in [('Fleet', 'Existing fleet (2028--35)'), ('Ramp_gate', 'Ramp gate raw (2028--35)'), ('Ramp_gross', 'Ramp common gross (2028--35)')]:
    for hk, hlab in [('legacy', 'No added heat'), ('self15', 'Self-heat 15\\%'), ('hp15', 'COP-3 HP 15\\%')]:
        r = rc57[(rc57.portfolio == pk) & (rc57.heat_mode == hk)].iloc[0]
        heat_rows.append([
            f'Cumul. $n=8$ {plab}: {hlab}',
            f'Site: {r.site_Mt:.1f}', f'Grid: {r.grid_Mt:.1f}', '---',
            f'\\textbf{{+{r.gain_Mt:.1f} Mt}}', f'[{r.gain_min:.1f}--{r.gain_max:.1f}]', 'Mt CO$_2$e',
        ])
write_table(
    'heat_boundary_table',
    ['Boundary case ($n=8$ paired weather years)', '$S$ / Site', 'Deliv. / Grid', 'Elec. (TWh$_e$)', 'Grid$-$Power / Gain', 'Resid. $h_*$ / Span', '$q^*$ / Unit'],
    heat_rows, 'lrrrrrr'
)

# =============================================================================
# S15 (tab:imports_methane): 46-Zone Gas-Linked Imports (n=36) & K / Methane-Fate Stress Scan
# =============================================================================
imp57 = pd.read_csv(R57 / 'import_pricing_summary.csv')
meth57 = pd.read_csv(R57 / 'methane_energy_balance_summary.csv')
im_rows = []
for ens, elab in [('all36', '46-zone Europe-30 (all 36 weathers)'), ('representative8', '46-zone Europe-30 (rep. 8 weathers)')]:
    for prm, plab in [('flat', 'Flat 100 EUR/MWh imports'), ('linked', 'Gas-linked 175.9 EUR/MWh imports')]:
        r = imp57[(imp57.ensemble == ens) & (imp57.price == prm)].iloc[0]
        im_rows.append([
            f'{elab}: {plab}',
            f'{int(r.n)}',
            f'{r.D:.4f} [{r.D_min:.3f}--{r.D_max:.3f}]',
            f'{r.A:+.4f} [{r.A_min:+.4f} to {r.A_max:+.4f}]',
            f'{int(r.n_warming)}/{int(r.n)} $<0$',
            'WS19, 25, 32 $\\ge 0$' if (ens == 'all36' and prm == 'linked') else 'All negative',
        ])
im_rows.append('MIDRULE')
for ret in [0.96, 0.985, 0.99, 0.995, 1.0]:
    for ov, ov_lab in [('additional_to_lambda', 'Add. to $\\lambda$'), ('maximum_overlap', 'Max. overlap')]:
        r0 = meth57[(meth57['mode'] == 'self15') & np.isclose(meth57.grid_retention, ret) &
                    np.isclose(meth57.unburned_share_of_shrinkage, 0.0) & (meth57.lambda_interpretation == ov)].iloc[0]
        r25 = meth57[(meth57['mode'] == 'self15') & np.isclose(meth57.grid_retention, ret) &
                     np.isclose(meth57.unburned_share_of_shrinkage, 0.25) & (meth57.lambda_interpretation == ov)].iloc[0]
        r100 = meth57[(meth57['mode'] == 'self15') & np.isclose(meth57.grid_retention, ret) &
                      np.isclose(meth57.unburned_share_of_shrinkage, 1.0) & (meth57.lambda_interpretation == ov)].iloc[0]
        im_rows.append([
            f'Retention {ret*100:.1f}\\%, self15 ({ov_lab})',
            '8',
            f'GWP$_{{100}}$: {r0.gap:+.3f} / {r25.gap:+.3f} / {r100.gap:+.3f}',
            f'GWP$_{{20}}$: {r0.gap20:+.3f} / {r25.gap20:+.3f} / {r100.gap20:+.3f}',
            '$\\alpha=$ 0/25/100\\%',
            'Reversal only 96\\%/$\\alpha$=100\\%' if (ret == 0.96 and ov == 'additional_to_lambda') else 'Grid leads all',
        ])
write_table(
    'imports_methane_table',
    ['2035 Central boundary test', '$n$', 'Displacement $D$ or GWP$_{100}$ gap', 'Net abatement $A$ or GWP$_{20}$ gap', 'Sign / $\\alpha$ tier', 'Boundary note'],
    im_rows,
    r'>{\raggedright\arraybackslash}p{41mm}r>{\raggedright\arraybackslash}p{34mm}>{\raggedright\arraybackslash}p{34mm}>{\raggedright\arraybackslash}p{16mm}>{\raggedright\arraybackslash}p{25mm}'
)

# =============================================================================
# S16 (tab:econ_lenses): Multi-Lens Route 1 Valuation, Sunk-CHP Route Choice & Rural Capex Sweep
# =============================================================================
inc57 = pd.read_csv(R57 / 'incremental_route_choice_summary.csv')
rur57 = pd.read_csv(R57 / 'rural_fee_engineering_sweep.csv')
ec_rows = []
val_map = [
    ('resource_cost_only_ex_ETS', 'Route 1: Resource cost savings only (ex-ETS)'),
    ('system_ex_ETS_ex_scarcity', 'Route 1: LP system value (ex-ETS, ex-scarcity; main)'),
    ('wholesale_revenue_including_scarcity', 'Route 1: Hourly wholesale revenue (incl. scarcity/CO$_2$)'),
    ('system_ex_ETS_with_scarcity', 'Route 1: LP system value (incl. 100k EUR/MWh scarcity)'),
]
for vk, vlab in val_map:
    sub = pe57[(pe57.portfolio == 'Central_gate') & (pe57.asset == 'new_engine') & (pe57.valuation == vk)].set_index('year')
    ec_rows.append([
        vlab,
        f"{sub.loc[2028,'net_cost']:.1f} $\\to$ {sub.loc[2035,'net_cost']:.1f}",
        f"{sub.loc[2028,'value']:.1f} $\\to$ {sub.loc[2035,'value']:.1f}",
        f"{sub.loc[2028,'cost_energy']:.0f} / ---",
        f"{sub.loc[2028,'cost_full_LCA']:.0f} $\\to$ {sub.loc[2035,'cost_full_LCA']:.0f}",
        'Central gate, $n=8$',
    ])
ec_rows.append('MIDRULE')
ast_map = [
    ('existing_sunk_engine', 'Existing sunk CHP'),
    ('retrofit_10pct_10yr', '10\\% CHP retrofit (10 yr)'),
    ('retrofit_25pct_10yr', '25\\% CHP retrofit (10 yr)'),
    ('new_engine', 'New CHP engine'),
]
for hm, hlab in [('self15', 'Fuel 15\\%'), ('hp15', 'COP-3 HP 15\\%')]:
    for ak, alab in ast_map:
        r = inc57[(inc57.portfolio == 'Fleet') & (inc57.year == 2035) & (inc57.rural_fee_per_CH4 == 0) &
                  (inc57.heat_mode == hm) & (inc57.asset == ak)].iloc[0]
        ec_rows.append([
            f'2035 Fleet switch ({hlab}): {alab}',
            f'+{r.delta_cost:.2f} EUR/MWh',
            f'+{r.delta_abatement:.4f} t/MWh',
            f'\\textbf{{{r.incremental_cost_per_t:.1f} EUR/t}}',
            'Common $u$ cancels',
            'Below 202 EUR/t ETS',
        ])
ec_rows.append('MIDRULE')
for flh in [4000.0, 6000.0, 8000.0]:
    r_fr = rur57[np.isclose(rur57.capex_EUR_per_Nm3h, 4700.0) & np.isclose(rur57.annual_hours, flh)].iloc[0]
    ec_rows.append([
        f'Rural gathering CAPEX sweep ({int(flh):,} FLH yr$^{{-1}}$)',
        f'4.7 kEUR/(Nm$^3$/h): {r_fr.levelized_fee_EUR_per_MWh:.2f} EUR/MWh',
        f'+20 EUR/MWh $\\equiv$ {r_fr.implied_capex_for_20EUR_per_MWh/1e3:.1f} kEUR',
        '7\\% WACC, 25 yr',
        '2\\% FOM',
        r'BIP TF4.4\citep{BIP2024GridInjection} p.~14',
    ])
write_table(
    'econ_lenses_table',
    ['Economic lens, route-choice or gathering test', 'Net / $\\Delta$Cost or Tariff', 'Offset / $\\Delta A$ / Capex', 'Energy / Inc. EUR/t', 'Full-LCA EUR/t / Note', 'Scope / Benchmark'],
    ec_rows,
    r'>{\raggedright\arraybackslash}p{46mm}>{\raggedleft\arraybackslash}p{26mm}>{\raggedleft\arraybackslash}p{25mm}>{\raggedleft\arraybackslash}p{18mm}>{\raggedleft\arraybackslash}p{22mm}>{\raggedright\arraybackslash}p{21mm}'
)

sec_files = list((V / 'sections').glob('*.tex'))
if sec_files:
    texts = '\n'.join(p.read_text() for folder in ['sections', 'tables'] for p in (V / folder).glob('*.tex'))
    keys = {k.strip() for group in re.findall(r'\\cite\w*\{([^}]+)\}', texts) for k in group.split(',')}
    bib_entries = set(re.findall(r'^@\w+\{([^,\n]+),', (V / 'references_v22_en.bib').read_text(), re.M))
    missing = keys - bib_entries
    assert not missing, f'Missing bib keys: {missing}'
    print('Built English tables (S1-S16) for v22_en (cited:', len(keys), ')')
else:
    print('Built English tables (S1-S16) for v22_en')
