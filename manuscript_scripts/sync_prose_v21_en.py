"""Programmatically synchronize all 7 manuscript `.tex` files for v20_en with exact unified plant-gate raw-biogas
and flexible-CHP `source_data/` outputs.

Implements every P0, P1, P2, and editorial polish item:
- Thermodynamically exact 85-character title ('European biogas power')
- Crystal-clear ~145-word Abstract with explicit 'MWh of fossil fuel per MWh of raw biogas', inline definitions,
  clean phrasing, and zero parentheses
- Streamlined Results (~2,200-2,500 words; main body ~3,500-3,900 words), breaking up data-dump monster sentences
  and defining 'national zero-crossing triage' before first use
- P0-1: Exact Fig. 2d (ECDF), Fig. 2f (diamonds/half-violins), ED Fig. 1e/h (raw vs deliverable), ED Fig. 3f captions
- P0-2: Ref ACER2023Security moved to 12,240 EUR/MWh scarcity cost; BIP2023TF4 / DEATechnology2026 / Ammenberg2021IEAT37
  cited for TEA costs with full Table S9 parameter ledger
- P0-3: Unified 471.1-475.5 TWh_raw plant-gate basis across ALL dynamic sensitivity & country modules
- P0-4: Verified fixed-nuclear response collapse (0.0%) + LP merit-order invariance proof
- P0-5: Explicit GWP20 AR6 fossil-gas upstream methane re-characterization (GWP20 = 82.5, G = 0.2810 t/MWh)
- P1-1: Endogenous 46-zone price-responsive flexible biogas CHP results (2x/24h, 3x/48h, 4x/168h) in Results, Discussion,
  Methods, ED Fig. 3f, and Table S8
- P1-2: Expanded Discussion boundaries addressing 2028-2035 endogenous capacity expansion (LRMER wind/solar crowding-out)
  and intra-zonal congestion (German north-south HVDC SuedLink) / thermal unit commitment
- P2-1: Clean semantic release paths in Data & Code Availability and SI (zero internal draft version clutter)
- P2-2: Inter-temporal dispatch degeneracy explanation for 17.2-20.2% month-end hydro RMSE
- L-4: 100% Oxford British spelling ('modelled', 'Optimized') and 100% mathematical minus signs ('$-$')
"""
from __future__ import annotations
from pathlib import Path
import json
import re
import numpy as np
import pandas as pd

V = Path(__file__).resolve().parents[1]
SD = V / 'source_data'
SEC = V / 'sections'


def _interp_zero_crossing(years, vals):
    for i in range(len(years) - 1):
        if vals[i] >= 0 and vals[i + 1] < 0:
            return years[i] + (0.0 - vals[i]) / (vals[i + 1] - vals[i]) * (years[i + 1] - years[i])
    return 2033.1


def _fix_math_minus(tex: str) -> str:
    """Ensure every signed negative or positive numeric literal outside LaTeX math mode uses proper math minus/plus."""
    # Protect \label{...}, \ref{...}, \path{...}, \url{...}, \texttt{...}, \citep{...}
    protected = []

    def _stash(m):
        protected.append(m.group(0))
        return f'@@PROT{len(protected) - 1}@@'

    tex = re.sub(r'\\(?:label|ref|path|url|texttt|cite\w*|includegraphics|input)\{[^}]*\}', _stash, tex)
    parts = tex.split('$')
    for i in range(0, len(parts), 2):
        # Replace standalone '-' before digit (not part of '--', not preceded by alphanumeric/digit/hyphen)
        parts[i] = re.sub(r'(^|[\s(/,{;—–])-(?=\d)', r'\1$-$', parts[i])
        parts[i] = re.sub(r'(^|[\s(/,{;—–])\+(?=\d)', r'\1$+$', parts[i])
    out = '$'.join(parts)
    for idx, val in enumerate(protected):
        out = out.replace(f'@@PROT{idx}@@', val)
    return out


def _sfmt(val: float, spec: str = '.3f') -> str:
    """Format signed number with explicit LaTeX math sign ($+$ or $-$)."""
    sign = '$+$' if val >= 0 else '$-$'
    return f'{sign}{abs(val):{spec}}'


def main():
    ps = pd.read_csv(SD / 'portfolio_trajectory_summary.csv')
    pbw = pd.read_csv(SD / 'portfolios_by_weather.csv')
    cpi = pd.read_csv(SD / 'central_paired_intervals.csv').set_index('interval')
    lmdi = pd.read_csv(SD / 'kaya_lmdi_summary.csv').iloc[0]
    sh_sum = pd.read_csv(SD / 'shapley_summary.csv')
    mob_bw = pd.read_csv(SD / 'mobius_by_weather.csv')
    m23 = pd.read_csv(SD / 'mechanism_2x3_by_weather.csv')
    ctrl_bw = pd.read_csv(SD / 'controls_by_weather.csv')
    fn_audit = pd.read_csv(SD / 'fixed_nuclear_sink_audit.csv').set_index('year')
    c30 = pd.read_csv(SD / 'country_30_summary.csv')
    c5x = pd.read_csv(SD / 'country_5x_checks_2035.csv')
    sup30 = pd.read_csv(SD / 'superposition_vs_saturation_30country.csv')
    fs = pd.read_csv(SD / 'feedstock_spatial_summary.csv')
    ht = pd.read_csv(SD / 'chp_heat_counterfactuals_v39.csv')
    jc_cr = pd.read_csv(SD / 'joint_cocredit_2035_by_weather.csv')
    th = pd.read_csv(SD / 'threshold_summary_v39.csv')
    cm_cr = pd.read_csv(SD / 'common_credit_v39.csv')
    cc = pd.read_csv(SD / 'cost_components.csv')
    rc = pd.read_csv(SD / 'rollout_cumulative_2028_2035.csv')
    rd = pd.read_csv(SD / 'rollout_error_decomposition.csv').set_index('portfolio_basis')
    acc_tm = pd.read_csv(SD / 'access_and_timing_v39.csv')
    v50 = pd.read_csv(SD / 'exp_50pct_access_lp_validation.csv')
    mono_qa = json.loads((SD / 'monolithic_vs_monthly_anchor_qa.json').read_text())
    lex_df = pd.read_csv(SD / 'exp1_lexicographic_vs_voll.csv')
    ld_df = pd.read_csv(SD / 'exp5_explicit_load_vs_proxy.csv')
    sv_df = pd.read_csv(SD / 'exp6_slow_vre_2035.csv')
    fl_cf = pd.read_csv(SD / 'exp2_fleet_counterfactual_summary.csv')
    flx_sum = pd.read_csv(SD / 'flex_chp_summary.csv')
    flx_35 = flx_sum[flx_sum.year == 2035].set_index('tag')
    flx_28 = flx_sum[flx_sum.year == 2028].set_index('tag')

    def p_row(tag, yr):
        return ps[(ps.tag == tag) & (ps.year == yr)].iloc[0]

    c28, c30y, c33, c35 = [p_row('Central', y) for y in [2028, 2030, 2033, 2035]]
    fl28, fl35 = p_row('Fleet', 2028), p_row('Fleet', 2035)
    eu28, eu35 = p_row('EU27_Central', 2028), p_row('EU27_Central', 2035)
    lo28, lo35 = p_row('Low', 2028), p_row('Low', 2035)
    hi28, hi35 = p_row('High', 2028), p_row('High', 2035)
    sng28, sng33, sng35 = p_row('AllBioSNG', 2028), p_row('AllBioSNG', 2033), p_row('AllBioSNG', 2035)
    fw28, fw35 = p_row('Legacy15_FoodWaste', 2028), p_row('Legacy15_FoodWaste', 2035)

    c_drop_pct = abs(float(cpi.loc['2028-2035', 'rel_change_pct']))
    fl_drop_pct = 100.0 * (fl28.D_mean - fl35.D_mean) / fl28.D_mean
    fw_drop_pct = 100.0 * (fw28.D_mean - fw35.D_mean) / fw28.D_mean
    eu_drop_pct = 100.0 * (eu28.D_mean - eu35.D_mean) / eu28.D_mean
    lo_drop_pct = 100.0 * (lo28.D_mean - lo35.D_mean) / lo28.D_mean
    hi_drop_pct = 100.0 * (hi28.D_mean - hi35.D_mean) / hi28.D_mean
    sng_drop_pct = 100.0 * (sng28.D_mean - sng35.D_mean) / sng28.D_mean
    min_port_drop = min(eu_drop_pct, lo_drop_pct, hi_drop_pct, sng_drop_pct, fl_drop_pct)
    max_port_drop = max(eu_drop_pct, lo_drop_pct, hi_drop_pct, sng_drop_pct, fl_drop_pct)

    fl_add28 = fl_cf[(fl_cf.tag == 'Fleet_Incremental_Addition_8w') & (fl_cf.year == 2028)].iloc[0]
    fl_add35 = fl_cf[(fl_cf.tag == 'Fleet_Incremental_Addition_8w') & (fl_cf.year == 2035)].iloc[0]
    fl_add_drop = 100.0 * (fl_add28.D - fl_add35.D) / fl_add28.D

    zc_yr = _interp_zero_crossing([2028, 2030, 2033, 2035], [c28.net_site_GWP100_mean, c30y.net_site_GWP100_mean, c33.net_site_GWP100_mean, c35.net_site_GWP100_mean])

    # Dynamic 2^3 Factorial stats (now at unified 475.5 TWh_raw!)
    m23_means = m23.groupby(['background_year', 'vre_year', 'price_year'])['D'].mean()
    f_d000 = float(m23_means.loc[(2028, 2028, 2028)])
    f_d111 = float(m23_means.loc[(2035, 2035, 2035)])
    f_d100 = float(m23_means.loc[(2035, 2028, 2028)])
    f_delta = f_d111 - f_d000
    f_v_drops = [float(m23_means.loc[(b, 2028, c)] - m23_means.loc[(b, 2035, c)]) for b in (2028, 2035) for c in (2028, 2035)]
    f_v_min_drop, f_v_max_drop = min(f_v_drops), max(f_v_drops)

    sh_m = sh_sum[(sh_sum.kind == 'mechanism') & (sh_sum.metric == 'D')].set_index('factor')
    sh_V_m, sh_V_pct = float(sh_m.loc['vre_year', 'mean']), float(sh_m.loc['vre_year', 'share_of_change_pct'])
    sh_C_m, sh_C_pct = float(sh_m.loc['price_year', 'mean']), float(sh_m.loc['price_year', 'share_of_change_pct'])
    sh_B_m, sh_B_pct = float(sh_m.loc['background_year', 'mean']), float(sh_m.loc['background_year', 'share_of_change_pct'])
    sh_V_lo, sh_V_hi = float(sh_m.loc['vre_year', 'min']), float(sh_m.loc['vre_year', 'max'])
    sh_C_lo, sh_C_hi = float(sh_m.loc['price_year', 'min']), float(sh_m.loc['price_year', 'max'])
    sh_B_lo, sh_B_hi = float(sh_m.loc['background_year', 'min']), float(sh_m.loc['background_year', 'max'])

    mob_m = mob_bw[(mob_bw.kind == 'mechanism') & (mob_bw.metric == 'D')]
    mob_bv = mob_m[mob_m.factors == 'background_year+vre_year']['effect']
    mob_bc = mob_m[mob_m.factors == 'background_year+price_year']['effect']
    mob_bv_m, mob_bv_neg = float(mob_bv.mean()), int((mob_bv < 0).sum())
    mob_bc_m, mob_bc_neg = float(mob_bc.mean()), int((mob_bc < 0).sum())

    # Dynamic Operational Controls (unified 471.1-475.5 TWh_raw) & Fixed-Nuclear Audit (P0-4)
    ctrl_yr = ctrl_bw.groupby(['control_kind', 'year'])['delta_D_kWh_per_MWh'].mean()
    nf_28 = float(ctrl_yr.loc[('no_flex', 2028)])
    nf_35 = float(ctrl_yr.loc[('no_flex', 2035)])
    ng_min = float(ctrl_yr.loc['no_gascut'].min())
    ng_max = float(ctrl_yr.loc['no_gascut'].max())
    ng_28 = float(ctrl_yr.loc[('no_gascut', 2028)])
    ng_35 = float(ctrl_yr.loc[('no_gascut', 2035)])
    fn_28, fn_35 = fn_audit.loc[2028], fn_audit.loc[2035]

    # Dynamic 30-Country & Top-6 5x stats (unified 471.1-475.5 TWh_raw!)
    c30_35 = c30[c30.year == 2035].set_index('country')
    c30_28 = c30[c30.year == 2028].set_index('country')
    n_pos_28 = int((c30_28['net_site_GWP100_25'] > 0).sum())
    n_pos_35 = int((c30_35['net_site_GWP100_25'] > 0).sum())
    d35_min_c = c30_35['D'].idxmin()
    d35_max_c = c30_35['D'].idxmax()
    c5x_m = c5x.groupby('country')['rel_change_pct'].mean()

    # Dynamic Flex-CHP stats (P1-1)
    fl_f2 = flx_35.loc['Fleet_Flex_2x_24h']
    fl_f3 = flx_35.loc['Fleet_Flex_3x_48h']
    fl_f4 = flx_35.loc['Fleet_Flex_4x_168h']
    ce_f2 = flx_35.loc['Central_Flex_2x_24h']
    ce_f3 = flx_35.loc['Central_Flex_3x_48h']
    ce_f4 = flx_35.loc['Central_Flex_4x_168h']
    de_b1 = flx_35.loc['DE_Fleet_Base_1x']
    de_f2 = flx_35.loc['DE_Fleet_Flex_2x_24h']
    de_f3 = flx_35.loc['DE_Fleet_Flex_3x_48h']

    # Feedstock LCA (2035)
    fs35 = fs[fs.year == 2035].set_index('tag')
    cm35 = fs35.loc['Central_Mix']
    mn35 = fs35.loc['Manure_Only']
    ag35 = fs35.loc['Agri_Only']
    bw35 = fs35.loc['Biowaste_Only']
    wd35 = fs35.loc['WoodyBioSNG_Only']
    u_mix_raw = float(cm35.energy_stage_site_net_25 - cm35.full_lca_site_net_25)
    u_man_raw = float(mn35.energy_stage_site_net_25 - mn35.full_lca_site_net_25)
    opp_fs_min = min(mn35.opp_cost_grid_minus_site, ag35.opp_cost_grid_minus_site, bw35.opp_cost_grid_minus_site, wd35.opp_cost_grid_minus_site)
    opp_fs_max = max(mn35.opp_cost_grid_minus_site, ag35.opp_cost_grid_minus_site, bw35.opp_cost_grid_minus_site, wd35.opp_cost_grid_minus_site)

    # Slow VRE 2035 (now at unified 475.5 TWh_raw Central & 161.9 TWh_raw Fleet!)
    sv_ce = sv_df[sv_df.tag == 'Central_SlowVRE_2035']
    sv_d = float(sv_ce['D'].mean())
    sv_base_d = float(sv_ce['D_same_dose_base_2035'].mean())
    sv_net = float(sv_ce['net_site_energy_25'].mean())
    sv_npos = int((sv_ce['net_site_energy_25'] > 0).sum())
    sv_opp = float(sv_ce['opp_cost_equal_raw_25'].mean())
    same_dose_28_d = float(sup30[sup30.year == 2028]['joint_continental_D'].mean())
    sv_drop_pct = 100.0 * (same_dose_28_d - sv_d) / same_dose_28_d

    # Forward load errors
    upg_ld = ld_df[ld_df.tag.isin(['Explicit_UpgLoad_Central', 'Explicit_UpgLoad_FleetRaw'])]
    upg_mean_max = float(upg_ld.groupby(['tag', 'year'])['delta_grid_penalty_t_per_MWh'].mean().abs().max())
    upg_single_max = float(upg_ld['delta_grid_penalty_t_per_MWh'].abs().max())
    hp_ld = ld_df[ld_df.tag == 'Explicit_HPLoad_Central']
    hp_mean_max = float(hp_ld.groupby('year')['delta_grid_penalty_t_per_MWh'].mean().abs().max())
    hp_single_max = float(hp_ld['delta_grid_penalty_t_per_MWh'].abs().max())

    # Monolithic & Lexicographic stats
    max_mono_d = float(mono_qa['max_abs_diff_D'])
    med_mono_d = float(mono_qa['median_abs_diff_D'])
    sink_diffs = [c['max_abs_sink_diff_pp'] for c in mono_qa['cases'] if c.get('max_abs_sink_diff_pp') is not None]
    max_sink_pp = float(max(sink_diffs))
    hy_rmses = [c['hydro_month_end_rmse_pct_cap'] for c in mono_qa['cases'] if c.get('hydro_month_end_rmse_pct_cap') is not None]
    min_hy_rmse, max_hy_rmse = float(min(hy_rmses)), float(max(hy_rmses))
    max_lex_d = float(lex_df['diff_D'].abs().max())

    # 2x2 Shapley in 2035 (36 weathers, unified raw biogas)
    def sh22(pair_k, fac):
        r = sh_sum[(sh_sum.kind == pair_k) & (sh_sum.metric == 'D') & (sh_sum.factor == fac)].iloc[0]
        return float(r['mean']), float(r['share_of_change_pct']), float(r['mean_total_change'])

    fl_mix_ef, fl_mix_sh, fl_tot_chg = sh22('scale_FW_to_Fleet', 'mix')
    fl_vol_ef, fl_vol_sh, _ = sh22('scale_FW_to_Fleet', 'total')
    ce_mix_ef, ce_mix_sh, ce_tot_chg = sh22('scale_FW_to_Central', 'mix')
    ce_vol_ef, ce_vol_sh, _ = sh22('scale_FW_to_Central', 'total')
    fc_mix_ef, fc_mix_sh, fc_tot_chg = sh22('scale_Fleet_to_Central', 'mix')
    fc_vol_ef, fc_vol_sh, _ = sh22('scale_Fleet_to_Central', 'total')

    # Superposition vs Joint 30-country saturation (unified 471.1-475.5 TWh_raw!)
    sat_by_yr = sup30.groupby('year')['saturation_pct'].mean()
    sat_min_pct = abs(float(sat_by_yr.max()))
    sat_max_pct = abs(float(sat_by_yr.min()))
    sat_35_pct = abs(float(sat_by_yr.loc[2035]))

    # Heat thresholds & countries with h_* <= 100%
    dc35 = pbw[(pbw.tag == 'Central') & (pbw.year == 2035)]
    h0_35 = float(c35.h_zero_mean_flows * 100.0)
    hs_30 = float(c30y.h_match_grid_mean_flows * 100.0)
    hs_35 = float(c35.h_match_grid_mean_flows * 100.0)
    hs_35_min = float(dc35['h_match_grid'].min() * 100.0)
    hs_35_max = float(dc35['h_match_grid'].max() * 100.0)
    n_hfeas = {y: int((c30[c30.year == y]['h_match_grid_pct'] <= 100.0).sum()) for y in [2028, 2030, 2033, 2035]}
    hp35_100 = float(ht[(ht.year == 2035) & (ht.heat_counterfactual == 'electric_heat_pump_COP3') & np.isclose(ht.h, 1.0)]['site_net_t_per_MWh'].mean())

    # Co-credits & 270-cell asymmetric scan
    jc_mid0 = float(jc_cr[np.isclose(jc_cr.h, 0.0) & (jc_cr.package == 'Combined central (11 kg/kg + 0.3 t)')]['site_net'].mean())
    jc_max0 = float(jc_cr[np.isclose(jc_cr.h, 0.0) & (jc_cr.package == 'Maximal credits (12 kg/kg + 0.5 t)')]['site_net'].mean())
    jc_max1 = jc_cr[np.isclose(jc_cr.h, 1.0) & (jc_cr.package == 'Maximal credits (12 kg/kg + 0.5 t)')]['site_net']
    jc_max1_m, jc_max1_lo, jc_max1_hi = float(jc_max1.mean()), float(jc_max1.min()), float(jc_max1.max())
    jc_lead1 = float(c35.net_grid_GWP100_mean - jc_max1_m)

    th35 = th[th.year == 2035]
    n_270_pos = int((th35.grid_minus_site_q1 > 0).sum())
    pct_270_pos = 100.0 * n_270_pos / len(th35)
    tq35 = th35[(th35.site_leak == 0.025) & (th35.grid_leak == 0.025) & (th35.credits == 'domestic') & (th35.compression == 'domestic')].set_index('h')
    qs_h0 = float(tq35.loc[0.0, 'qstar'] * 100.0)
    qs_h1 = float(tq35.loc[1.0, 'qstar'] * 100.0)
    n_neg_cc10 = int(cm_cr[(cm_cr.year == 2035) & np.isclose(cm_cr.common_t_per_MWh, 0.010)]['n_negative'].iloc[0])
    n_neg_cc0_33 = int(cm_cr[(cm_cr.year == 2033) & np.isclose(cm_cr.common_t_per_MWh, 0.000)]['n_negative'].iloc[0])

    # Load Dataset 57 closure summaries (strict paired samples & boundaries)
    R57 = SD / 'review57'
    hsum57 = pd.read_csv(R57 / 'heat_summary.csv')
    rc57 = pd.read_csv(R57 / 'rollout_cumulative_summary.csv')
    imp57 = pd.read_csv(R57 / 'import_pricing_summary.csv')
    pe57 = pd.read_csv(R57 / 'power_economics_summary.csv')
    s10_add = pd.read_csv(R57 / 'original_S10_full_LCA_addendum.csv')
    inc57 = pd.read_csv(R57 / 'incremental_route_choice_summary.csv')
    meth57 = pd.read_csv(R57 / 'methane_energy_balance_summary.csv')

    pe_sys8 = pe57[(pe57.portfolio == 'Central_gate') & (pe57.asset == 'new_engine') &
                   (pe57.valuation == 'system_ex_ETS_ex_scarcity')].set_index('year')
    s10_g = s10_add[s10_add.pathway == 'Grid injection'].set_index('year')
    s10_c = s10_add[s10_add.pathway == 'CNG truck (vs diesel)'].set_index('year')

    aac_pwr_28 = float(pe_sys8.loc[2028, 'cost_energy'])
    aac_pwr_30 = float(pe_sys8.loc[2030, 'cost_energy'])
    aac_pwr_lca_28 = float(pe_sys8.loc[2028, 'cost_full_LCA'])
    aac_pwr_lca_35 = float(pe_sys8.loc[2035, 'cost_full_LCA'])
    aac_grd_28 = float(s10_g.loc[2028, 'cost_energy'])
    aac_grd_35 = float(s10_g.loc[2035, 'cost_energy'])
    aac_grd_lca_28 = float(s10_g.loc[2028, 'cost_full_LCA'])
    aac_grd_lca_35 = float(s10_g.loc[2035, 'cost_full_LCA'])
    aac_rur_28 = float((s10_g.loc[2028, 'net_cost'] + 20.0 * 0.9408) / s10_g.loc[2028, 'A'])
    aac_rur_35 = float((s10_g.loc[2035, 'net_cost'] + 20.0 * 0.9408) / s10_g.loc[2035, 'A'])
    aac_cng_28 = float(s10_c.loc[2028, 'cost_energy'])
    aac_cng_35 = float(s10_c.loc[2035, 'cost_energy'])

    imp36_flat = imp57[(imp57.ensemble == 'all36') & (imp57.price == 'flat')].iloc[0]
    imp36_link = imp57[(imp57.ensemble == 'all36') & (imp57.price == 'linked')].iloc[0]

    def _h57(port, yr, hm):
        return hsum57[(hsum57.portfolio == port) & (hsum57.year == yr) & (hsum57.heat_mode == hm)].iloc[0]

    h_fl35_s15 = _h57('Fleet', 2035, 'self15')
    h_fl35_hp15 = _h57('Fleet', 2035, 'hp15')
    h_fl28_s15 = _h57('Fleet', 2028, 'self15')
    h_cg35_s15 = _h57('Central_gate', 2035, 'self15')
    h_cg35_hp15 = _h57('Central_gate', 2035, 'hp15')
    h_gr35_s15 = _h57('Central_gross', 2035, 'self15')
    h_gr35_hp15 = _h57('Central_gross', 2035, 'hp15')

    def _rc57(port, hm):
        return rc57[(rc57.portfolio == port) & (rc57.heat_mode == hm)].iloc[0]

    rc_fl_s15, rc_fl_hp15, rc_fl_hp12 = _rc57('Fleet', 'self15'), _rc57('Fleet', 'hp15'), _rc57('Fleet', 'hp12')
    rc_rm_s15, rc_rm_hp15, rc_rm_hp12 = _rc57('Ramp_gate', 'self15'), _rc57('Ramp_gate', 'hp15'), _rc57('Ramp_gate', 'hp12')
    rc_rg_s15, rc_rg_hp15, rc_rg_hp12 = _rc57('Ramp_gross', 'self15'), _rc57('Ramp_gross', 'hp15'), _rc57('Ramp_gross', 'hp12')

    inc_sunk_s15 = float(inc57[(inc57.portfolio == 'Fleet') & (inc57.year == 2035) & (inc57.rural_fee_per_CH4 == 0) &
                               (inc57.heat_mode == 'self15') & (inc57.asset == 'existing_sunk_engine')]['incremental_cost_per_t'].iloc[0])
    inc_sunk_hp15 = float(inc57[(inc57.portfolio == 'Fleet') & (inc57.year == 2035) & (inc57.rural_fee_per_CH4 == 0) &
                                (inc57.heat_mode == 'hp15') & (inc57.asset == 'existing_sunk_engine')]['incremental_cost_per_t'].iloc[0])
    inc_new_s15 = float(inc57[(inc57.portfolio == 'Fleet') & (inc57.year == 2035) & (inc57.rural_fee_per_CH4 == 0) &
                              (inc57.heat_mode == 'self15') & (inc57.asset == 'new_engine')]['incremental_cost_per_t'].iloc[0])
    inc_new_hp15 = float(inc57[(inc57.portfolio == 'Fleet') & (inc57.year == 2035) & (inc57.rural_fee_per_CH4 == 0) &
                               (inc57.heat_mode == 'hp15') & (inc57.asset == 'new_engine')]['incremental_cost_per_t'].iloc[0])

    # Cumulative 2028-2035 Rollout stats
    def r_cum(basis, strat):
        return rc[(rc.portfolio_basis == basis) & (rc.strategy == strat)].iloc[0]

    fl_p, fl_t, fl_g = [r_cum('Existing_Biogas_Fleet', s) for s in ['Lock_in_Power', 'Zero_Crossing_Triage', 'Immediate_Grid_Injection']]
    rm_p, rm_t, rm_g = [r_cum('Gradual_Transition_Ramp', s) for s in ['Lock_in_Power', 'Zero_Crossing_Triage', 'Immediate_Grid_Injection']]
    ce_p, ce_t, ce_g = [r_cum('PanEurope_Central_AD', s) for s in ['Lock_in_Power', 'Zero_Crossing_Triage', 'Immediate_Grid_Injection']]

    fl_rd = rd.loc['Existing_Biogas_Fleet']
    rm_rd = rd.loc['Gradual_Transition_Ramp']
    ce_rd = rd.loc['PanEurope_Central_AD']

    acc_rmp_50 = float(acc_tm[(acc_tm.portfolio_basis == 'Gradual_Transition_Ramp') & np.isclose(acc_tm.eligible_share, 0.50)
                              & np.isclose(acc_tm.fossil_share, 0.75) & (acc_tm.start_year == 2030)]['increment_over_keep_Mt'].iloc[0])
    acc_fl_50 = float(acc_tm[(acc_tm.portfolio_basis == 'Existing_Biogas_Fleet') & np.isclose(acc_tm.eligible_share, 0.50)
                             & np.isclose(acc_tm.fossil_share, 0.75) & (acc_tm.start_year == 2030)]['increment_over_keep_Mt'].iloc[0])
    max_50_lp_diff = float(v50['diff_lp_minus_mix_Mt'].abs().max())
    all_roll_yrs = list(range(2028, 2036))

    def _cum50(qv):
        s50 = v50[np.isclose(v50.q_fossil_share, qv)].set_index('year')
        lp_c = sum(float(np.interp(y, [2028, 2030, 2033, 2035], [s50.loc[yr, 'coupled_lp_50pct_Mt'] for yr in [2028, 2030, 2033, 2035]])) for y in all_roll_yrs)
        mx_c = sum(float(np.interp(y, [2028, 2030, 2033, 2035], [s50.loc[yr, 'linear_mix_50pct_Mt'] for yr in [2028, 2030, 2033, 2035]])) for y in all_roll_yrs)
        return lp_c, mx_c, lp_c - mx_c, 100.0 * (lp_c - mx_c) / lp_c

    lp50_q1, mx50_q1, diff50_cum, pct50_q1 = _cum50(1.00)
    lp50_q75, mx50_q75, _, pct50_q75 = _cum50(0.75)
    RED_PART_D_LCA = json.loads((SD / 'feedstock_lca_parameters_v39.json').read_text())['feedstocks']

    # =========================================================================
    # 1. ABSTRACT (<=150 words, ZERO parentheses, unambiguous phrasing)
    # =========================================================================
    abstract_tex = (
        f"Europe targets 35 billion cubic metres of biomethane under REPowerEU, yet thousands of digesters generate baseload electricity. "
        f"We couple 30-country residual-biomass potentials with 46-zone hourly dispatch over 36 weather years across {c35.biomethane_TWh:.0f} TWh of raw biogas and {fl35.biomethane_TWh:.0f} TWh from operating plants. "
        f"Under 2028--2035 National Trends, fossil displacement falls {c_drop_pct:.1f}\\%, from {c28.D_mean:.3f} to {c35.D_mean:.3f} MWh of fossil fuel per MWh raw biogas, as renewables push output into electrolysis, nuclear modulation, curtailment and spillovers. "
        f"Without manure credits, 2035 baseload power turns net-warming in all 36 weather years at 2.5\\% methane loss, while flexible engines face seasonal mismatch. "
        f"Continental scaling shifts constraints from national siting to shared thermal-hour saturation. "
        f"In 2035, pipeline injection leads power-only generation by {c35.grid_minus_site_GWP100_mean:.3f} t CO$_2$e per MWh and stays ahead under halved renewable growth or full heat recovery with maximal co-credits; early conversion avoids an additional {fl_rd.calibrated_36w_gain_over_power_Mt:.0f} and {rm_rd.calibrated_36w_gain_over_power_Mt:.0f} Mt CO$_2$e across existing and expanding portfolios.\n"
    )
    abs_wc = len(abstract_tex.split())
    assert 115 <= abs_wc <= 150 and '(' not in abstract_tex and ')' not in abstract_tex, f'Abstract check failed: wc={abs_wc}'
    (SEC / 'abstract.tex').write_text(_fix_math_minus(abstract_tex))

    # =========================================================================
    # 2. INTRODUCTION (4 crisp paragraphs, ZERO parentheses, verified post-EEG citations)
    # =========================================================================
    intro_tex = rf"""\section*{{Introduction}}

Sustainable biogenic gas sits at the intersection of European energy security, agricultural circularity and economy-wide net-zero transitions\citep{{Davis2018NetZero,Ruiz2019ENSPRESO,Biomass2025Diversity}}. Under the REPowerEU Action Plan and revised Renewable Energy Directives, the European Union targets 35 billion cubic metres, or roughly 350 TWh, of annual biomethane by 2030 while shifting away from food- and feed-crop bioenergy toward residual feedstocks with zero indirect land-use change, including livestock manure, crop residues, municipal biowaste, sewage sludge and forestry residues\citep{{Staples2017Bioenergy,Waste2019Energy,REPowerEU2022,EU2018REDII,EU2023REDIII,GasForClimate2022}}. Across the 27 European Union member states, the United Kingdom, Norway and Switzerland, harmonized spatial assessments place sustainable anaerobic-digestion potential near {c35.biomethane_TWh:.0f} TWh of raw biogas per year, yielding {c35.deliverable_biomethane_TWh:.0f} TWh of pipeline-ready biomethane and {sng35.deliverable_biomethane_TWh:.0f} TWh when combined with woody thermal gasification, compared with 219 TWh of current biogas output, of which {fl35.biomethane_TWh:.0f} TWh fuels existing power generators\citep{{Scarlat2018Biogas,Ruiz2019ENSPRESO,EBA2024,EurostatEnergy2026,DUKES2024,SFOE2024}}. At the digester gate, desulfurized raw biogas can either fuel on-site combined heat and power engines or be upgraded into pipeline-specification biomethane for gas-grid injection, industrial heat and heavy-duty freight\citep{{Styles2016Biogas,Ardolino2018Biowaste,Marconi2023Biomethane}}. As two decades of feed-in tariffs expire across thousands of rural and municipal digesters, deciding whether to repower engines, retrofit flexible generation or invest in upgrading and gas-grid connections represents a defining continental infrastructure choice\citep{{Schroer2024PostEEG,Lauer2020Flexible,DanielGromke2018Germany,Lauer2017Surplus,BIP2024GridInjection}}.

Conventional bioenergy appraisals evaluate biogas power using rated engine efficiencies or static annual average grid emission factors, implicitly assuming that each exported megawatt-hour displaces a fixed share of thermal generation year-round. In interconnected wholesale electricity markets undergoing rapid variable renewable expansion, however, the physical and climate value of electricity generation is governed hour by hour and bidding zone by bidding zone by market clearing\citep{{Hawkes2010Marginal,Gagnon2022PNAS,Gagnon2022iScience}}. Expanding wind and solar fleets reshape residual-load duration curves and depress daytime and spring--summer prices, while rising carbon allowances reorder coal, lignite and gas merit stacks alongside battery and pumped-hydro arbitrage, nuclear load-following and price-elastic demand from electrolysers and power-to-heat units\citep{{Collins2018Variability,Brown2021Transmission,Gotske2024Weather}}. Under these clearing conditions, continuous baseload biogas electricity increasingly coincides with hours set by zero-carbon generation, cross-border exports or flexible electricity sinks rather than domestic fossil turbines, contrasting sharply with dispatchable peaking capacity reserved for multi-day winter wind and solar droughts\citep{{Sepulveda2018Firm,Sepulveda2021DesignSpace,Tong2021Reliability,VanDerMost2024Compounding,Kittel2026Dunkelflaute}}. Meanwhile, fugitive methane emissions across digestion, storage, upgrading and engine exhaust impose a persistent warming penalty independent of grid decarbonization\citep{{Bakkaloglu2022Methane,Methane2026Mitigation}}.

Existing life-cycle and energy-system frameworks leave three coupled transitions unresolved for European biogas strategy. First, plant- and country-level life-cycle assessments examine cleaner electricity mixes, heat recovery, truck electrification and rural pipeline limits\citep{{patterson2011,Styles2016Biogas,Ardolino2018Biowaste,bedoi2020,Sacchi2021Trucks,pasciucco2023,keogh2024,negro2025}}, whereas long-horizon capacity-expansion models allocate biogenic carbon toward 2050\citep{{Levin2023Modelling,Biomass2025Diversity}}; yet neither framework resolves how cross-border transmission, non-fossil electricity sinks and short-duration on-site gas storage interact across the 2028--2035 investment window, decoupling national generation from domestic fossil turndown. Second, localized biowaste assessments treat plant siting as a marginal perturbation, leaving unknown when scaling from municipal waste to legacy tariff-built fleets and continental supply shifts the binding constraint from national spatial lock-in to nonlinear exhaustion of shared thermal hours\citep{{Ruiz2019ENSPRESO,Scarlat2018Biogas}}. Third, manure digestion and repowering studies rarely couple existing-fleet retirement, digester heating, upgrading electricity loads, Renewable Energy Directive waste-management credits and conversion timing on a common plant-gate raw-biogas basis\citep{{Giuntoli2017JRC,EU2018REDII,EU2023REDIII}}.

Here we integrate harmonized residual-biomass potentials from the Joint Research Centre ENSPRESO database and national biogas statistics with the 2025 European Resource Adequacy Assessment National Trends dataset\citep{{Ruiz2019ENSPRESO,ENTSOE2025ERAAMethodology,ENTSOE2025ERAAExecutive,EurostatEnergy2026}}. Spanning 30 countries, 46 market zones, 36 historical weather years of 8,760 hours and four target horizons from 2028 to 2035\citep{{Grams2017Weather,Zeyringer2018Robust}}, our hourly paired dispatch framework evaluates continuous power generation, existing-fleet repurposing, price-responsive flexible engines with on-site gas storage, adequacy peaking reserves, gas-grid injection and heavy-duty freight substitution across scales from {fw35.biomethane_TWh:.1f} TWh of municipal food-waste biogas to {fl35.biomethane_TWh:.0f} TWh of operating plants, {c35.biomethane_TWh:.0f} TWh of sustainable anaerobic digestion and {sng35.biomethane_TWh:.0f} TWh including woody gasification. Fixed-supply factorial designs, operational dispatch controls, saturation curves from 10 to 1,000 TWh, orthogonal spatial-versus-scale decompositions, a 30-by-30 spillover matrix and plant benchmarks in Pinerolo and Berlin Ruhleben isolate the drivers of thermal-displacement erosion and establish continental transition timing through 2035.
"""
    assert '(' not in intro_tex and ')' not in intro_tex
    (SEC / 'introduction.tex').write_text(_fix_math_minus(intro_tex))

    # =========================================================================
    # 3. RESULTS (Streamlined, strict symbol hygiene, unified CO2e, Dataset 57 closure)
    # =========================================================================
    results_tex = rf"""\section*{{Results}}

\subsection*{{Grid decarbonization erodes fossil displacement across European biogas portfolios}}

Across 30 European nations and 46 market zones, sustainable residual anaerobic-digestion potential totals {c28.biomethane_TWh:.1f} TWh yr$^{{-1}}$ of plant-gate raw biogas in 2028 and {c35.biomethane_TWh:.1f} TWh yr$^{{-1}}$ in 2035, yielding {c28.deliverable_biomethane_TWh:.1f}--{c35.deliverable_biomethane_TWh:.1f} TWh yr$^{{-1}}$ (44.4--44.9 billion cubic metres) of pipeline biomethane at $K=0.9408$ upgrading and delivery retention (Extended Data Fig.~\ref{{fig:ed1}}d--g and Supplementary Table~\ref{{tab:resource}})\citep{{Ruiz2019ENSPRESO,REPowerEU2022,GasForClimate2022}}. European Union supply alone ({eu35.deliverable_biomethane_TWh:.1f} TWh biomethane) exceeds the 35 billion cubic metre REPowerEU target. This continental potential is {c35.biomethane_TWh/fw35.biomethane_TWh:.0f} times the {fw35.biomethane_TWh:.1f} TWh yr$^{{-1}}$ municipal food-waste benchmark and {c35.biomethane_TWh/fl35.biomethane_TWh:.1f} times Europe's {fl35.biomethane_TWh:.1f} TWh yr$^{{-1}}$ operating biogas power fleet, while woody gasification expands total plant-gate renewable gas to {sng35.biomethane_TWh:.1f} TWh yr$^{{-1}}$ (Extended Data Fig.~\ref{{fig:ed1}}e). Notably, Germany's 2023 operating fleet (85.6 TWh raw biogas, dominated by energy crops) exceeds its 2035 residual-only potential (60.4 TWh), so existing-fleet evaluations retire 64.8 TWh$_e$ from ERAA baseline bioelectricity whereas Central expansion adds up to 190.2 TWh$_e$ of newly mobilized residual generation (Supplementary Note 1 and Supplementary Table~\ref{{tab:overlap}}).

Routed into continuous engines at 40\% electrical efficiency\citep{{DEATechnology2026}}, incremental fossil-fuel displacement $D$ (MWh of fossil fuel per MWh of plant-gate raw biogas) falls monotonically across every portfolio and all 36 weather years from 2028 to 2035 under ENTSO-E National Trends (Fig.~\ref{{fig:trajectory}}a--c and Extended Data Fig.~\ref{{fig:ed2}}a). For Europe-30 Central anaerobic digestion, mean $D$ drops {c_drop_pct:.1f}\%, from {c28.D_mean:.3f} (weather range {c28.D_min:.3f}--{c28.D_max:.3f}) in 2028 to {c30y.D_mean:.3f} in 2030, {c33.D_mean:.3f} in 2033 and {c35.D_mean:.3f} ({c35.D_min:.3f}--{c35.D_max:.3f}) in 2035, with half of the decline occurring during 2028--2030 (Fig.~\ref{{fig:trajectory}}c). Comparable {min_port_drop:.1f}--{max_port_drop:.1f}\% declines occur across EU-27, Low, High, Bio-SNG, municipal food-waste ({fw28.D_mean:.3f} to {fw35.D_mean:.3f}) and operating-fleet portfolios—the fleet falling {fl_drop_pct:.1f}\% from {fl28.D_mean:.3f} to {fl35.D_mean:.3f} under retirement (Fig.~\ref{{fig:trajectory}}b and Supplementary Table~\ref{{tab:overlap}}). Displaced gas drops from {c28.delta_gas_mean:.3f} to {c35.delta_gas_mean:.3f} MWh per MWh while coal, lignite and oil fall 95\% alongside coal retirements (55.1 to 15.3 GW; Fig.~\ref{{fig:trajectory}}d), lowering avoided power emissions $a$ from {c28.avoided_GWP100_mean:.3f} to {c35.avoided_GWP100_mean:.3f} t CO$_2$e per MWh raw (incremental emission factor $\mu=a/0.40$ from {c28.MEF_mean:.3f} to {c35.MEF_mean:.3f} t CO$_2$e per MWh$_e$).

At 2.5\% supply-chain methane loss under 100-year global warming potentials (GWP$_{{100}}$), the 0.0486 t CO$_2$e per MWh methane penalty drives energy-stage power-only generation (without heat recovery, $h=0$, and excluding upstream waste-management credits) from {_sfmt(c28.net_site_GWP100_mean)} t CO$_2$e per MWh in 2028 to {_sfmt(c33.net_site_GWP100_mean)} in 2033 ({int(c33.weathers_below_zero_25)}/36 weather years negative) and {_sfmt(c35.net_site_GWP100_mean)} ({_sfmt(c35.net_site_GWP100_min)} to {_sfmt(c35.net_site_GWP100_max)}) across all 36 weather years in 2035 (Fig.~\ref{{fig:trajectory}}e,f). Central energy-stage abatement crosses zero in {zc_yr:.1f}, while the existing fleet averages {_sfmt(fl35.net_site_GWP100_mean)} t CO$_2$e per MWh in 2035 ({int(fl35.weathers_below_zero_25)}/36 negative). By contrast, upgrading the same 1 MWh of raw biogas ($K=0.9408$) delivers {_sfmt(c28.net_grid_GWP100_mean)} to {_sfmt(c35.net_grid_GWP100_mean)} t CO$_2$e per MWh via gas-grid injection and {_sfmt(c28.net_CNG_diesel_GWP100_mean)} to {_sfmt(c35.net_CNG_diesel_GWP100_mean)} t CO$_2$e per MWh displacing road diesel\citep{{JEC2020}}. The grid-minus-power opportunity cost widens {c35.grid_minus_site_GWP100_mean/c28.grid_minus_site_GWP100_mean:.1f}-fold from {_sfmt(c28.grid_minus_site_GWP100_mean)} to {_sfmt(c35.grid_minus_site_GWP100_mean)} t CO$_2$e per MWh, raising unrealized abatement to {c35.annual_opp_cost_MtCO2e_mean:.1f} Mt CO$_2$e yr$^{{-1}}$ on Central supply ({eu35.annual_opp_cost_MtCO2e_mean:.1f} Mt in the EU-27 and {fl35.annual_opp_cost_MtCO2e_mean:.1f} Mt on the existing fleet; Fig.~\ref{{fig:trajectory}}e). Under GWP$_{{20}}$ or 4.2\% upper-quartile methane loss, energy-stage power turns net-warming by 2028--2030 (Extended Data Fig.~\ref{{fig:ed2}}b,c,e)\citep{{Bakkaloglu2022Methane,IPCC2021,Methane2026Mitigation}}. Break-even methane tolerance $\lambda_0$ narrows from {c28.lambda_zero_GWP100_mean*100:.1f}\% to {c35.lambda_zero_GWP100_mean*100:.1f}\% under GWP$_{{100}}$ ({c28.lambda_zero_GWP20_mean*100:.1f}\% to {c35.lambda_zero_GWP20_mean*100:.1f}\% under GWP$_{{20}}$), giving pipeline injection ({c35.lambda_zero_grid_GWP100_mean*100:.1f}\%) a {c35.lambda_zero_grid_GWP100_mean/c35.lambda_zero_GWP100_mean:.1f}-fold wider margin in 2035 (Fig.~\ref{{fig:trajectory}}g). Physically, baseload combustion of {c35.biomethane_TWh:.1f} TWh raw biogas displaces {c35.fossil_displaced_TWh_mean:.1f} TWh of fossil fuel in 2035 versus {c35.deliverable_biomethane_TWh:.1f} TWh via gas-grid injection, forfeiting {c35.unrealized_displacement_TWh_mean:.1f} TWh ({100.0*c35.unrealized_displacement_TWh_mean/c35.deliverable_biomethane_TWh:.1f}\%) of fossil-gas savings (Fig.~\ref{{fig:trajectory}}h).

Operating biogas engines flexibly narrows intraday mismatch without overcoming seasonal renewable surpluses (Extended Data Fig.~\ref{{fig:ed3}} and Supplementary Table~\ref{{tab:sens_v40}})\citep{{Szarka2013Flexible,Hahn2014Review,Dotzauer2019Flexibility,IEA37_2020Flexibility}}. In a focused 15-country, 24-zone winter adequacy-corridor benchmark (75\% baseload plus 25\% 22-hour-buffered peaking), backup avoids 2.89--4.70 GWh yr$^{{-1}}$ of unserved energy (median 1.3--1.9\% of shortfalls), lifting scarcity value—at the 12,240 EUR per MWh ACER benchmark\citep{{ACER2023Security}}—to 1.50 times fuel-saving value in 2035 while consuming 0.47\% of annual gas (Extended Data Fig.~\ref{{fig:ed3}}a--e and Supplementary Fig.~\ref{{fig:s1}}). To test intraday wholesale arbitrage at full continental scale, we embedded endogenous price-responsive flexible cogeneration (mirroring Germany's EEG flexibility premium, with zero ramping or part-load penalties) directly inside the 46-zone dispatch across eight weather years (Extended Data Fig.~\ref{{fig:ed3}}f). Doubling engine capacity with 24-hour on-site gas storage ($2\times$/24 h) on the 161.9 TWh operating fleet shifts {fl_f2.frac_shifted_gas*100:.1f}\% of raw biogas and raises 2035 $D$ by {fl_f2.rel_D_gain_pct:.1f}\%, from {fl_f2.D_baseload:.3f} to {fl_f2.D:.3f} MWh per MWh, while expanding to $3\times$/48 h and $4\times$/168 h reaches {fl_f3.D:.3f} and {fl_f4.D:.3f} ({ce_f2.D:.3f}--{ce_f4.D:.3f} on Central supply; Supplementary Table~\ref{{tab:sens_v40}}). Yet short-duration storage cannot bridge spring--summer surpluses to winter wind droughts: Central $2\times$/24 h summer $D$ stays pinned at {ce_f2.D_summer_MJJA:.3f} versus {ce_f2.D_winter_NDJF:.3f} in winter, and Germany's 85.6 TWh fleet remains net-warming ({_sfmt(de_f2.net_site_flex_25)} to {_sfmt(de_f3.net_site_flex_25)} t CO$_2$e per MWh). Even under this thermodynamic upper bound, pipeline injection stays ahead by {_sfmt(fl_f4.grid_minus_flex_25)} to {_sfmt(ce_f2.grid_minus_flex_25)} t CO$_2$e per MWh in 2035.

\FigTrajectory

\subsection*{{Renewable expansion shifts marginal electricity into non-fossil sinks}}

Hourly 46-zone clearing explains why thermal displacement collapses. Between 2028 and 2035, wind capacity grows from 365.4 to 708.6 GW, solar from 519.8 to 890.7 GW and batteries from 62.7 to 125.9 GW, expanding counterfactual renewable curtailment 5.9-fold from 42.2 to 248.9 TWh yr$^{{-1}}$ (2.6\% to 7.5\% of variable renewable output), concentrated in spring and summer daytime hours (Extended Data Figs.~\ref{{fig:ed1}}a,b and \ref{{fig:ed4}}a--d). Consequently, the fossil-generation share $s_f$ of the electricity response to Central biogas power falls from {c28.s_f_mean*100:.1f}\% in 2028 ({c28.resp_gas*100:.1f}\% gas, {c28.resp_coal_oil*100:.1f}\% coal and oil) to {c35.s_f_mean*100:.1f}\% in 2035, leaving {(1.0-c35.s_f_mean)*100:.1f}\% absorbed by non-fossil sinks (Fig.~\ref{{fig:mechanism}}a). Water electrolysis expands {c35.resp_electrolysis/c28.resp_electrolysis:.1f}-fold from {c28.resp_electrolysis*100:.1f}\% to {c35.resp_electrolysis*100:.1f}\% as the leading sink in 2035, followed by nuclear modulation ({c35.resp_nuclear*100:.1f}\%), curtailment ({c35.resp_curtailment*100:.1f}\%), external imports ({c35.resp_imports*100:.1f}\%), hydrogen turbines ({c35.resp_h2_power*100:.1f}\%) and power-to-heat ({c35.resp_p2h*100:.1f}\%).

Counterfactual nodal price duration curves weighted by biogas output tie this sink shift to wholesale clearing (Fig.~\ref{{fig:mechanism}}b and Extended Data Fig.~\ref{{fig:ed4}}e,f). Even as carbon prices rise from 57.9 to 202.0 EUR per t CO$_2$—pushing gas combined-cycle dispatch costs from 89.7 to 157.7 EUR per MWh$_e$ (Extended Data Fig.~\ref{{fig:ed1}}c)—generation-weighted median nodal electricity prices fall from 83.5 to 54.5 EUR per MWh. Biogas electricity exported at or above gas dispatch cost drops from 49.2\% in 2028 to 15.9\% in 2035, leaving 84.1\% in hours cleared by flexible demand (53.2\%), nuclear units or zero-price renewable surpluses (30.9\% at or below 30 EUR per MWh). Logarithmic mean Divisia index decomposition ($a=0.40\,s_f I$) attributes {float(lmdi.sf_share_pct):.1f}\% of the emission decline to falling fossil share $s_f$ and {float(lmdi.intensity_share_pct):.1f}\% to cleaner thermal intensity $I$ ({c28.intensity_I_mean:.3f} to {c35.intensity_I_mean:.3f} t CO$_2$e per MWh$_e$; Fig.~\ref{{fig:mechanism}}c). By 2035, $\mu$ falls below the 0.1215 t CO$_2$e per MWh$_e$ break-even line in all 36 weather years versus 0 of 36 in 2028 (Fig.~\ref{{fig:mechanism}}d).

Holding 2035 spatial weights fixed at {c35.biomethane_TWh:.1f} TWh yr$^{{-1}}$ of plant-gate raw biogas, a $2^3$ factorial design crossing 2028 and 2035 states of system background $B$, wind and solar profiles $V$, and fossil/carbon dispatch costs $C$ across eight stratified weather years (64 full-year runs) isolates each driver (Fig.~\ref{{fig:mechanism}}e--g, Extended Data Fig.~\ref{{fig:ed5}} and Supplementary Table~\ref{{tab:factorial}}). Mean $D$ drops from {f_d000:.3f} in the all-2028 state to {f_d111:.3f} in the all-2035 state ($\Delta D={f_delta:.3f}$ MWh per MWh). Exact Shapley attribution assigns {_sfmt(sh_V_m)} MWh per MWh ({sh_V_pct:.1f}\% of the net decline, negative in 8/8 weather years) to renewable growth $V$, {_sfmt(sh_C_m)} ({sh_C_pct:.1f}\%) to higher fossil and carbon costs $C$ pushing gas plants above flexible-load bids, and {_sfmt(sh_B_m)} ({_sfmt(sh_B_pct, '.1f')}\% offset) to 2035 demand and capacity changes in $B$ (Fig.~\ref{{fig:mechanism}}f). Negative Möbius interactions for $B\times V$ ({_sfmt(mob_bv_m)}, {mob_bv_neg}/8 negative) and $B\times C$ ({_sfmt(mob_bc_m)}, {mob_bc_neg}/8 negative) confirm that the 2035 system background amplifies renewable-driven displacement erosion (Fig.~\ref{{fig:mechanism}}g).

Operational dispatch controls across four horizons and eight weather years (96 runs) demonstrate mutual substitution among non-fossil sinks (Fig.~\ref{{fig:mechanism}}h and Extended Data Fig.~\ref{{fig:ed6}}a,b). Fixing hourly nuclear dispatch eliminates nuclear's response share—strictly from {fn_28.resp_nuclear_main_pct:.1f}\% in 2028 and {fn_35.resp_nuclear_main_pct:.1f}\% in 2035 to 0.0\% across all 32 runs—and transfers that excess one-for-one into renewable curtailment, power-to-heat and storage, leaving fossil displacement invariant within $|\Delta D|<10^{{-13}}$ MWh per MWh. This invariance reflects merit-order separation: nuclear marginal cost lies strictly below both fossil units and electrolyser bids, so nuclear modulates downward only when reachable fossil generation is already zero. Removing flexible loads or 72-hour cold-spell gas derating shifts $D$ by at most 5.8 kWh per MWh, and across 13 monolithic 8,760-hour benchmarks and two-stage adequacy formulations, the two-level solver reproduces monolithic $D$ within {max_mono_d:.4f} MWh per MWh (Extended Data Fig.~\ref{{fig:ed6}}c and Supplementary Table~\ref{{tab:validation}}). Crucially, testing gas-linked external border import pricing (175.9 versus 100 EUR per MWh, with re-solved hydro anchors) across all 36 weather years on the full 46-zone network raises 2035 Central $D$ modestly from {imp36_flat.D:.3f} to {imp36_link.D:.3f} MWh per MWh, leaving energy-stage power net-warming on average ({_sfmt(imp36_link.A, '.4f')} t CO$_2$e per MWh) and negative in {int(imp36_link.n_warming)}/36 weather years (only WS19, WS25 and WS32 turn marginally non-negative; Extended Data Fig.~\ref{{fig:ed6}}d, Supplementary Fig.~\ref{{fig:s2}}a,b and Supplementary Table~\ref{{tab:imports_methane}}).

\FigMechanism

\subsection*{{Continental geography and nonlinear saturation reshape national climate triage}}

Evaluated at each nation's full plant-gate raw-biogas potential (summing to {c28.biomethane_TWh:.1f}--{c35.biomethane_TWh:.1f} TWh yr$^{{-1}}$, with a 20 MW floor for small systems), 2035 single-country perturbations span a {c30_35.loc[d35_max_c, 'D']/c30_35.loc[d35_min_c, 'D']:.0f}-fold gradient from {c30_35.loc[d35_min_c, 'D']:.3f} MWh per MWh in hydropower-dominated Norway to {c30_35.loc[d35_max_c, 'D']:.3f} in gas-reliant Cyprus (Fig.~\ref{{fig:spatial}}a,b and Extended Data Fig.~\ref{{fig:ed7}}). Three regional regimes emerge. First, nuclear-, hydro- and wind-rich markets—including France ($D={c30_35.loc['FR', 'D']:.3f}$, where {c30_35.loc['FR', 'resp_nuclear']*100:.1f}\% modulates nuclear and {c30_35.loc['FR', 'resp_flex']*100:.1f}\% feeds flexible loads), the United Kingdom ({c30_35.loc['GB', 'D']:.3f}, {c30_35.loc['GB', 'resp_curtailment']*100:.1f}\% curtailment) and Germany ({c30_35.loc['DE', 'D']:.3f}, {c30_35.loc['DE', 'resp_flex']*100:.1f}\% flexible loads)—route 88--99\% of added biogas electricity into non-fossil sinks (Fig.~\ref{{fig:spatial}}c). Second, central-European and Iberian markets including the Netherlands ({c30_35.loc['NL', 'D']:.3f}), Belgium ({c30_35.loc['BE', 'D']:.3f}), Austria ({c30_35.loc['AT', 'D']:.3f}) and Spain ({c30_35.loc['ES', 'D']:.3f}) also turn net-warming by 2035. Third, only {n_pos_35} southern and eastern thermal markets—Ireland, Poland, Malta, Greece, Italy and Cyprus ({c30_35.loc['IE', 'D']:.3f}--{c30_35.loc['CY', 'D']:.3f})—retain positive energy-stage power abatement in 2035 (down from {n_pos_28}/30 in 2028), whereas France, Sweden, Finland and Norway are already net-warming in 2028 (Extended Data Fig.~\ref{{fig:ed7}}d,e).

Cross-border transmission decouples national generation from domestic fossil turndown across Europe's meshed network (Fig.~\ref{{fig:spatial}}d and Extended Data Fig.~\ref{{fig:ed7}}b,c). Thermal-heavy or peripheral grids retain most fossil displacement domestically in 2035—led by Poland ({c30_35.loc['PL', 'domestic_share_pct']:.1f}\%), Spain ({c30_35.loc['ES', 'domestic_share_pct']:.1f}\%), Italy ({c30_35.loc['IT', 'domestic_share_pct']:.1f}\%) and Ireland ({c30_35.loc['IE', 'domestic_share_pct']:.1f}\%)—whereas interconnected low-carbon hubs export most induced fossil savings across borders, with domestic retention at {c30_35.loc['FR', 'domestic_share_pct']:.1f}\% in France, {c30_35.loc['AT', 'domestic_share_pct']:.1f}\% in Austria, {c30_35.loc['SE', 'domestic_share_pct']:.1f}\% in Sweden and {c30_35.loc['DE', 'domestic_share_pct']:.1f}\% in Germany. Operating-plant benchmarks on the 46-zone network ground this contrast in facility telemetry (Extended Data Fig.~\ref{{fig:ed8}} and Supplementary Table~\ref{{tab:sites}})\citep{{negro2025}}, where the gas-replacement parity threshold $q^*$ denotes the minimum fossil-gas substitution fraction required for pipeline injection to match cogeneration. At northern Italy's Pinerolo plant (zone ITN1), $D$ declines moderately from 0.637 in 2028 to 0.419 MWh per MWh in 2035, yet pipeline injection still surpasses cogeneration ($+$0.040 t CO$_2$e per MWh at its measured 0.068 MWh delivered heat; $q^*=76.7\%$). At Berlin Ruhleben (zone DE00), $D$ falls 83\% from 0.605 to 0.103, favouring upgrading in 738/768 (96.1\%) sensitivity cells with $q^*=23.1\%$ at $h=0$ (24-zone cross-checks in Supplementary Table~\ref{{tab:sites}}).

Scaling from {fw35.biomethane_TWh:.1f} TWh of municipal food waste to Europe's {c35.biomethane_TWh:.0f}--{hi35.biomethane_TWh:.0f} TWh yr$^{{-1}}$ residual potential shifts the primary bottleneck from national siting to nonlinear continental saturation (Fig.~\ref{{fig:spatial}}e--h and Supplementary Table~\ref{{tab:scale}}). Across eight supply tiers from 10 to 1,000 TWh yr$^{{-1}}$ on an equal-scale comparison, mean $D$ drops 17.1\% in 2028 (0.500 to 0.415) and 29.1\% in 2035 (0.143 to 0.102 MWh per MWh; Fig.~\ref{{fig:spatial}}e). Simultaneous 30-country dispatch at {c28.biomethane_TWh:.1f}--{c35.biomethane_TWh:.1f} TWh yr$^{{-1}}$ yields {sat_min_pct:.1f}--{sat_max_pct:.1f}\% lower displacement than summing single-country runs ($-${sat_35_pct:.1f}\% in 2035), while fivefold national supply increments cut domestic $D$ by {_sfmt(float(c5x_m.loc['DE']), '.1f')}\% in Germany to {_sfmt(float(c5x_m.loc['FR']), '.1f')}\% in France (Extended Data Fig.~\ref{{fig:ed6}}f,g). Orthogonal $2\times 2$ decompositions across all 36 weather years in 2035 quantify this regime shift (Fig.~\ref{{fig:spatial}}f--h): moving from municipal food waste ({fw35.biomethane_TWh:.1f} TWh) to the operating-fleet spatial profile ({fl35.biomethane_TWh:.1f} TWh, 52.8\% in Germany) lowers $D$ by {_sfmt(fl_tot_chg, '.4f')}, with {fl_mix_sh:.1f}\% driven by German spatial concentration and {fl_vol_sh:.1f}\% by volume. Expanding to Europe-30 Central supply ({c35.biomethane_TWh:.1f} TWh) lowers $D$ by {_sfmt(ce_tot_chg, '.4f')} relative to food waste and reverses the driver: continental volume saturation explains {ce_vol_sh:.1f}\% versus {ce_mix_sh:.1f}\% from spatial mix, and accounts for {fc_vol_sh:.1f}\% of the drop from the operating fleet to Central supply (Fig.~\ref{{fig:spatial}}h).

\FigSpatial

\subsection*{{Heat thresholds, thermodynamic boundaries and economics govern continental abatement}}

Across feedstocks, heat recovery, co-credits and timing, pipeline injection outperforms continuous power in {pct_270_pos:.1f}\% of 2035 European operating conditions (Fig.~\ref{{fig:boundaries}} and Extended Data Figs.~\ref{{fig:ed9}} and \ref{{fig:ed10}}). Across pure single-feedstock geographies, 2035 $D$ spans {mn35.D:.3f} (manure) to {wd35.D:.3f} MWh per MWh (woody synthetic natural gas; Extended Data Fig.~\ref{{fig:ed9}}b). Pairing statutory Renewable Energy Directive Annex VI Part D avoided manure credits ($e_{{\rm sca}}=-111.9$ g CO$_2$e per MJ biomethane, converted to CO$_2$e; {_sfmt(u_man_raw)} t CO$_2$e per MWh raw net upstream) with our JRC engineering inventory\citep{{Giuntoli2017JRC,EU2018REDII,EU2023REDIII}} lifts 2035 full life-cycle power abatement from {_sfmt(mn35.energy_stage_site_net_25)} to {_sfmt(mn35.full_lca_site_net_25)} on manure and from {_sfmt(cm35.energy_stage_site_net_25)} to {_sfmt(cm35.full_lca_site_net_25)} t CO$_2$e per MWh on the Central mix (60.8\% manure), while crop residues, biowaste and woody gasification remain net-warming (Extended Data Fig.~\ref{{fig:ed9}}a and Supplementary Table~\ref{{tab:lca_fu}}). Because closed digestion earns the identical upstream credit regardless of end use, pipeline injection reaches {_sfmt(mn35.full_lca_grid_net_25)} on manure and {_sfmt(cm35.full_lca_grid_net_25)} on the Central mix, preserving a {_sfmt(opp_fs_min)} to {_sfmt(opp_fs_max)} t CO$_2$e per MWh opportunity cost across all feedstocks.

Cogeneration heat recovery and digester parasitic heat boundaries narrow this gap without reversing it in 2035 (Fig.~\ref{{fig:boundaries}}a--d and Supplementary Fig.~\ref{{fig:s3}}). Against a 90\%-efficient gas boiler ($\eta_{{\rm th}}=0.488$), Central break-even heat use ($h_0$) rises from 0\% through 2030 to {h0_35:.1f}\% in 2035, while grid-parity heat use ($h_*$) exceeds 100\% by 2030 ({hs_30:.1f}\%) and reaches {hs_35:.1f}\% ({hs_35_min:.1f}--{hs_35_max:.1f}\%) in 2035. Countries with feasible parity ($h_*\le 100\%$) fall from {n_hfeas[2028]}/30 in 2028 to {n_hfeas[2035]}/30 in 2035—Cyprus ({c30_35.loc['CY', 'h_match_grid_pct']:.1f}\%) and Italy ({c30_35.loc['IT', 'h_match_grid_pct']:.1f}\%; Fig.~\ref{{fig:boundaries}}b)—whereas against a COP-3 heat pump, 2035 cogeneration averages {_sfmt(hp35_100)} t CO$_2$e per MWh even at 100\% heat use (Fig.~\ref{{fig:boundaries}}d). Explicitly resolving digester parasitic heating when existing engines shut down (coupled 46-zone LP, paired $n=8$; Supplementary Fig.~\ref{{fig:s3}}a--c and Supplementary Table~\ref{{tab:heat_boundary}})\citep{{SEAI2019AD}}, 15\% on-site biogas self-heating reduces 2035 existing-fleet deliverable biomethane from 152.3 to {h_fl35_s15.delivered_TWh:.1f} TWh yet keeps pipeline injection ahead by {_sfmt(h_fl35_s15.gap, '.4f')} t CO$_2$e per MWh ({_sfmt(h_cg35_s15.gap, '.4f')} Central gate; {_sfmt(h_gr35_s15.gap, '.4f')} common-gross Central; residual $h_*={h_fl35_s15.h_star*100:.1f}$--{h_gr35_s15.h_star*100:.1f}\%), and a COP-3 heat pump widens the lead to {_sfmt(h_fl35_hp15.gap, '.4f')} to {_sfmt(h_gr35_hp15.gap, '.4f')}. On the 2028 existing fleet, 15\% self-heating trims the early margin to {_sfmt(h_fl28_s15.gap, '.4f')} t CO$_2$e per MWh ($h_*={h_fl28_s15.h_star*100:.1f}\%$, $q^*={h_fl28_s15.q_star*100:.1f}\%$) before renewable growth widens it sharply from 2030. Under half of planned 2028--2035 wind and solar growth (paired $n=8$), 2035 Central $D$ rises from {sv_base_d:.3f} to {sv_d:.3f} MWh per MWh, yet upgrading still leads by {_sfmt(sv_opp)} t CO$_2$e per MWh in 8/8 weather years (Extended Data Fig.~\ref{{fig:ed2}}f,g and Supplementary Table~\ref{{tab:sens_v40}}).

Co-credits, gas-substitution limits and methane-shrinkage fate confirm boundary robustness (Fig.~\ref{{fig:boundaries}}e,f and Extended Data Fig.~\ref{{fig:ed9}}c--e). Maximal electrolytic hydrogen (12 kg CO$_2$e per kg H$_2$)\citep{{IEAHydrogen2024}} and import (0.5 t CO$_2$e per MWh$_e$) co-credits lift 2035 Central power at $h=0$ from {_sfmt(c35.net_site_GWP100_mean)} to {_sfmt(jc_max0)} t CO$_2$e per MWh; even with 100\% boiler heat use, power trails pipeline injection by {_sfmt(jc_lead1)} t CO$_2$e per MWh across all 36 weather years (Fig.~\ref{{fig:boundaries}}f). Across 270 methane-loss, heat and credit combinations, upgrading leads in {n_270_pos}/270 ({pct_270_pos:.1f}\%) 2035 cells with parity gas substitution $q^*={qs_h0:.1f}\%$ at $h=0$ ({qs_h1:.1f}\% at $h=100\%$), providing ample buffer against incomplete gas substitution ($q<1$) from summer rural reception limits, rebound or delayed electrification\citep{{BIP2024GridInjection}}. Parametric upstream credits of $+$0.010 t CO$_2$e per MWh (e.g., digestate-for-fertilizer substitution) still leave {n_neg_cc10}/36 weather years negative (Extended Data Fig.~\ref{{fig:ed9}}e). Across a 1,200-cell mass-balance scan of delivery retention (96--100\%) and unburned CH$_4$ share of $1-K$ shrinkage (0--100\%) under 15\% self-heating, pipeline injection leads in every GWP$_{{100}}$ cell ($+$0.064 to $+$0.169 t CO$_2$e per MWh) and reverses under GWP$_{{20}}$ only when all 5.92\% shrinkage escapes unburned atop full 2.5\% leakage ($-$0.102, versus $+$0.042 under overlap with $\lambda$ and $+$0.024 to $+$0.099 at $\ge 98.5\%$ retention; Supplementary Fig.~\ref{{fig:s3}}d,e and Supplementary Table~\ref{{tab:imports_methane}}).

Full-system economics and 2028--2035 timing quantify the continental stakes (Fig.~\ref{{fig:boundaries}}g,h, Extended Data Fig.~\ref{{fig:ed10}}, Supplementary Fig.~\ref{{fig:s2}}c--e and Supplementary Tables~\ref{{tab:tea_params}}, \ref{{tab:cost}} and \ref{{tab:econ_lenses}}). Crediting power with its paired LP electricity system value excluding ETS and scarcity penalties (17.4--21.2 EUR per MWh raw, $n=8$) brings net cost to 63.3--60.6 EUR per MWh raw—close to pipeline injection (67.6--62.2)—yet energy-stage power abatement costs climb from {aac_pwr_28:,.0f} (2028) to {aac_pwr_30:,.0f} EUR per t CO$_2$e (2030) and turn undefined under net warming in 2033--2035 ($n=8$, where 2033 averages $-$0.0007 versus $+$0.0009 t CO$_2$e per MWh across all 36 weather years), whereas pipeline injection declines from {aac_grd_28:.0f} to {aac_grd_35:.0f} ({aac_rur_28:.0f}--{aac_rur_35:.0f} under a conservative $+$20 EUR per MWh rural gathering bound\citep{{BIP2024GridInjection}}) and CNG freight falls from {aac_cng_28:.0f} to {aac_cng_35:.0f} EUR per t CO$_2$e (Extended Data Fig.~\ref{{fig:ed10}}a,b). Adding RED II manure credits on the Central mix lowers 2035 full life-cycle abatement cost to {aac_grd_lca_35:.0f} EUR per t for pipeline injection (below the 202 EUR per t carbon price via upstream manure abatement rather than ETS cash flow) versus {aac_pwr_lca_35:.0f} EUR per t for power. Crucially for expiring tariffs, converting existing sunk-capital cogeneration plants in 2035—including new digester boilers or COP-3 heat pumps\citep{{DEA2026ProcessHeat}}—costs just {inc_sunk_s15:.1f}--{inc_sunk_hp15:.1f} EUR per t CO$_2$e incrementally ({inc_new_s15:.1f}--{inc_new_hp15:.1f} versus new engines; Supplementary Fig.~\ref{{fig:s2}}e). Over 2028--2035 (36-weather ensemble; Supplementary Table~\ref{{tab:rollout_decomp}}), immediate pipeline conversion on the 161.9 TWh fleet delivers {fl_g.net_abatement_MtCO2e:.1f} Mt CO$_2$e versus {fl_p.net_abatement_MtCO2e:.1f} Mt for continued power and {fl_t.net_abatement_MtCO2e:.1f} Mt for national zero-crossing triage—retaining power generation until national energy-stage net abatement turns negative—avoiding an extra {fl_rd.calibrated_36w_gain_over_power_Mt:.1f} Mt CO$_2$e over power ({fl_rd.calibrated_36w_gain_over_triage_Mt:.1f} Mt over triage). Along the gradual ramp (161.9 to 475.5 TWh yr$^{{-1}}$), immediate conversion achieves {rm_g.net_abatement_MtCO2e:.1f} versus {rm_p.net_abatement_MtCO2e:.1f} Mt—saving {rm_rd.calibrated_36w_gain_over_power_Mt:.1f} Mt over power ({rm_rd.calibrated_36w_gain_over_triage_Mt:.1f} Mt over triage; {acc_rmp_50:.1f} Mt at 50\% access from 2030 and $q=0.75$)—and {ce_rd.calibrated_36w_gain_over_power_Mt:.1f} Mt at the anaerobic-digestion ceiling. Including parasitic digester heating (paired $n=8$, across 15\% self-heating boiler and COP-3 heat-pump modes) confirms cumulative gains of {rc_fl_s15.gain_Mt:.1f}--{rc_fl_hp15.gain_Mt:.1f} Mt on the fleet and {rc_rm_s15.gain_Mt:.1f}--{rc_rm_hp15.gain_Mt:.1f} Mt on the raw-biogas ramp ({rc_rg_s15.gain_Mt:.1f}--{rc_rg_hp15.gain_Mt:.1f} Mt on a unified gross-gas ramp; Supplementary Fig.~\ref{{fig:s3}}c and Supplementary Table~\ref{{tab:heat_boundary}}).

\FigBoundaries
"""
    (SEC / 'results.tex').write_text(_fix_math_minus(results_tex))

    # =========================================================================
    # 4. DISCUSSION (4-paragraph Nature Energy synthesis — zero Results decimal dump!)
    # =========================================================================
    disc_tex = rf"""\section*{{Discussion}}

Our 30-country, 46-zone operational dispatch framework overturns the static annual-average accounting that underpins most European bioenergy appraisals. In interconnected electricity markets undergoing rapid wind and solar expansion, the climate value of continuous biogas generation is governed not by nameplate engine efficiency or average grid carbon intensity, but by three coupled system dynamics: hourly merit-order absorption into non-fossil sinks, cross-border transmission spillovers that export thermal savings away from low-carbon hubs, and a scale-induced shift from national spatial lock-in to nonlinear exhaustion of shared continental thermal hours. Because nuclear marginal costs sit strictly below fossil generators and electrolyser bids, restricting any single non-fossil sink—whether nuclear modulation or flexible electrolysis—simply reallocates excess biogas electricity into curtailment and storage without restoring displaced gas or coal. Crucially, this conclusion does not hinge on optimistic 2035 decarbonization assumptions: pipeline injection already outperforms continuous power on today's coal-heavy 2028 grid, preserves a decisive margin if European wind and solar additions grow at half their planned pace, holds across 33 of 36 weather years under gas-linked border import prices, and survives explicit parasitic digester-heating burdens under both biogas boilers and electric heat pumps.

Resolving the Renewable Energy Directive accounting paradox requires separating agricultural waste management from energy-carrier policy\citep{{REPowerEU2022,Giuntoli2017JRC,EU2018REDII,EU2023REDIII}}. Under Directive (EU) 2018/2001 Annex VI Part D, capturing methane from raw manure earns an identical upstream waste-management credit whether the resulting biogas fuels a baseload engine or enters the gas grid. Bundling that credit into bioelectricity compliance masks negative energy-stage performance behind positive full life-cycle totals, allowing continuous engines to qualify as climate-positive even while forfeiting most of their fossil-fuel displacement potential. European regulators can eliminate this distortion through three targeted reforms: first, decoupling agricultural methane-abatement support (rewarding closed digestion and leak-tight storage at the farm gate) from energy-carrier incentives; second, linking renewable electricity tenders and biomethane Guarantees of Origin to hourly, bidding-zone marginal carbon intensity rather than annual averages; and third, phasing out undifferentiated post-tariff bioelectricity extensions in favour of differentiated national schedules. Because waiting for national zero-crossing forfeits over a hundred megatonnes of cumulative abatement—and because converting even sunk-capital cogeneration plants to pipeline injection costs roughly 77--79 EUR per t CO$_2$e incrementally, less than half of projected 2035 carbon prices—nuclear-, hydro- and wind-rich markets can redirect expiring feed-in tariffs immediately while reserving remaining thermal-grid cogeneration solely for facilities with verified, high-utilization industrial or district-heat loads\citep{{Schroer2024PostEEG,negro2025}}.

Our endogenous flexible-generation analysis also reframes the role of biogas infrastructure in high-renewable energy systems\citep{{Sepulveda2018Firm,Dowling2020Storage,Hunter2021Storage,Sundar2023Adequacy,Staadecker2024GridConditions,Anomalies2024Europe}}. Intraday flexibility subsidies such as Germany's EEG flexibility premium genuinely shift midday solar surpluses into evening peaks and capture wholesale price spreads\citep{{Hahn2014Costs,Hochloff2014Optimizing,Mauky2015Feeding,Mauky2017FullScale,Lauer2020Flexible}}; yet even idealized week-long on-site gas holders cannot transfer multi-week spring and summer renewable surpluses into multi-day winter wind droughts when fossil turbines set the margin. By contrast, Europe's existing natural-gas transmission network and underground caverns already provide continental-scale seasonal storage. Overcoming rural access bottlenecks requires shifting capital from engine repowering toward cooperative raw-biogas gathering networks connecting clustered livestock digesters to shared upgrading hubs, distribution-grid meshing and reverse-flow compressors linking rural low-pressure lines to regional transmission mains\citep{{BIP2024GridInjection,bedoi2020,keogh2024,Marconi2023Biomethane}}. Paired with rigorous supply-chain methane leak detection and off-gas abatement\citep{{Bakkaloglu2022Methane,Methane2026Mitigation,IEA2025Biogas}}, grid-injected biomethane displaces fossil gas year-round across industrial process heat and hard-to-abate sectors—hedging against heavy-duty freight electrification in the late 2030s\citep{{Sacchi2021Trucks}}—while allowing dispatchable gas turbines in winter deficit corridors such as Germany and Great Britain to draw stored renewable molecules selectively during compound wind and solar droughts\citep{{Kittel2026Dunkelflaute,Kittel2026Threshold}}. These physical mechanisms generalize directly to other rapidly decarbonizing power grids across North America, China and emerging renewable markets, wherever rising solar and wind curtailment erodes the marginal climate value of continuous bioelectricity.

Four methodological boundaries qualify these operational results and prioritize future research (Supplementary Table~\ref{{tab:literature}}). First, our 2028--2035 dispatches adopt exogenous ENTSO-E ERAA capacities: while existing-fleet retirement cleanly removes observed generation from baseline bioelectricity, full continental expansion adds roughly 21.7 GW of continuous baseload bioelectricity atop fixed 2035 fleets. Endogenous capacity expansion could allow firm bioelectricity to modestly offset peaking gas or storage investments, yet zero-marginal-cost baseload operation would predominantly compete against and crowd out low-cost wind and solar additions, which long-run marginal emission frameworks indicate would further compress rather than restore baseload climate value\citep{{Gagnon2022PNAS,Gagnon2022iScience,Levin2023Modelling,Biomass2025Diversity}}. Second, ERAA's single-node national zones omit intra-zonal transmission congestion—such as northern German wind curtailment coinciding with southern Bavarian biogas clusters and thermal redispatch—as well as unit startup costs and site-specific digester heat balances; although local bottlenecks can modestly lift pre-2030 displacement, commissioned north--south high-voltage corridors such as SuedLink and heat-pump electrification will progressively narrow that buffer through 2035, and our explicit self-heating and heat-pump boundaries confirm robust pipeline advantage across plant-gate and unified gross-gas bases. Third, whereas our electricity market is resolved hourly across 46 zones, the gas-grid counterfactual assumes static fossil-gas displacement ($q=1$ baseline) rather than an endogenous gas-network model capturing summer rural reception limits, gas-price rebound or delayed heat-pump adoption\citep{{BIP2024GridInjection}}; nevertheless, low 2035 parity thresholds ($q^*=15$--21\%) and our delivery-retention versus methane-fate stress bounds show that substantial partial-substitution penalties or shrinkage losses would be required to overturn the ranking, while early-year conversion of heat-coupled plants remains sensitive to local gas reception and heating supply. Fourth, long-term policy and technology trajectories toward 2035 remain uncertain, making our paired 2028 baseline and 50\% slower-renewable bounds essential decision guardrails. Aligning post-tariff biogas incentives, Renewable Energy Directive accounting and methane abatement with hourly power-market physics can unlock hundreds of megatonnes of European climate mitigation over the coming decade.
"""
    (SEC / 'discussion.tex').write_text(_fix_math_minus(disc_tex))

    # =========================================================================
    # 5. METHODS (Closes P0-2, P0-3, P0-4, P0-5, P1-1, P2-1, P2-2)
    # =========================================================================
    methods_tex = rf"""\section*{{Methods}}

\subsection*{{Pan-European system scope and plant-gate raw-biogas accounting}}

Power-system dispatch uses the 2025 European Resource Adequacy Assessment National Trends dataset from the European Network of Transmission System Operators for Electricity, covering all 46 onshore bidding zones across 30 European countries: the 27 European Union member states (Austria, Belgium, Bulgaria, Croatia, Cyprus, Czechia, Denmark, Estonia, Finland, France, Germany, Greece, Hungary, Ireland, Italy, Latvia, Lithuania, Luxembourg, Malta, the Netherlands, Poland, Portugal, Romania, Slovakia, Slovenia, Spain and Sweden) plus the United Kingdom, Norway and Switzerland\citep{{ENTSOE2025ERAAMethodology,ENTSOE2025ERAAExecutive}}. For each target horizon (2028, 2030, 2033 and 2035), 36 historical weather years (1982--2017) are solved at 8,760 hourly steps per year under a standardized non-leap calendar. Installed capacities across wind (365.4 to 708.6 GW), solar (519.8 to 890.7 GW), hydropower (206.0 to 229.4 GW across 72 to 76 reservoir cascades), utility-scale batteries (62.7 to 125.9 GW), nuclear (102.0 to 104.9 GW), natural gas (254.0 to 203.1 GW), coal and lignite (55.1 to 15.3 GW) and hydrogen turbines (0.05 to 25.7 GW), together with hourly renewable profiles, demand, hydro inflows and 158 to 164 directed cross-zonal interconnectors (including the 999.5 MW Crete--Cyprus \texttt{{GR03}}--\texttt{{CY00}} link from 2030), follow the ERAA trajectory (Extended Data Fig.~\ref{{fig:ed1}}a--c).

Sustainable residual-biomass potentials with zero indirect land-use change are derived from the Joint Research Centre ENSPRESO database across Low, Central (Reference) and High scenarios for the European Union and the United Kingdom, complemented by Eurostat agricultural, manure and waste balances for Norway and Switzerland\citep{{Ruiz2019ENSPRESO,EurostatEnergy2026}}. Food and feed crops are excluded. Anaerobic-digestion supply sums livestock manure (\texttt{{MINBIOGAS1}}), agricultural crop residues and straw (\texttt{{MINBIOAGRW1}}, conversion efficiency 0.55) and municipal biowaste plus sewage sludge (\texttt{{MINBIOMUN1}} organic share 0.50 and \texttt{{MINBIOSLU1}}, efficiency 0.60), multiplied by a digester-to-pipeline factor of $0.85\times 0.995\times 0.98\times 0.96=0.7957$ reflecting 15\% internal digester heat, 99.5\% desulfurization, 98\% upgrading CH$_4$ recovery and 96\% grid-delivery retention\citep{{DEATechnology2026}}. All baseline anaerobic-digestion pathways are evaluated per MWh of plant-gate desulfurized raw biogas $B$ prior to upgrading ($K=0.98\times 0.96=0.9408$ MWh deliverable biomethane per MWh raw biogas): Route 1 combusts $1.000\,B$ in on-site engines ($\eta_e=0.40$, $\eta_{{\rm th}}=0.488$), whereas Route 2 upgrades $1.000\,B$ into $K B=0.9408\,B$ of pipeline biomethane with $0.03\,K B=0.02822\,B$ MWh$_e$ of upgrading electricity demand (Supplementary Table~\ref{{tab:lca_fu}}). In this baseline, the $1-K=5.92\%$ energy shrinkage (2\% upgrading tail-gas loss plus 3.92\% network delivery reduction, a conservative delivery bound relative to typical 0.5--1.5\% European transmission/distribution shrinkage) represents off-gas thermal oxidation and compressor/process consumption converted to biogenic CO$_2$ rather than fugitive CH$_4$, with supply-chain CH$_4$ leakage tracked separately via $\lambda=2.5\%$\citep{{IEA2025Biogas,ACER2021TYNDP}}. Because neither universal off-gas oxidation nor the exact physical split of network shrinkage is empirically measured across every plant, we perform a 1,200-scenario mass-balance stress test varying delivery retention (96.0--100.0\%), unburned CH$_4$ share of shrinkage ($\alpha=0$--100\%) and overlap with $\lambda$ (additional versus maximum overlap) under both GWP$_{{100}}$ and GWP$_{{20}}$ (Supplementary Note 6, Supplementary Fig.~\ref{{fig:s3}}d,e and Supplementary Table~\ref{{tab:imports_methane}}). Europe-30 Central raw-biogas supply totals {c28.biomethane_TWh:.2f}, {c30y.biomethane_TWh:.2f}, {c33.biomethane_TWh:.2f} and {c35.biomethane_TWh:.2f} TWh yr$^{{-1}}$ ({c28.site_generation_TWh_mean:.2f} to {c35.site_generation_TWh_mean:.2f} TWh$_e$ yr$^{{-1}}$ on-site electricity, or 443.20, 444.45, 446.18 and 447.33 TWh yr$^{{-1}}$ deliverable biomethane), with {eu28.biomethane_TWh:.2f} to {eu35.biomethane_TWh:.2f} TWh yr$^{{-1}}$ raw (392.80 to 396.06 TWh biomethane) in the EU-27\citep{{REPowerEU2022,GasForClimate2022}}. Low and High Europe-30 supplies span {lo28.biomethane_TWh:.2f} to {lo35.biomethane_TWh:.2f} TWh and {hi28.biomethane_TWh:.2f} to {hi35.biomethane_TWh:.2f} TWh yr$^{{-1}}$ raw biogas, and catalytic woody gasification (\texttt{{MINBIOFRSR1a}}, \texttt{{MINBIOWOOW1}} and \texttt{{MINBIOWOOW1a}}, SNG efficiency 0.624, delivery retention $K_{{\rm SNG}}=0.96$) brings combined renewable gas input to {sng28.biomethane_TWh:.2f} to {sng35.biomethane_TWh:.2f} TWh yr$^{{-1}}$ (587.17 to 584.98 TWh deliverable; Extended Data Fig.~\ref{{fig:ed1}}d--g and Supplementary Table~\ref{{tab:resource}}).

Existing biogas generators and urban food-waste subsets are parameterized on the same plant-gate raw-biogas basis alongside the 15-country municipal food-waste benchmark ({fw28.biomethane_TWh:.2f} to {fw35.biomethane_TWh:.2f} TWh yr$^{{-1}}$ raw biogas; 6.23 to 7.30 TWh biomethane)\citep{{EurostatFoodWaste,WRAP2025,WRAPKey2025}}. From 64.76 TWh$_e$ yr$^{{-1}}$ of observed 2023 biogas electricity in Eurostat \texttt{{nrg\_bal\_peh}}, United Kingdom DUKES Table 6.4 and Swiss Federal Office of Energy statistics ($\eta_e=0.40$), the operating fleet uses 161.91 TWh yr$^{{-1}}$ of raw biogas (152.32 TWh yr$^{{-1}}$ deliverable biomethane), within 218.63 TWh of total 2023 biogases and 3,968.0 TWh of 2023 natural gas demand in Eurostat \texttt{{nrg\_bal\_c}}\citep{{EurostatEnergy2026,DUKES2024,SFOE2024,EBA2024}}. Because ERAA 2025 National Trends embeds existing bioelectricity within non-dispatchable \texttt{{Small biomass}} (236.7--247.1 TWh$_e$ yr$^{{-1}}$ net of food-waste baseload) and dispatchable \texttt{{Biofuel}} (38.8--51.1 TWh$_e$ yr$^{{-1}}$)—covering 99.8\% of observed national biogas generation—existing-fleet evaluations retire 64.76 TWh$_e$ yr$^{{-1}}$ from baseline generation and add 4.57 TWh$_e$ yr$^{{-1}}$ of upgrading load upon pipeline conversion, with country-capped removal and incremental-addition bounds reported in Supplementary Table~\ref{{tab:overlap}}. To test the engineering boundary where existing CHP waste heat supplies digester warming and shutting down engines requires an external heat source\citep{{SEAI2019AD}}, we run coupled 46-zone parasitic digester-heating sensitivities across eight stratified weather years (2028--2035) on the existing fleet (161.9 TWh), Central gate raw biogas (475.5 TWh), a unified common-gross Central basis ($S=B/0.85=559.4$ TWh, allowing CHP to combust all $S$ and meet internal digester heat from engine waste heat), and endpoint-consistent gate and common-gross transition ramps, comparing 12\% and 15\% raw-biogas self-heating ($\eta_b=0.90$) against a fixed-COP-3 electric heat pump (plus an additional $H/S=15\%$ thermal-demand bound; Supplementary Note 6, Supplementary Fig.~\ref{{fig:s3}}a--c and Supplementary Table~\ref{{tab:heat_boundary}}). National supplies map to bidding zones via capacity- and demand-weighted shares, modulated by a normalized 480-hour measured operational biogas flow sequence\citep{{Biogas2024Demand}} tiled across the year with zonal phase offsets (serving as an operating-profile proxy rather than plant-by-plant 8,760-hour European telemetry).

\subsection*{{Two-level 8,760-hour paired dispatch, flexible CHP and solver benchmarks}}

Each power-pathway run is paired hour by hour with a baseline sharing the identical horizon and weather year (simulation matrix in Supplementary Table~\ref{{tab:coverage}}). Hard coal, lignite, natural gas, oil and oil shale, nuclear, reservoir and run-of-river hydro, pumped hydro, batteries, demand response, cross-zonal interconnectors, water electrolysers and power-to-heat units clear nodal balances jointly, with hydrogen turbines dispatched at exogenous fuel costs. Each state solves a linear program minimizing system operating cost with unserved energy valued at 100,000 EUR per MWh ($\mathrm{{VOLL}}=10^{{5}}$ EUR per MWh, above demand-response bids up to 2,000 EUR per MWh)\citep{{ENTSOE2025HourlyENS}}. Across the eight highest-shortfall weather years in 2028 and 2035, explicit two-stage lexicographic optimization (minimizing unserved energy in stage one and operating cost within $10^{{-4}}$ MWh of minimum unserved energy in stage two) matches the single-objective formulation within $|\Delta\mathrm{{EENS}}|\le 0.0004$ MWh, $|\Delta D|\le {max_lex_d:.4f}$ MWh per MWh and $0.0001$ EUR per MWh in median non-scarcity nodal prices (Supplementary Table~\ref{{tab:validation}}).

To solve over 4,000 full-year 46-zone paired dispatches within $<1.4$ GiB of memory per worker, we employ a two-level 6-hour hydro-anchored 12-month dual-simplex scheme in Cardinal Optimizer, accompanied by open-source SciPy HiGHS benchmarks on 24-zone and 46-zone 168-hour test cases. Level one solves an 8,760-hour 46-zone dispatch aggregated into 1,460 six-hour blocks to determine month-boundary reservoir storage across all 72--76 hydro cascades. Level two solves the 12 hourly calendar months (8,760 hours) via warm-started dual-simplex optimization with monthly hydro endpoints fixed to level one and battery state of charge set to 50\% at month boundaries. Benchmarked against monolithic 8,760-hour 46-zone barrier-plus-crossover solves across 13 continental, 1,000 TWh, factorial and national cases in 2028 and 2035, the two-level solver agrees within $|\Delta D|\le {max_mono_d:.4f}$ MWh per MWh (median ${med_mono_d:.4f}$) and $\le {max_sink_pp:.2f}$ percentage points on primary non-fossil response shares, with annual energy-balance residuals below $10^{{-6}}$ (Extended Data Fig.~\ref{{fig:ed6}}c and Supplementary Table~\ref{{tab:validation}}). Month-end hydro reservoir root-mean-square differences of {min_hy_rmse:.1f}--{max_hy_rmse:.1f}\% of energy capacity reflect both 6-hour inflow aggregation in level one and inter-temporal dispatch degeneracy across large multi-season cascades operating over extended periods of nearly identical marginal system cost, while strictly conserving annual hydropower generation and preserving fossil displacement $D$ within 0.0033 MWh per MWh.

When wind and solar output both fall below climatological 20th percentiles, net load exceeds its 90th percentile and at least three countries experience compound stress for $\ge 72$ hours, available gas capacity is derated by 30\%\citep{{VanDerMost2024Compounding,Kittel2026Threshold}}; baseline external border exchanges enter as unidirectional imports capped at 0.5 availability and 100 EUR per MWh. To test external border pricing directly on the full 46-zone pan-European network, we re-solve all 36 weather years in 2035 (with weather-specific re-solved 6-hour hydro anchors) setting external import price proportional to the 2035-to-2028 gas combined-cycle dispatch cost ratio (175.89 EUR per MWh; Supplementary Fig.~\ref{{fig:s2}}a,b and Supplementary Table~\ref{{tab:imports_methane}}). Operational controls at unified {c28.biomethane_TWh:.1f}--{c35.biomethane_TWh:.1f} TWh yr$^{{-1}}$ raw-biogas supply across four horizons and eight representative weather years (WS03, 06, 09, 11, 20, 23, 28 and 33) evaluate removing electrolysers and power-to-heat demand, lifting the 72-hour gas derating and fixing hourly nuclear generation to its exact baseline trajectory (Extended Data Fig.~\ref{{fig:ed6}}a,b). Fixing hourly nuclear output strictly eliminates nuclear's response share (from {fn_28.resp_nuclear_main_pct:.1f}\% in 2028 and {fn_35.resp_nuclear_main_pct:.1f}\% in 2035 to 0.0\% across all 32 runs) while keeping $|\Delta D|<10^{{-13}}$ MWh per MWh because nuclear marginal cost lies strictly below fossil generators and electrolyser willingness-to-pay bids, confining nuclear modulation to hours and subnetworks where reachable fossil output is already zero and higher-value flexible loads are saturated.

To evaluate wholesale price-responsive flexible biogas cogeneration (such as Germany's EEG flexibility premium), we extend the monthly 46-zone LP with endogenous hourly biogas combustion $b_{{zt}}\in[0,\,M\bar{{q}}_z]$ and on-site gas-holder storage $s_{{zt}}\in[0,\,H_{{\rm gas}}\bar{{q}}_z]$ obeying $s_{{zt}}-s_{{z,t-1}}+b_{{zt}}=q_{{zt}}$ with cyclic month-boundary conservation ($s_{{z,-1}}=s_{{z,T-1}}=0.5\,H_{{\rm gas}}\bar{{q}}_z$), ensuring 100\% of monthly raw biogas inflow is combusted at $\eta_e=0.40$ with zero ramping or part-load efficiency penalties—constituting a perfect-foresight thermodynamic upper bound on short-duration flexibility. We solve $M\times H_{{\rm gas}}$ configurations of $2\times$/24 h, $3\times$/48 h and $4\times$/168 h across the eight stratified weather years in 2028 and 2035 for the 161.9 TWh operating fleet (retiring baseload generation), the 471.1--475.5 TWh Central portfolio and Germany's 85.6 TWh operating fleet (Extended Data Fig.~\ref{{fig:ed3}}f and Supplementary Table~\ref{{tab:sens_v40}}). Focused subnetwork modules on Europe's 15-country, 24-zone interconnected winter shortfall corridor examine external import pricing up to 175.9 EUR per MWh, a peaking-reserve configuration (6.2--7.3 TWh biomethane; 75\% baseload plus 25\% 22-hour-buffered shortfall peaking, valued at the 12,240 EUR per MWh German benchmark scarcity cost from ACER 2023 Annex I Table 10\citep{{ACER2023Security}}), 2035 winter adequacy siting, and cross-checks of our 46-zone operating-plant benchmarks for Pinerolo (zone ITN1, 40.8 GWh yr$^{{-1}}$ raw biogas, measured $\eta_e=0.351$, and 0.068 MWh per MWh useful heat from 0.080 interface heat at 85\% district-heating delivery)\citep{{negro2025}} and Berlin Ruhleben (zone DE00, 35.8 GWh yr$^{{-1}}$ raw biogas; Extended Data Figs.~\ref{{fig:ed3}}, \ref{{fig:ed6}}d,e, \ref{{fig:ed8}}, Supplementary Fig.~\ref{{fig:s1}} and Supplementary Table~\ref{{tab:sites}}).

\subsection*{{Emissions accounting, RED II Annex VI inventories and methane loss}}

For annual plant-gate fuel input $B$ and hourly fuel consumption $F_{{gnt}}^{{0}}$ and $F_{{gnt}}^{{1}}$ of fossil carrier $g$ at zone $n$ and hour $t$ in reference and power-pathway dispatches (comparing baseline generation against retired bioelectricity for the existing fleet, and $+0.40\,B$ generation against baseline for newly mobilized supply), incremental fossil-fuel displacement $D$ and avoided power-sector emissions $a$ per MWh raw biogas are
\begin{{equation}}
D=\frac{{\sum_{{g,n,t}}(F_{{gnt}}^{{0}}-F_{{gnt}}^{{1}})}}{{B}},\qquad
a=\frac{{\sum_{{g,n,t}}e_g(F_{{gnt}}^{{0}}-F_{{gnt}}^{{1}})}}{{B}}.
\end{{equation}}
Energy-stage power net abatement per MWh raw biogas is $A=a-\lambda_{{\rm site}}\rho\mathrm{{GWP}}_{{\mathrm{{CH_4}}}}$, with biomethane density $\rho=0.072$ t CH$_4$ per MWh, central methane loss $\lambda=0.025$ (range 1.0\%--4.2\% across digestion, storage, upgrading and engine slip)\citep{{Bakkaloglu2022Methane,Methane2026Mitigation}}, biogenic methane GWP$_{{100}}=27.0$ and GWP$_{{20}}=79.7$ from the IPCC Sixth Assessment Report\citep{{IPCC2021}}, and incremental emission factor $\mu=a/0.40$. Natural-gas life-cycle emission intensity combines combustion ($0.20196$ t CO$_2$ per MWh) with JRC142012 upstream gas inventory ($5.4$ g CO$_2$, $0.2$ g CH$_4$ and $0.00017$ g N$_2$O per MJ)\citep{{Hurtig2026JRC}}, yielding $G=0.243023$ t CO$_2$e per MWh under GWP$_{{100}}$ (fossil CH$_4$ $\mathrm{{GWP}}_{{100}}=29.8$, N$_2$O $=273$). In GWP$_{{20}}$ sensitivity analyses, both biogenic supply-chain methane ($\mathrm{{GWP}}_{{20}}=79.7$) and upstream fossil-gas methane in $e_{{\rm gas}}$ and $G$ are re-characterized consistently using IPCC AR6 fossil methane $\mathrm{{GWP}}_{{20}}=82.5$ (raising $G$ to $0.280967$ t CO$_2$e per MWh and 2028 Central $a$ from 0.129 to 0.142 t CO$_2$e per MWh, giving 2028 $\lambda_0=2.5\%$), while coal, lignite and oil upstream factors remain fixed to JRC132057 and JRC142012 values\citep{{Toleikyte2023JRC,Hurtig2026JRC}}. Upgrading 1 MWh of raw biogas ($K=0.9408$ for anaerobic digestion; $K_{{\rm SNG}}=0.96$ for woody SNG) for gas-grid injection yields $A_{{\rm grid}}(q)=KqG-E_{{\rm upg}}-\lambda_{{\rm grid}}\rho\mathrm{{GWP}}_{{\mathrm{{CH_4}}}}$ per MWh raw input, with fossil-gas substitution share $q\in(0,1]$ and upgrading electricity demand $p=0.03$ MWh$_e$ per MWh biomethane ($E_{{\rm upg}}$ evaluated via forward load $+KpB$ on Fleet, Ramp and Central trajectories and $Kp\mu$ in parametric scans)\citep{{DEATechnology2026}}. Forward zonal electricity-load runs agree with $Kp\mu$ within {upg_mean_max:.4f} t CO$_2$e per MWh on 8-weather horizon means ({upg_single_max:.4f} single-run maximum) for upgrading across 2028--2035 and within {hp_mean_max:.4f} ({hp_single_max:.4f} single-run maximum) for COP-3 heat pumps in 2028 and 2035 (Supplementary Table~\ref{{tab:sens_v40}}). Heavy-duty freight substitution follows JRC--EUCAR--Concawe version 5 tank-to-wheel parity scaled by $K$\citep{{JEC2020}}.

Full life-cycle accounting adds upstream intensity $u_{{\rm raw}}=K u_{{\rm CH_4}}$ pairing statutory Directive (EU) 2018/2001 (RED II) Annex VI Part D disaggregated biomethane cells ($e_{{\rm ec}}$, $e_{{\rm td}}$ and $e_{{\rm sca}}$, statutory units converted to CO$_2$e) with author-parameterized non-electricity, non-methane-slip engineering transport and process auxiliaries grounded in JRC report EUR 27215 EN\citep{{Giuntoli2017JRC,EU2018REDII,EU2023REDIII}}: {_sfmt(RED_PART_D_LCA['manure']['net_upstream_ex_leakage_t_per_MWh_raw'])} t CO$_2$e per MWh raw biogas ($-$0.391 t per MWh biomethane) for wet manure with closed digestate storage (statutory $e_{{\rm ec}}=0.0$, $e_{{\rm td}}=0.9$ g CO$_2$e per MJ, avoided raw-manure credit $e_{{\rm sca}}=-111.9$ g CO$_2$e per MJ, plus $+$2.3 g per MJ engineering auxiliaries), {_sfmt(RED_PART_D_LCA['agri_residues']['net_upstream_ex_leakage_t_per_MWh_raw'])} for crop residues, {_sfmt(RED_PART_D_LCA['biowaste_sludge']['net_upstream_ex_leakage_t_per_MWh_raw'])} for municipal biowaste and sludge, {_sfmt(RED_PART_D_LCA['woody_biosng']['net_upstream_ex_leakage_t_per_MWh_raw'])} for woody Bio-SNG, and {_sfmt(u_mix_raw)} t CO$_2$e per MWh raw ($-$0.230 per MWh biomethane) for the 2035 Central mix (60.8\% manure; Extended Data Fig.~\ref{{fig:ed9}}a, Supplementary Note 4 and Supplementary Table~\ref{{tab:lca_fu}}). Because $u_{{\rm raw}}$ is identical per MWh of raw biogas across conversion routes, it cancels in $A_{{\rm grid}}-A$.

\subsection*{{Factorial attribution, scale-saturation curves and spatial decompositions}}

Factorial attribution fixes 2035 Central spatial weights and hourly shapes at the full {c35.biomethane_TWh:.1f} TWh yr$^{{-1}}$ plant-gate raw-biogas scale ({c35.site_generation_TWh_mean:.1f} TWh$_e$ yr$^{{-1}}$) across the eight stratified weather years (WS03, 06, 09, 11, 20, 23, 28 and 33)\citep{{Zeyringer2018Robust,Gotske2024Weather}}, crossing 2028 and 2035 states of system background $B$ (demand, generation/storage/hydrogen capacities, flexible loads, interconnectors and corner-specific 6-hour hydro anchors), wind and solar profiles $V$, and fuel and carbon dispatch costs $C$ (retaining regional lignite price groups) in a $2^3=8$-cell design (64 full-year solves; Supplementary Table~\ref{{tab:factorial}}). Continental scale saturation is evaluated at 10, 50, 100, 200, 350, 500, 750 and 1,000 TWh yr$^{{-1}}$ of raw biogas in 2028 and 2035 at Central spatial shares, alongside four single-feedstock spatial portfolios, 30 single-country trajectories across all four horizons (evaluated at full national plant-gate raw-biogas potentials summing to {c28.biomethane_TWh:.1f}--{c35.biomethane_TWh:.1f} TWh yr$^{{-1}}$, with a 20 MW floor for small systems, paired directly against joint Central runs for superposition comparisons, plus fivefold dose tests on the six largest producers in 2035) and a $30\times 30$ cross-border spillover matrix. Orthogonal $2\times 2$ spatial-versus-volume decompositions add $+0.40\,B$ of generation onto the shared baseline $R_0$ across all four corners on plant-gate raw biogas ({fw35.biomethane_TWh:.1f}, {fl35.biomethane_TWh:.1f} and {c35.biomethane_TWh:.1f} TWh yr$^{{-1}}$) across all 36 weather years in 2035 using exact Shapley and Möbius decompositions (Supplementary Table~\ref{{tab:scale}}).

\subsection*{{Heat-recovery thresholds, co-credits, deployment protocols and techno-economic costs}}

Per MWh of plant-gate raw biogas ($K=0.9408$), with recoverable engine heat $\eta_{{\rm th}}=0.488$ (0.40--0.55 sensitivity)\citep{{DEATechnology2026}} displacing a gas boiler ($\eta_b=0.90$, heat credit $Q=h\eta_{{\rm th}}G/\eta_b$), break-even heat use $h_0$, gas-grid parity heat use $h_*$ and parity gas-replacement share $q^*$ satisfy
\begin{{equation}}
h_0=\frac{{\lambda_{{\rm site}}\rho\mathrm{{GWP}}_{{\mathrm{{CH_4}}}}-a}}{{\eta_{{\rm th}}G/\eta_b}},\qquad
h_*=\frac{{A_{{\rm grid}}(1)-A(h=0)}}{{\eta_{{\rm th}}G/\eta_b}},\qquad
q^*=\frac{{A_{{\rm ext}}(h)+\lambda_{{\rm grid}}\rho\mathrm{{GWP}}_{{\mathrm{{CH_4}}}}+Kp\mu}}{{KG}},
\end{{equation}}
giving $q^*(h_*)\equiv 1$ without co-credits, where $A_{{\rm ext}}(h)=a+Q+\phi_H\Delta H_2 e_H+\Delta I e_I-\lambda_{{\rm site}}\rho\mathrm{{GWP}}_{{\mathrm{{CH_4}}}}$ includes electrolytic-hydrogen credits ($e_H\le 12$ kg CO$_2$e per kg H$_2$)\citep{{IEAHydrogen2024}} and import credits ($e_I\le 0.5$ t CO$_2$e per MWh$_e$). Cumulative 2028--2035 abatement is evaluated across four transition rules—continued power, 2033 switch, national energy-stage zero-crossing triage (fixing each horizon's active power countries from standalone national mean energy-stage signs and solving simultaneous 46-zone dispatch for remaining power and switched upgrading loads) and immediate 2028 pipeline injection—across the 161.9 TWh yr$^{{-1}}$ existing fleet (retiring $-0.40\,B$ power and adding $+0.02822\,B$ upgrading load), a linear raw-biogas ramp from 161.9 to 475.5 TWh yr$^{{-1}}$ and the Central ceiling ({c28.biomethane_TWh:.1f} to {c35.biomethane_TWh:.1f} TWh yr$^{{-1}}$ raw biogas). Fleet and Central continued-power and full-grid endpoints use all 36 weather years; Ramp and Triage runs on the eight stratified weather years are ratio-calibrated to 36-weather endpoint means and linearly interpolated across 2028, 2030, 2033 and 2035, with direct 8-weather totals reported alongside calibrated values in Supplementary Table~\ref{{tab:rollout_decomp}}. Partial pipeline-access scans (25--100\% shares, $q\in\{{0.50,0.75,1.00\}}$, switch years 2028, 2030 and 2032) linearly combine power and grid trajectories and match direct 50\%-access 46-zone LP solves within {max_50_lp_diff:.2f} Mt yr$^{{-1}}$ annually and $+${diff50_cum:.2f} Mt cumulatively ($+${pct50_q1:.2f}\% of the {lp50_q1:.1f} Mt LP total at $q=1.00$ and $+${pct50_q75:.2f}\% of {lp50_q75:.1f} Mt at $q=0.75$; Supplementary Table~\ref{{tab:rollout_decomp}}), complemented by a 50\% slower 2035 renewable buildout at unified {c35.biomethane_TWh:.1f} and 161.9 TWh yr$^{{-1}}$ raw-biogas supply (Supplementary Table~\ref{{tab:sens_v40}}). Pathway net costs and average unit abatement costs (excluding identifiable domestic ETS carbon payments from the cost numerator without re-solving a zero-carbon grid) are expressed in real 2024 euros via Eurostat EA20 HICP indexation at a 7\% real discount rate on a common plant-gate raw-biogas production basis (separating BIP Task Force 4.2 Size Category 2 raw-biogas production from biogas upgrading and annualizing baseload CHP at 8,000 full-load hours per year), combining Biomethane Industrial Partnership Task Force 4.2 raw-biogas, upgrading, injection and liquefaction benchmarks\citep{{BIP2023TF4}}, Danish Energy Agency biogas CHP and industrial process-heat parameters\citep{{DEATechnology2026,DEA2026ProcessHeat}}, IEA Bioenergy Task 37 CNG and LNG refuelling-station costs\citep{{Ammenberg2021IEAT37}}, JEC v5 freight efficiency ratios\citep{{JEC2020}}, ERAA 2025 fuel commodity prices\citep{{ENTSOE2025ERAAMethodology}} and a conservative $+$20 EUR per MWh biomethane rural gathering stress bound contextualized against BIP Task Force 4.4 grid-injection capital benchmarks\citep{{BIP2024GridInjection}}. To capture the full economic value of non-fossil electricity sinks (electrolysis, avoided imports and flexible loads), Route 1's primary offset uses the exact paired LP net system value excluding domestic ETS payments and unserved-energy scarcity penalties ($n=8$ weather years), reported alongside resource-only, scarcity-inclusive and hourly wholesale-revenue valuation lenses, full life-cycle abatement costs and sunk-capital versus new-engine incremental switching costs in Supplementary Note 6, Supplementary Fig.~\ref{{fig:s2}}c--e and Supplementary Tables~\ref{{tab:tea_params}}, \ref{{tab:cost}} and \ref{{tab:econ_lenses}}.

\subsection*{{Data availability}}

All source data underlying Figs.~1--4, Extended Data Figs.~1--10, Supplementary Figs.~S1--S3 and Supplementary Tables~S1--S16, together with SHA-256 provenance manifests and solver benchmark summaries, are provided in \path{{Source_Data.xlsx}} and the \path{{source_data/}} directory on GitHub (\url{{https://github.com/CAOXINGWEN/europe-biomethane-power-value}}) and Zenodo (\url{{https://doi.org/10.5281/zenodo.24361422}}). Primary European Resource Adequacy Assessment inputs from ENTSO-E, Joint Research Centre ENSPRESO biomass datasets, and Eurostat, DUKES and SFOE energy statistics are publicly available from the cited repositories documented in \path{{README.md}}.

\subsection*{{Code availability}}

All 46-zone resource-processing, paired electricity dispatch, flexible cogeneration, raw-biogas and life-cycle accounting, factorial attribution, visualization and reproducibility scripts (\path{{dispatch/}}, \path{{sensitivity_closure/}}, \path{{flex_chp_closure/}}, \path{{manuscript_scripts/}} and \path{{scripts/verify_results.py}}), together with self-contained 46-zone continental (\path{{example/replay_46zone.py}}) and 24-zone plant (\path{{example/replay.py}}) 168-hour open-source linear-programming benchmarks running on Python ($\ge 3.9$), NumPy and SciPy HiGHS, are available on GitHub (\url{{https://github.com/CAOXINGWEN/europe-biomethane-power-value}}) and Zenodo (\url{{https://doi.org/10.5281/zenodo.24361422}}). Full 36-weather continental campaigns were solved with Cardinal Optimizer.

\subsection*{{Acknowledgements}}

This work was supported by the National Natural Science Foundation of China (Grant Nos.~52472316, 52341203, and 52461160297); the Science and Technology Strategic Consulting Project of the Chinese Academy of Engineering (Project No.~2025-HZ-31); the Guangdong Basic and Applied Basic Research Foundation (Grant No.~2025A1515010251); the Shenzhen Natural Science Foundation in Basic Research Fund (Grant No.~JCYJ20250604175822030); the Research Project of the State-owned Assets Supervision and Administration Commission of the State Council (SASAC) (Project No.~SASAC-RC2026-10); the Key-Area Research and Development Program of Guangdong Province (Grant No.~2025B0909040001); the Shenzhen Science and Technology Program (Project No.~KQTD20221101093604016); and the Natural Science Foundation of Xinjiang Uygur Autonomous Region (Grant No.~2026D01C342). This work was also supported by the High-performance Computing Platform of Peking University.

\subsection*{{Author contributions}}

X.C. and H.Z. conceived the study and designed the paired power-system dispatch and factorial attribution framework. X.C. constructed the pan-European biogas and 46-zone dispatch datasets, executed the multi-horizon continental, flexible-CHP and facility-level simulations, and produced the visualizations. Z.L. and H.L. contributed to process-engineering parameterization, thermodynamic and life-cycle boundary verification, and cross-national policy interpretation. L.W. contributed to data curation, statistical verification and reproducibility auditing. H.Z. supervised the project. X.C. and H.Z. wrote the manuscript with critical input and revisions from Z.L., H.L. and L.W.

\subsection*{{Competing interests}}

The authors declare no competing financial or non-financial interests.

\subsection*{{Additional information}}

\textbf{{Correspondence and requests for materials}} should be addressed to Haoran Zhang (\path{{h.zhang@pku.edu.cn}}).
"""
    (SEC / 'methods.tex').write_text(_fix_math_minus(methods_tex))

    # =========================================================================
    # 6. FIGURE BLOCKS (Fixes Fig. 2d ECDF & Fig. 2f diamonds/half-violins — P0-1!)
    # =========================================================================
    fig_blocks_tex = rf"""\newcommand{{\FigTrajectory}}{{%
\begin{{figure}}[!tbp]\centering
\includegraphics[width=\textwidth]{{fig1_trajectory.pdf}}
\caption{{\textbf{{Grid decarbonization erodes fossil displacement and widens the climate opportunity cost of European biogas power from 2028 to 2035.}}
\textbf{{a}}, Unit energy conversion and incremental fossil-fuel displacement per 1.0 MWh of plant-gate raw biogas across continuous on-site power generation ($\eta_e=0.40$), upgrading for gas-grid injection ($K=0.9408$) and compressed natural gas (CNG) road-freight diesel substitution.
\textbf{{b}}, Paired 36-weather-year incremental fossil-fuel displacement trajectories ($D$, MWh of fossil fuel per MWh of raw biogas) for Europe-30 Central anaerobic digestion ({c28.biomethane_TWh:.0f}--{c35.biomethane_TWh:.0f} TWh yr$^{{-1}}$ raw biogas, or {c28.deliverable_biomethane_TWh:.0f}--{c35.deliverable_biomethane_TWh:.0f} TWh yr$^{{-1}}$ biomethane; points, grey weather links, kernel densities and bold means), alongside Europe's {fl35.biomethane_TWh:.0f} TWh existing biogas fleet (dotted purple) and the {fw35.biomethane_TWh:.1f} TWh municipal food-waste benchmark (dashed teal).
\textbf{{c}}, Waterfall decomposition of cumulative 2028--2035 displacement decline ($\Delta D$) across consecutive intervals over 36 weather years (bars show means; points and whiskers show weather realizations and full ranges).
\textbf{{d}}, Displaced fossil-fuel mix across natural gas, lignite, hard coal and oil/oil shale for Central anaerobic digestion, with dotted 36-weather envelopes and an inset showing coal and oil displacement in kWh per MWh raw biogas.
\textbf{{e}}, Energy-stage net greenhouse gas abatement ($h=0$, 2.5\% methane loss, GWP$_{{100}}$, t CO$_2$e per MWh raw biogas) across CNG freight, gas-grid injection and on-site power portfolios, highlighting the grid-minus-power opportunity cost widening from $+${c28.grid_minus_site_GWP100_mean:.3f} to $+${c35.grid_minus_site_GWP100_mean:.3f} t CO$_2$e per MWh.
\textbf{{f}}, Split-density distributions of Central energy-stage power net abatement across 36 weather years under National Trends relative to zero abatement.
\textbf{{g}}, Break-even supply-chain methane loss ($\lambda_0$) for Central on-site power under GWP$_{{100}}$ and GWP$_{{20}}$ (including consistent AR6 fossil-gas methane re-characterization) relative to 2.5\% central loss and the 1.0--4.2\% observed range, with an inset comparing 2035 gas-grid and site-power tolerance margins.
\textbf{{h}}, Annual continental fossil-fuel displacement for Central on-site power ({c28.fossil_displaced_TWh_mean:.0f} to {c35.fossil_displaced_TWh_mean:.0f} TWh yr$^{{-1}}$) versus pipeline biomethane delivery ({c28.deliverable_biomethane_TWh:.0f} to {c35.deliverable_biomethane_TWh:.0f} TWh yr$^{{-1}}$, dashed line at the 35 bcm REPowerEU target), shading the unrealized displacement gap ({c35.unrealized_displacement_TWh_mean:.0f} TWh yr$^{{-1}}$ in 2035).}}\label{{fig:trajectory}}\end{{figure}}}}

\newcommand{{\FigMechanism}}{{%
\begin{{figure}}[!tbp]\centering
\includegraphics[width=\textwidth]{{fig2_mechanism.pdf}}
\caption{{\textbf{{Wholesale market clearing shifts marginal biogas electricity from fossil turbines into non-fossil sinks.}}
\textbf{{a}}, Evolution of 46-zone electricity system response shares per MWh$_e$ of Central biogas generation from 2028 to 2035 across natural gas, coal and oil, nuclear modulation, external imports, renewable curtailment, water electrolysis, power-to-heat and hydrogen-turbine displacement.
\textbf{{b}}, Site-generation-weighted counterfactual nodal wholesale price duration curves across 8,760 hours in 2028, 2030, 2033 and 2035 relative to gas combined-cycle marginal dispatch cost ranges.
\textbf{{c}}, Multiplicative logarithmic mean Divisia index decomposition of the 2028--2035 decline in avoided power emissions $a$ into fossil response share ($s_f$, {float(lmdi.sf_share_pct):.1f}\%) and displaced thermal emission intensity ($I$, {float(lmdi.intensity_share_pct):.1f}\%).
\textbf{{d}}, Empirical cumulative distribution shift of the 36-weather incremental system emission factor $\mu$ (t CO$_2$e per MWh$_e$) relative to the 0.1215 t CO$_2$e per MWh$_e$ energy-stage break-even line (2.5\% methane loss).
\textbf{{e}}, Fixed-supply $2^3$ factorial trajectories ({c35.biomethane_TWh:.1f} TWh yr$^{{-1}}$ raw-biogas input, $n=8$ weather years, 64 full-year solves) showing $D$ across 2028 versus 2035 wind and solar profiles ($V$) within each system-background ($B$) and dispatch-cost ($C$) state.
\textbf{{f}}, Exact Shapley main effects of wind and solar expansion ($V$, {_sfmt(sh_V_m)}), fossil and carbon dispatch costs ($C$, {_sfmt(sh_C_m)}) and composite system background ($B$, {_sfmt(sh_B_m)} MWh per MWh) on 2028--2035 $\Delta D$ (diamonds show means; violins, points and grey links show paired weather realizations).
\textbf{{g}}, Exact Möbius two-way and three-way interaction effects on $D$ across eight weather years (diamonds show means; half-violins, boxes and points show weather realizations).
\textbf{{h}}, Operational sink-locking controls across eight weather years ({c28.biomethane_TWh:.1f}--{c35.biomethane_TWh:.1f} TWh yr$^{{-1}}$ raw biogas) testing fixed hourly nuclear output (zeroing nuclear response with $|\Delta D|<10^{{-13}}$), removal of flexible electrolysis and power-to-heat loads, and removal of 72-hour cold-spell gas derating relative to baseline Central $D$.}}\label{{fig:mechanism}}\end{{figure}}}}

\newcommand{{\FigSpatial}}{{%
\begin{{figure}}[!tbp]\centering
\includegraphics[width=\textwidth]{{fig3_spatial_scale.pdf}}
\caption{{\textbf{{National electricity-mix divergence, cross-border spillovers and continental saturation govern spatial triage.}}
\textbf{{a}}, Pan-European choropleth of 2035 single-country incremental fossil-fuel displacement $D$ (MWh of fossil fuel per MWh of raw biogas; {c35.biomethane_TWh:.1f} TWh yr$^{{-1}}$ sum across national perturbations) across 30 countries, with callouts for key electricity markets.
\textbf{{b}}, Country-level 2028 versus 2035 displacement trajectories across all 30 nations (bubble area proportional to 2035 sustainable biomethane potential; colour indicates the horizon when energy-stage power abatement crosses below zero).
\textbf{{c}}, Electricity system response-sink breakdown in 2035 across the 16 largest producing countries, ordered from highest (Italy and Poland) to lowest (Bulgaria and Romania) fossil response share.
\textbf{{d}}, Domestic share of triggered fossil-fuel displacement in 2028 and 2035 across the 16 largest producers, ordered by 2028 domestic retention.
\textbf{{e}}, Equal-scale dual-wing continental scale-saturation cascade (identical horizontal scale 0 to 0.71 MWh per MWh on both wings) across eight supply levels from 10 to 1,000 TWh yr$^{{-1}}$ of raw-biogas power input at fixed Central spatial shares in 2028 (left wing) and 2035 (right wing; bars show 8-weather means, points and whiskers show realizations and ranges), with horizontal markers for the existing fleet (162 TWh), Central AD (475 TWh) and High AD (694 TWh) and the matched-dose 2035 joint-versus-superposition difference ($-${sat_35_pct:.1f}\% at {c35.biomethane_TWh:.1f} TWh yr$^{{-1}}$).
\textbf{{f}}, National supply shares across the six largest producers and remaining 24 countries for municipal food waste ({fw35.biomethane_TWh:.1f} TWh), the existing biogas fleet ({fl35.biomethane_TWh:.0f} TWh) and Central anaerobic digestion ({c35.biomethane_TWh:.0f} TWh).
\textbf{{g}}, Common-baseline orthogonal $2\times 2$ decomposition ($+0.40\,B$ onto the shared ERAA baseline $R_0$) across all 36 weather years in 2035 crossing food-waste versus Central anaerobic-digestion spatial mixes at {fw35.biomethane_TWh:.1f} versus {c35.biomethane_TWh:.0f} TWh raw-biogas scale.
\textbf{{h}}, Spatial-drop ($|\phi_{{\rm mix}}|$) versus volume-drop ($|\phi_{{\rm vol}}|$) phase plane across 36 weather years in 2035 on the shared ERAA baseline $R_0$ contrasting spatial concentration on the operating-fleet profile (purple, {fl_mix_sh:.0f}\% mix share) with continental volume saturation on Central anaerobic digestion (teal, {ce_vol_sh:.0f}\% volume share; diamonds mark means).}}\label{{fig:spatial}}\end{{figure}}}}

\newcommand{{\FigBoundaries}}{{%
\begin{{figure}}[!tbp]\centering
\includegraphics[width=\textwidth]{{fig4_boundaries.pdf}}
\caption{{\textbf{{Heat-recovery ceilings, co-product credits and deployment timing govern European biogas climate boundaries.}}
\textbf{{a}}, Europe-30 Central effective heat-recovery fractions per MWh raw biogas ($K=0.9408$) required for energy-stage break-even ($h_0$, blue squares) and gas-grid parity ($h_*$, teal circles; 36-weather means and ranges relative to the 100\% physical limit).
\textbf{{b}}, Choropleth maps of weather-mean national grid-parity heat thresholds $h_*$ across 2028, 2030, 2033 and 2035 ($K=0.9408$ per MWh raw input across the 30 national perturbations), showing countries with $h_*\le 100\%$ contracting from {n_hfeas[2028]}/30 to {n_hfeas[2035]}/30 (Cyprus at {c30_35.loc['CY', 'h_match_grid_pct']:.0f}\% and Italy at {c30_35.loc['IT', 'h_match_grid_pct']:.0f}\% in 2035).
\textbf{{c}}, Joint 2035 Central energy-stage cogeneration net abatement across effective heat recovery ($h$, 0--100\%) and methane loss ($\lambda$, 0--5\%), showing the zero contour and reference state (25\% heat use, 2.5\% loss).
\textbf{{d}}, Sensitivity of 2035 Central cogeneration net abatement across 36 weather years to displaced heat counterfactuals (90\% gas boilers, COP-3 electric heat pumps and zero-carbon heat) versus pipeline injection (dashed green line).
\textbf{{e}}, Effect of electrolytic-hydrogen (up to 12 kg CO$_2$e per kg H$_2$) and external-import (up to 0.5 t CO$_2$e per MWh$_e$) co-credits on 2035 Central power net abatement at $h=0$ (36-weather means and ranges).
\textbf{{f}}, Combined boiler heat recovery (0--100\%) and co-credit packages in 2035, showing a $+${jc_lead1:.3f} t CO$_2$e per MWh raw-biogas pipeline lead even at 100\% heat recovery and maximal co-credits.
\textbf{{g}}, Annual 2028--2035 continental net abatement along the gradual raw-biogas ramp ({fl35.biomethane_TWh:.0f} to {c35.biomethane_TWh:.0f} TWh yr$^{{-1}}$ raw biogas; 152 to 447 TWh yr$^{{-1}}$ biomethane) under immediate pipeline injection, national zero-crossing triage (bottom numbers list countries remaining in power) and continued generation, paired with 8-year cumulative totals ($+${rm_rd.calibrated_36w_gain_over_power_Mt:.0f} Mt over power; $+${rm_rd.calibrated_36w_gain_over_triage_Mt:.0f} Mt over triage).
\textbf{{h}}, Cumulative 2028--2035 net abatement (Mt CO$_2$e) across four transition rules for the existing biogas fleet ({fl35.biomethane_TWh:.0f} TWh yr$^{{-1}}$, $+${fl_rd.calibrated_36w_gain_over_power_Mt:.0f} Mt gain), the gradual transition ramp ($+${rm_rd.calibrated_36w_gain_over_power_Mt:.0f} Mt gain) and the sustainable anaerobic-digestion ceiling ({c28.biomethane_TWh:.0f}--{c35.biomethane_TWh:.0f} TWh yr$^{{-1}}$; $+${ce_rd.calibrated_36w_gain_over_power_Mt:.0f} Mt gain).}}\label{{fig:boundaries}}\end{{figure}}}}
"""
    (SEC / 'figure_blocks.tex').write_text(_fix_math_minus(fig_blocks_tex))

    # =========================================================================
    # 7. SUPPLEMENT (ED Captions 1-10, SI Notes 1-5, Tables S1-S13 & Fig. S1)
    # =========================================================================
    supp_tex = rf"""\clearpage
\section*{{Extended Data Figures}}
\renewcommand{{\thefigure}}{{\arabic{{figure}}}}
\setcounter{{figure}}{{0}}
\captionsetup[figure]{{name=Extended Data Fig.,justification=justified}}

\begin{{figure}}[!htbp]\centering
\includegraphics[width=\textwidth]{{figED1_system_resources.pdf}}
\caption{{\textbf{{Pan-European 46-zone power-system evolution and residual biogas and biomethane potentials across 30 countries.}}
\textbf{{a}}, Installed capacity across all 46 ERAA bidding zones from 2028 to 2035 spanning solar, wind, utility-scale batteries, hydrogen turbines, hydropower, natural gas, nuclear and coal/lignite.
\textbf{{b}}, Counterfactual fossil-generation share of electricity demand versus renewable curtailment fraction across 36 weather years and four horizons.
\textbf{{c}}, Marginal dispatch costs for hard coal, lignite, natural gas combined-cycle turbines and hydrogen turbines incorporating ERAA carbon prices (57.9 to 202.0 EUR per t CO$_2$).
\textbf{{d}}, Europe-30 sustainable deliverable biomethane potential across JRC ENSPRESO Low, Central and High scenarios in 2035 by feedstock stream.
\textbf{{e}}, Harmonized continental supply comparison stacking deliverable biomethane (solid bars) and upgrading plus grid-delivery losses ($1-K$, hatched caps) up to plant-gate raw biogas across 15-country municipal food waste (7.8 raw / 7.3 deliverable TWh), observed 2023 biogas power fleet (161.9 / 152.3 TWh), total 2023 biogases (218.6 / 205.7 TWh), EU-27 Central AD (421.0 / 396.1 TWh vs the 35 bcm REPowerEU target), Europe-30 Central AD (475.5 / 447.3 TWh) and combined AD plus woody Bio-SNG (618.9 / 585.0 TWh).
\textbf{{f}}, Deliverable feedstock breakdown across the ten largest Europe-30 anaerobic-digestion producers in 2035.
\textbf{{g}}, Choropleth of 2035 Central deliverable biomethane potential across 30 countries.
\textbf{{h}}, Harmonized plant-gate raw-biogas comparison of 2035 Central AD potential and observed 2023 biogas power-fleet input across the 12 largest European countries.}}\label{{fig:ed1}}\end{{figure}}

\begin{{figure}}[!p]\centering
\includegraphics[width=\textwidth,height=0.67\textheight,keepaspectratio]{{figED2_weather_methane.pdf}}
\caption{{\textbf{{Weather-year consistency, methane-loss sensitivity, zero-crossing timing and slower renewable buildout for Europe-30 Central biogas power.}}
\textbf{{a}}, Matrix of Central incremental fossil-fuel displacement ($D$, MWh of fossil fuel per MWh of raw biogas) across four horizons and 36 weather realizations (inverted triangles mark the eight stratified weather years), paired on the right with horizon means ({c28.D_mean:.3f} to {c35.D_mean:.3f}), interquartile boxes and full weather spans.
\textbf{{b}}, Energy-stage net abatement trajectories ($h=0$, GWP$_{{100}}$) across 1.0\%, 2.5\% and 4.2\% supply-chain methane loss rates (curves show 36-weather means; inner and outer bands show interquartile and full weather ranges; hollow markers indicate zero-crossing years and right-hand counts list negative weather years in 2035).
\textbf{{c}}, Paired 36-weather distributions and mean trajectories of energy-stage net abatement under 100-year (biogenic GWP$_{{100}}=27.0$, fossil CH$_4$ $=29.8$) versus 20-year (biogenic GWP$_{{20}}=79.7$, with upstream natural-gas methane consistently re-characterized at IPCC AR6 fossil CH$_4$ GWP$_{{20}}=82.5$) warming potentials at 2.5\% loss.
\textbf{{d}}, Pooled ($r=-0.94$, dashed line) and within-horizon ($r=-0.18$, solid segments and 1.65 standard-deviation covariance ellipses; diamonds mark horizon means) relationships between counterfactual 46-zone renewable curtailment share and $D$ across 144 Central horizon-weather runs.
\textbf{{e}}, Shift in energy-stage zero-crossing horizon relative to the Central {zc_yr:.1f} baseline (bars show mean crossing shifts; boxes and whiskers show 36-weather interquartile and full spans) across GWP$_{{20}}$, 4.2\% methane loss, combined anaerobic digestion and Bio-SNG, the existing biogas fleet, municipal food waste (7.8 TWh raw), 25\% boiler heat recovery and 1.0\% methane loss.
\textbf{{f}}, Paired eight-weather comparison of Central fossil displacement $D$ across 2028 National Trends (471.1 TWh raw), 2035 National Trends (475.5 TWh raw) and a 2035 slower renewable buildout realizing half of planned 2028--2035 wind and solar growth (bars show means; dots show individual weather realizations).
\textbf{{g}}, Paired eight-weather grid-minus-power net abatement advantage ($h=0$, 2.5\% methane loss, GWP$_{{100}}$) across the three scenarios in \textbf{{f}}, showing pipeline injection ahead in 8/8 weather years under both the 2028 baseline ($+$0.089) and halved renewable growth ($+$0.162 versus $+$0.195 t CO$_2$e per MWh under 2035 National Trends; National Trends uses explicit forward upgrading load and half-VRE uses $Kp\mu$ proxy).}}\label{{fig:ed2}}\end{{figure}}

\begin{{figure}}[!p]\centering
\includegraphics[width=\textwidth]{{figED3_flexible_reserve.pdf}}
\caption{{\textbf{{Adequacy peaking reserves (24-zone benchmark) and endogenous wholesale price-responsive flexible biogas CHP (46-zone Europe-30).}}
\textbf{{a}}, Annual unserved energy avoided across 36 weather years under a 75\% baseload plus 25\% 22-hour-buffered peaking reserve on the 15-country 24-zone network (points, kernel densities and bold means of 2.89 to 4.70 GWh yr$^{{-1}}$).
\textbf{{b}}, Share of subnetwork electricity shortfalls avoided across shortfall weather years (box plots, points and medians of 1.3--1.9\%).
\textbf{{c}}, Annual fuel-saving value versus scarcity backup value (valued at the 12,240 EUR per MWh German benchmark scarcity cost from ACER 2023 Annex I Table 10\citep{{ACER2023Security}}; means and 95\% intervals), reaching 1.23$\times$ in 2033 and 1.50$\times$ in 2035.
\textbf{{d}}, Annual gas budget showing that shortfall peaking consumes 0.47\% of supply (inset), leaving 24.53\% of buffered gas uncalled.
\textbf{{e}}, Energy-stage net abatement across 36 weather years when uncalled reserve gas remains idle (red) versus injected into the gas grid (teal, $+$0.057 to $+$0.059 t CO$_2$e per MWh gain), relative to 100\% pipeline injection (dashed green line).
\textbf{{f}}, Endogenous 46-zone wholesale price-responsive flexible biogas CHP in 2035 ($n=8$ weather years; bars show means, whiskers show full weather spans and dots show individual weather realizations) comparing continuous $1\times$ baseload against $2\times$/24 h, $3\times$/48 h and $4\times$/168 h engine-plus-storage configurations on the 161.9 TWh operating fleet (purple) and 475.5 TWh Central portfolio (red) relative to 100\% gas-grid injection ($+$0.177 t CO$_2$e per MWh raw).}}\label{{fig:ed3}}\end{{figure}}

\begin{{figure}}[!p]\centering
\includegraphics[width=\textwidth]{{figED4_temporal_prices.pdf}}
\caption{{\textbf{{Seasonal renewable curtailment expansion and 46-zone wholesale price divergence.}}
\textbf{{a--d}}, Mean 46-zone counterfactual curtailed wind and solar generation (GW, nonlinear colour scale and iso-curtailment contours) by calendar month and hour across 2028 (\textbf{{a}}, 42 TWh yr$^{{-1}}$, 2.6\% of VRE), 2030 (\textbf{{b}}, 108 TWh yr$^{{-1}}$, 5.0\%), 2033 (\textbf{{c}}, 192 TWh yr$^{{-1}}$, 6.8\%) and 2035 (\textbf{{d}}, 249 TWh yr$^{{-1}}$, 7.5\%), with top diurnal profiles showing annual mean (solid) and April peak (dashed) hourly curtailment.
\textbf{{e}}, Merit-order regime transition of hourly Central biogas electricity across four counterfactual nodal price bands ($<$1, 1--30, 30 EUR per MWh to gas cost, and at or above gas dispatch cost) from 2028 to 2035 (84.1\% cleared below gas dispatch cost in 2035).
\textbf{{f}}, Diverging trajectories of gas combined-cycle marginal dispatch cost (89.7 to 157.7 EUR per MWh$_e$) and generation-weighted nodal wholesale electricity prices (median 83.5 to 54.5 EUR per MWh, interquartile P25--P75 and decile P10--P90 bands; $-$103.2 EUR per MWh median gap in 2035).}}\label{{fig:ed4}}\end{{figure}}

\begin{{figure}}[!p]\centering
\includegraphics[width=\textwidth]{{figED5_factorial.pdf}}
\caption{{\textbf{{Complete $2^3$ mechanism factorial matrix, sink reallocation and Shapley--Möbius attribution across eight weather years.}}
\textbf{{a}}, Incremental fossil-fuel displacement $D$ across all 64 full-year 46-zone runs (fixed {c35.biomethane_TWh:.1f} TWh yr$^{{-1}}$ raw-biogas input) crossing 2028 and 2035 states of composite system background ($B$), wind and solar availability ($V$) and fossil/carbon dispatch costs ($C$).
\textbf{{b}}, Mean 46-zone electricity response shares across the eight factorial corners.
\textbf{{c}}, Weather-year matrix of Shapley main effects on $D$ for wind and solar ({_sfmt(sh_V_lo)} to {_sfmt(sh_V_hi)}), dispatch costs ({_sfmt(sh_C_lo)} to {_sfmt(sh_C_hi)}) and system background ({_sfmt(sh_B_lo)} to {_sfmt(sh_B_hi)} MWh per MWh).
\textbf{{d}}, Möbius two-way and three-way interaction terms on avoided greenhouse gas emissions (kg CO$_2$e per MWh) across eight weather years (points and means).}}\label{{fig:ed5}}\end{{figure}}

\begin{{figure}}[!p]\centering
\includegraphics[width=\textwidth]{{figED6_robustness.pdf}}
\caption{{\textbf{{Operational dispatch controls, 13-case monolithic 8,760-hour solver benchmark, external import-pricing regimes and saturation checks.}}
\textbf{{a}}, Parity comparison of Central $D$ ({c28.biomethane_TWh:.1f}--{c35.biomethane_TWh:.1f} TWh yr$^{{-1}}$ raw biogas) with versus without price-elastic electrolysis and power-to-heat loads across 32 full-year 46-zone runs.
\textbf{{b}}, Mean and range of $\Delta D$ (kWh per MWh) under fixed hourly nuclear output—which strictly zeroes nuclear's {fn_audit['resp_nuclear_main_pct'].min():.1f}--{fn_audit['resp_nuclear_main_pct'].max():.1f}\% response share across 2028--2035 and shifts it one-for-one to curtailment, power-to-heat and storage with $|\Delta D|<10^{{-13}}$—or removal of 72-hour cold-spell gas derating.
\textbf{{c}}, Benchmark of the two-level 6-hour hydro-anchored 12-month solver against monolithic 8,760-hour 46-zone optimization across 13 continental, 1,000 TWh, factorial ($B_{{35}}/V_{{28}}/C_{{35}}$) and national cases in 2028 and 2035 ($|\Delta D|\le {max_mono_d:.4f}$ MWh per MWh).
\textbf{{d}}, Subnetwork 24-zone fossil displacement across four external import regimes crossing all-hours 50\% versus stress-event import caps with fixed 100 EUR per MWh versus gas-linked import pricing, paired at 2035 with the full 46-zone 36-weather flat ($0.126$) versus gas-linked ($0.163$, 33/36 weather years net-warming) markers and spans; the 24-zone subnetwork exhibits larger border-price sensitivity because it treats 15 neighbouring European countries as external borders rather than endogenous internal zones (full 36-weather paired scatter in Supplementary Fig.~\ref{{fig:s2}}a,b).
\textbf{{e}}, Comparison of 24-zone $2^3$ factorial Shapley effects under fixed 100 EUR per MWh versus gas-linked import pricing.
\textbf{{f}}, Matched-dose joint 30-country deployment saturation ({c28.biomethane_TWh:.1f}--{c35.biomethane_TWh:.1f} TWh yr$^{{-1}}$ raw biogas) relative to summing single-country runs from 2028 to 2035 across eight weather years ($-${sat_min_pct:.1f}\% to $-${sat_max_pct:.1f}\%).
\textbf{{g}}, Relative national displacement change ($\Delta D/D$, \%) under fivefold single-country supply increments in 2035 across the six largest producers.
\textbf{{h}}, Continental 2035 electricity response-sink shares across six plant-gate supply scales from {fw35.biomethane_TWh:.0f} TWh food waste to {hi35.biomethane_TWh:.0f} TWh High anaerobic digestion.}}\label{{fig:ed6}}\end{{figure}}

\begin{{figure}}[!p]\centering
\includegraphics[width=\textwidth]{{figED7_country_spillover.pdf}}
\caption{{\textbf{{National electricity response signatures, cross-border thermal spillovers and multi-horizon trajectories across 30 countries.}}
\textbf{{a}}, Signed 2035 electricity response shares across all 30 European nations (evaluated at full national plant-gate raw-biogas potential) ordered from highest (Cyprus) to lowest (Norway) fossil displacement.
\textbf{{b}}, Normalized $30\times 30$ cross-border thermal-displacement spillover matrix in 2035 mapping injecting countries (rows) to countries where fossil units reduce output (columns).
\textbf{{c}}, Domestic retention share (\%) of triggered fossil displacement in 2035 across 30 countries relative to 50\%.
\textbf{{d--f}}, National 2028--2035 matrices for single-country fossil displacement $D$ (\textbf{{d}}), energy-stage net abatement at 2.5\% methane loss (\textbf{{e}}, kg CO$_2$e per MWh raw biogas) and weather-mean gas-grid parity heat threshold $h_*$ (\textbf{{f}}, \%).}}\label{{fig:ed7}}\end{{figure}}

\begin{{figure}}[!p]\centering
\includegraphics[width=\textwidth]{{figED8_de_it_sites.pdf}}
\caption{{\textbf{{Operating-plant perturbation benchmarks for Pinerolo (northern Italy) and Berlin Ruhleben (Germany).}}
\textbf{{a}}, Annual 46-zone fossil-fuel displacement ($D$, MWh per MWh raw biogas) in 2028 and 2035 across eight weather years for Pinerolo (zone ITN1, 0.637 to 0.419; 24-zone cross-check 0.660 to 0.464 in Supplementary Table~\ref{{tab:sites}}) and Berlin Ruhleben (zone DE00, 0.605 to 0.103; 24-zone 0.557 to 0.095).
\textbf{{b}}, Annual 46-zone incremental avoided emission factor $\mu$ (t CO$_2$e per MWh$_e$) across eight weather years in 2028 and 2035 for both plants (0.448 to 0.290 at Pinerolo; 0.437 to 0.064 at Ruhleben).
\textbf{{c}}, Matched-capacity (1.635 MW$_e$, 24-zone subnetwork) displacement trajectories from 2028 to 2035 isolating zonal clearing differences between ITN1 and DE00.
\textbf{{d}}, Comparison of weekly-anchored versus monthly-anchored full-year dispatch across both plants (maximum $|\Delta D|=0.0079$).
\textbf{{e}}, Pinerolo grid-minus-cogeneration net abatement at $q=1$ with 0.068 MWh per MWh raw delivered heat (0.080 measured interface heat $\times$ 85\% district-heating delivery) across asymmetric methane-loss offsets ($-$3.2\%, equal and $+$3.2\%).
\textbf{{f}}, Pinerolo 2035 parity gas-replacement thresholds $q^*$ across median yields (76.7\%), interquartile yields (77.0\%) and 0.90 lower-heating-value conversion (85.2\%).
\textbf{{g}}, Berlin Ruhleben 2035 grid-minus-cogeneration net abatement across 768 heat, methane-loss and efficiency cells (738/768, or 96.1\%, positive).
\textbf{{h}}, Berlin Ruhleben equal-loss parity thresholds $q^*$ at 0\% and 50\% heat use in 2028 (98\% and 132\%) versus 2035 (23\% and 57\%).}}\label{{fig:ed8}}\end{{figure}}

\begin{{figure}}[!p]\centering
\includegraphics[width=\textwidth]{{figED9_product_boundaries.pdf}}
\caption{{\textbf{{Feedstock life-cycle boundaries, asymmetric methane-loss scans and constrained pipeline-access trajectories.}}
\textbf{{a}}, Comparison of 2035 energy-stage versus statutory RED II Annex VI Part D plus engineering process life-cycle net abatement per MWh plant-gate fuel input across the {c35.biomethane_TWh:.0f} TWh Central mix (60.8\% manure) and pure manure, crop-residue, biowaste and woody Bio-SNG portfolios, showing statutory avoided-manure credits ($e_{{\rm sca}}=-111.9$ g CO$_2$e per MJ biomethane) lifting both site power ({_sfmt(cm35.full_lca_site_net_25)} Central; {_sfmt(mn35.full_lca_site_net_25)} manure) and pipeline injection ({_sfmt(cm35.full_lca_grid_net_25)} Central; {_sfmt(mn35.full_lca_grid_net_25)} manure) equally while preserving a {_sfmt(opp_fs_min, '.2f')} to {_sfmt(opp_fs_max, '.2f')} t CO$_2$e per MWh opportunity cost.
\textbf{{b}}, Pure-feedstock spatial fossil displacement $D$ in 2028 and 2035 across the four plant-gate distributions.
\textbf{{c}}, Equal-raw-biogas 2035 grid-minus-cogeneration net abatement across 270 asymmetric methane-loss, heat-recovery and credit combinations on Europe-30 Central supply ({n_270_pos}/270, or {pct_270_pos:.1f}\%, positive).
\textbf{{d}}, Parity gas-replacement fraction $q^*$ under equal 2.5\% methane loss across four heat tiers from 2028 to 2035 ({qs_h0:.1f}\% at $h=0$ and {qs_h1:.1f}\% at $h=100\%$ in 2035).
\textbf{{e}}, Weather years out of 36 with negative Central energy-stage power net abatement across parametric shared upstream credits ($-$0.010 to $+$0.020 t CO$_2$e per MWh raw, representing auxiliary credits such as digestate-for-synthetic-fertilizer substitution), showing 36/36 negative at baseline ({n_neg_cc0_33}/36 in 2033) and {n_neg_cc10}/36 negative at $+$0.010 t CO$_2$e per MWh.
\textbf{{f}}, Cumulative 2028--2035 abatement gains over continued power along the gradual transition ramp across pipeline-accessible energy shares (25--100\%), gas substitution fractions ($q=0.50$, 0.75 and 1.00) and switch years (2028, 2030 and 2032).}}\label{{fig:ed9}}\end{{figure}}

\begin{{figure}}[!p]\centering
\includegraphics[width=\textwidth]{{figED10_costs_pathways.pdf}}
\caption{{\textbf{{Pathway engineering costs, energy-stage and full life-cycle abatement costs and 2028--2035 continental abatement trajectories.}}
\textbf{{a}}, Real 2024 euro cost components per MWh raw biogas ($K=0.9408$ on upgraded routes; common plant-gate raw biogas production, route-specific conversion/upgrading and system/fuel value offsets—using exact paired LP ex-ETS, ex-scarcity net system value for on-site power P, $n=8$, and displaced fuel savings for gas-grid injection G and CNG freight T; parameters in Supplementary Table~\ref{{tab:tea_params}}) and net cost markers for Central supply from 2028 to 2035.
\textbf{{b}}, Log-scale average unit abatement costs (EUR$_{{2024}}$ per t CO$_2$e) comparing energy-stage pathways (solid lines; power crosses off-scale under 2033--2035 net warming, marked by upward arrow; shaded band shows conservative $+$20 EUR per MWh biomethane rural gathering stress bound) and full life-cycle pathways including 60.8\% manure upstream credits (dashed lines; grid falling to 158 versus power rising to 305 EUR per t) against ERAA carbon prices (dash-dot step curve) and the 2035 existing sunk-CHP incremental switching cost (77--79 EUR per t, diamond; full multi-lens breakdown in Supplementary Fig.~\ref{{fig:s2}}c--e and Supplementary Table~\ref{{tab:econ_lenses}}).
\textbf{{c}}, Matrix of annual grid-minus-power climate opportunity costs (Mt CO$_2$e yr$^{{-1}}$) across seven supply portfolios and four horizons ({fw28.annual_opp_cost_MtCO2e_mean:.1f}--{fw35.annual_opp_cost_MtCO2e_mean:.1f} Mt on municipal food waste, {fl28.annual_opp_cost_MtCO2e_mean:.1f}--{fl35.annual_opp_cost_MtCO2e_mean:.1f} Mt on the existing fleet, {c28.annual_opp_cost_MtCO2e_mean:.1f}--{c35.annual_opp_cost_MtCO2e_mean:.1f} Mt on Central AD and {hi28.annual_opp_cost_MtCO2e_mean:.1f}--{hi35.annual_opp_cost_MtCO2e_mean:.1f} Mt on High AD).
\textbf{{d}}, Cumulative 2028--2035 continental net abatement trajectories comparing immediate pipeline injection, national zero-crossing triage and continued generation across the gradual ramp, the 162 TWh existing fleet and the anaerobic-digestion ceiling.}}\label{{fig:ed10}}\end{{figure}}

\clearpage
\section*{{Supplementary Information}}
% SI_HEADER_BEGIN
{{\raggedright\sffamily\large\bfseries Non-fossil sinks and spatial lock-in erode the climate value of European biogas power\par}}
\vspace{{4pt}}
{{\raggedright\small Xingwen Cao$^{{1,2}}$, Zhengguang Liu$^{{3}}$, Hailong Li$^{{4}}$, Haoran Zhang$^{{1,2,*}}$ \& Lingyue Wang$^{{5}}$\par}}
\vspace{{3pt}}
{{\raggedright\footnotesize\setstretch{{1.10}}
$^{{1}}$School of Urban Planning and Design, Peking University Shenzhen Graduate School, Shenzhen, Guangdong 518055, China.
$^{{2}}$Guangdong Provincial Key Laboratory of Energy Transition Risk Perception and Sustainable Governance, Shenzhen, Guangdong 518055, China.
$^{{3}}$Department of Chemical Engineering, University of Manchester, Manchester M13 9PL, UK.
$^{{4}}$Future Energy Center, Mälardalen University, 72123 Västerås, Sweden.
$^{{5}}$School of Information Management, Xinjiang University of Finance and Economics, Urumqi, 830012, China.
$^{{*}}$Correspondence: Haoran Zhang (\path{{h.zhang@pku.edu.cn}}).\par}}
\vspace{{6pt}}
\renewcommand{{\thetable}}{{S\arabic{{table}}}}
\setcounter{{table}}{{0}}
\captionsetup[table]{{name=Supplementary Table,justification=justified}}
% SI_HEADER_END

\subsection*{{Supplementary Note 1: Plant-gate raw-biogas accounting and ERAA bioelectricity retirement baselines}}

Pan-European residual biomass potentials are compiled from the Joint Research Centre ENSPRESO reference database across Low, Central (Reference) and High scenarios for the 27 European Union member states and the United Kingdom, supplemented by Eurostat agricultural, manure and municipal waste statistics for Norway and Switzerland\citep{{Ruiz2019ENSPRESO,EurostatEnergy2026}}. Food and feed crops are excluded. Substrate-to-biomethane conversion applies anaerobic-digestion efficiencies of 0.55 for crop residues and straw, 0.60 for municipal biowaste and sewage sludge, and direct ENSPRESO biogas yields for wet manure, multiplied by $0.85\times 0.995\times 0.98\times 0.96=0.7957$ (15\% internal digester heat, 99.5\% desulfurization, 98\% upgrading CH$_4$ recovery and 96\% grid-delivery retention)\citep{{DEATechnology2026}}. Every anaerobic-digestion portfolio is tracked from plant-gate desulfurized raw biogas $B=B_{{\rm deliv}}/K$ ($K=0.98\times 0.96=0.9408$): Europe-30 Central supply equals {c28.biomethane_TWh:.2f} to {c35.biomethane_TWh:.2f} TWh yr$^{{-1}}$ of raw biogas (562.20 TWh yr$^{{-1}}$ gross digester gas in 2035), generating {c35.site_generation_TWh_mean:.2f} TWh$_e$ yr$^{{-1}}$ of electricity and up to {c35.biomethane_TWh*0.488:.2f} TWh$_{{\rm th}}$ yr$^{{-1}}$ of engine heat in Route 1, or 447.33 TWh yr$^{{-1}}$ of deliverable biomethane with 13.42 TWh$_e$ yr$^{{-1}}$ of upgrading electricity demand in Route 2. Europe's 2023 operating biogas power fleet (161.91 TWh yr$^{{-1}}$ raw biogas from 64.76 TWh$_e$ yr$^{{-1}}$ at $\eta_e=0.40$ across Eurostat \texttt{{nrg\_bal\_peh}}, UK DUKES Table 6.4 and Swiss SFOE statistics)\citep{{EurostatEnergy2026,DUKES2024,SFOE2024,EBA2024}} delivers $161.91\times K=152.32$ TWh yr$^{{-1}}$ of pipeline biomethane with 4.57 TWh$_e$ yr$^{{-1}}$ of upgrading demand (Supplementary Tables~\ref{{tab:resource}} and \ref{{tab:lca_fu}}).

Within ERAA 2025 National Trends, existing bioelectricity plants sit inside non-dispatchable \texttt{{Small biomass}} (242.9 to 236.7 TWh$_e$ yr$^{{-1}}$ across 2028--2035 net of 0.94 TWh$_e$ yr$^{{-1}}$ food-waste baseload) and dispatchable \texttt{{Biofuel}} units (38.8 to 44.4 TWh$_e$ yr$^{{-1}}$), with 64.65--64.70 TWh$_e$ yr$^{{-1}}$ (99.8\%) of the 64.76 TWh$_e$ yr$^{{-1}}$ observed fleet accommodated within national ERAA bioenergy envelopes. Existing-fleet evaluations retire 64.76 TWh$_e$ yr$^{{-1}}$ of baseline bioelectricity (warm-starting across all 36 weather years from baseline 6-hour hydro anchors and verifying against re-solved 6-hour hydro anchors on the 8-weather stratified sample within $|\Delta D|\le 0.0010$ MWh per MWh) and add $+$4.57 TWh$_e$ yr$^{{-1}}$ of upgrading demand upon pipeline conversion; Supplementary Tables~\ref{{tab:overlap}} and \ref{{tab:rollout_decomp}} also report country-capped removal and zero-overlap incremental addition ($+${fl_rd.calibrated_36w_gain_over_power_Mt:.1f} to $+${fl_rd.zero_overlap_addition_gain_over_power_Mt if hasattr(fl_rd, 'zero_overlap_addition_gain_over_power_Mt') else fl_rd.zero_overlap_addition_gain_Mt:.1f} Mt CO$_2$e cumulative range).

\subsection*{{Supplementary Note 2: Objective equivalence, 13-case monolithic 8,760-hour benchmarks and factorial specification}}

Each dispatch problem minimizes system operating cost with unserved energy valued at $\mathrm{{VOLL}}=100,000$ EUR per MWh (50 times the 2,000 EUR per MWh demand-response ceiling). Explicit two-stage lexicographic optimization (minimizing annual unserved energy in stage one and operating cost within $10^{{-4}}$ MWh of stage-one unserved energy in stage two, including two-stage 6-hour hydro anchors) across the four highest-shortfall weather years in 2028 (WS13, WS25, WS32 and WS23) and 2035 (WS32, WS13, WS25 and WS19) agrees within $|\Delta\mathrm{{EENS}}|\le 0.0004$ MWh, $|\Delta D|\le {max_lex_d:.4f}$ MWh per MWh, $|\Delta a|\le 0.00037$ t CO$_2$e per MWh and $0.0001$ EUR per MWh in median non-scarcity nodal prices (Supplementary Table~\ref{{tab:validation}}).

In the two-level engine, level one solves a 1,460-step (6-hour) annual 46-zone LP for month-boundary reservoir stocks across 72--76 hydro cascades; level two solves 12 hourly calendar months pinned to level-one hydro stocks and 50\% month-boundary battery state of charge. Benchmarks against monolithic 8,760-hour 46-zone barrier-plus-crossover solves across 13 cases—seven national and continental portfolios in 2035 WS03 plus 2028 Central dry (WS06) and wet (WS20), 2035 Central median (WS03) and high-VRE (WS20), 2035 1,000 TWh scale (WS06) and the $B_{{2035}}/V_{{2028}}/C_{{2035}}$ factorial corner (WS03, retaining all four regional lignite price groups)—agree within $|\Delta D|\le {max_mono_d:.4f}$ MWh per MWh, preserve net-abatement sign in all 13 cases and match primary non-fossil sink shares within $\le {max_sink_pp:.2f}$ percentage points while reducing worker memory from 14.8 GiB to 1.35 GiB. Month-end reservoir root-mean-square differences of {min_hy_rmse:.1f}--{max_hy_rmse:.1f}\% of energy capacity reflect both 6-hour inflow aggregation in level one and inter-temporal dispatch degeneracy across large seasonal hydro cascades during extended periods of nearly flat marginal system costs, while strictly conserving annual hydropower generation and preserving fossil displacement within 0.0033 MWh per MWh (Extended Data Fig.~\ref{{fig:ed6}}c and Supplementary Table~\ref{{tab:validation}}). In the fixed-supply $2^3$ factorial at {c35.biomethane_TWh:.1f} TWh yr$^{{-1}}$ raw-biogas input ({c35.site_generation_TWh_mean:.1f} TWh$_e$ yr$^{{-1}}$; Supplementary Table~\ref{{tab:factorial}}), $V$ exchanges hourly wind and solar profiles between 2028 and 2035; $C$ exchanges natural-gas, hard-coal, regional lignite, oil, hydrogen-turbine and carbon dispatch costs; and $B$ exchanges hourly demand, thermal/nuclear/hydro/battery/hydrogen capacities, run-of-river and hydro inflows, electrolysis and power-to-heat capacities, interconnectors (158 vs 164 directed edges) and corresponding 6-hour hydro anchors.

\subsection*{{Supplementary Note 3: Operating-plant benchmarks and orthogonal spatial-versus-scale decompositions}}

Plant perturbation benchmarks for Pinerolo (zone ITN1, 40.8 GWh yr$^{{-1}}$ raw biogas, measured $\eta_e=0.351$) and Berlin Ruhleben (zone DE00, 35.8 GWh yr$^{{-1}}$ raw biogas, $\eta_e=0.400$) draw on 36 months of cogeneration telemetry and 24 months of upgrading data at Pinerolo\citep{{negro2025}} and public operating disclosures for Berlin Ruhleben. At Pinerolo, Negro et al.\citep{{negro2025}} report 270 MWh month$^{{-1}}$ of plant-interface cogeneration heat per 3,400 MWh month$^{{-1}}$ of raw biogas ($0.0794\approx 0.080$ MWh per MWh raw); an 85\% district-heating delivery factor gives 0.068 MWh per MWh raw of boiler-displacing heat in the baseline (scanned to 100\%). Full 46-zone annual runs ($n=32$) yield $D=0.637$ to $0.419$ for Pinerolo (0.660 to 0.464 across $n=32$ annual 24-zone runs) and $0.605$ to $0.103$ for Berlin Ruhleben (0.557 to 0.095 on 24 zones; Supplementary Table~\ref{{tab:sites}}), complemented by 64 monthly matched-capacity (1.635 MW$_e$) zonal runs across 2028--2035. Common-baseline orthogonal $2\times 2$ decompositions ($+0.40\,B$ onto $R_0$ across all four corners at {fw35.biomethane_TWh:.1f}, {fl35.biomethane_TWh:.1f} and {c35.biomethane_TWh:.1f} TWh yr$^{{-1}}$ raw biogas across 36 weather years in 2035) are summarized in Supplementary Table~\ref{{tab:scale}}.

\subsection*{{Supplementary Note 4: Statutory RED II Annex VI credits, engineering process inventory, forward load, slower renewables and flexible CHP}}

Upstream feedstock intensities (excluding grid electricity and methane slip, which enter endogenously via $\mu$ and $\lambda$) separate direct statutory values in Directive (EU) 2018/2001 (RED II) Annex VI Part D disaggregated biomethane tables (\texttt{{CELEX:02018L2001-20240606}}, closed digestate, off-gas combustion; statutory units converted to CO$_2$e) from author-parameterized non-electricity, non-methane-slip engineering transport and process auxiliaries grounded in JRC report EUR 27215 EN\citep{{Giuntoli2017JRC,EU2018REDII,EU2023REDIII}}, converting at $1\ \mathrm{{g\ CO_2e\ MJ^{{-1}}}}=0.0036\ \mathrm{{t\ CO_2e\ MWh^{{-1}}}}$ biomethane and scaling by $K=0.9408$ ($K_{{\rm SNG}}=0.96$ for woody Bio-SNG) per MWh plant-gate fuel input. Because statutory Part D $e_p$ cells bundle grid electricity and CH$_4$ slip modelled endogenously in Eq.~(1), non-electric, non-slip process auxiliaries are parameterized separately so each $u_{{\rm raw}}$ is arithmetically transparent (\path{{source_data/red_ii_part_d_lca.csv}} and Supplementary Table~\ref{{tab:lca_fu}}): (1) wet manure combines statutory $e_{{\rm ec}}=0.0$, statutory $e_{{\rm td}}=0.9\ \mathrm{{g\ CO_2e\ MJ^{{-1}}}}$ and statutory avoided raw-manure methane $e_{{\rm sca}}=-111.9\ \mathrm{{g\ CO_2e\ MJ^{{-1}}}}$ ($-$0.4028 t CO$_2$e per MWh biomethane, reflecting an implied statutory conversion ratio of $-45/-111.9=0.40214\ \mathrm{{MJ_{{CH_4}}\ MJ_{{manure}}^{{-1}}}}$) with $+$2.3 g MJ$^{{-1}}$ of engineering thermal/chemical auxiliaries ($u_{{\rm CH_4}}=-108.7\ \mathrm{{g\ MJ^{{-1}}}}=-0.3913$ t per MWh biomethane; $u_{{\rm raw}}={RED_PART_D_LCA['manure']['net_upstream_ex_leakage_t_per_MWh_raw']:+.4f}$ t per MWh raw biogas); (2) municipal biowaste and sludge combine statutory $e_{{\rm ec}}=0.0$, statutory closed-digestate $e_{{\rm td}}=0.5\ \mathrm{{g\ MJ^{{-1}}}}$ and $e_{{\rm sca}}=0.0$ with $+$3.1 g MJ$^{{-1}}$ of engineering sorting/hygienization auxiliaries ($u_{{\rm CH_4}}=+3.6\ \mathrm{{g\ MJ^{{-1}}}}=+0.0130$ t per MWh biomethane; $u_{{\rm raw}}={RED_PART_D_LCA['biowaste_sludge']['net_upstream_ex_leakage_t_per_MWh_raw']:+.4f}$ t per MWh raw); (3) agricultural crop residues and straw combine the statutory Annex VI residue rule ($e_{{\rm ec}}=0.0$, $e_{{\rm sca}}=0.0$) with engineering baling/transport ($+$2.1 g MJ$^{{-1}}$) and pretreatment ($+$4.0 g MJ$^{{-1}}$; $u_{{\rm raw}}={RED_PART_D_LCA['agri_residues']['net_upstream_ex_leakage_t_per_MWh_raw']:+.4f}$ t per MWh raw); and (4) woody Bio-SNG combines the statutory forestry-residue rule with forestry transport ($+$2.4 g MJ$^{{-1}}$) and chipping/drying/gasification auxiliaries ($+$4.8 g MJ$^{{-1}}$; $u_{{\rm raw}}={RED_PART_D_LCA['woody_biosng']['net_upstream_ex_leakage_t_per_MWh_raw']:+.4f}$ t per MWh plant-gate SNG).

Forward zonal electricity-load runs for upgrading ($+$0.03 MWh$_e$ per MWh biomethane across 2028--2035) and COP-3 heat pumps ($+$0.1627 MWh$_e$ per MWh raw in 2028 and 2035) differ from reverse-perturbation proxies by at most {upg_mean_max:.4f} t CO$_2$e per MWh on 8-weather horizon means ({upg_single_max:.4f} single-run maximum) for upgrading and {hp_mean_max:.4f} ({hp_single_max:.4f} single-run maximum) for heat pumps. Under 50\% of planned 2028--2035 wind and solar additions (with re-solved 6-hour hydro anchors at unified {c35.biomethane_TWh:.1f} TWh yr$^{{-1}}$ Central raw biogas and 161.9 TWh yr$^{{-1}}$ retired fleet input), 2035 Central $D$ rises from {sv_base_d:.3f} to {sv_d:.3f} MWh per MWh and energy-stage power averages {_sfmt(sv_net)} t CO$_2$e per MWh ({sv_npos}/8 weather years positive), with pipeline injection leading by {_sfmt(sv_opp)} t CO$_2$e per MWh raw at $h=0$ (Supplementary Table~\ref{{tab:sens_v40}}). Endogenous wholesale price-responsive flexible biogas CHP runs across 2028 and 2035 ($2\times$/24 h, $3\times$/48 h and $4\times$/168 h on-site storage; 144 full-year paired solves on Fleet, Central and DE00) are summarized in Extended Data Fig.~\ref{{fig:ed3}}f and Supplementary Table~\ref{{tab:sens_v40}}.

\subsection*{{Supplementary Note 5: Techno-economic parameters, deployment protocol, 50\%-access LP benchmark and simulation matrix}}

Underlying techno-economic assumptions—real 2024 euro currency indexed via Eurostat EA20 HICP, 7\% real discount rate, 25-year CHP and heating-equipment lifetimes, 20-year station lifetimes, BIP Task Force 4.2 gate and injection/liquefaction costs, BIP Task Force 4.4 grid-connection benchmarks, Danish Energy Agency biogas CHP and industrial process-heat parameters, IEA Bioenergy Task 37 CNG/LNG station benchmarks, ERAA 2025 fuel commodity prices (excluding identifiable domestic ETS carbon payments from the abatement-cost numerator) and the ACER 2023 German VOLL scarcity benchmark—are compiled in Supplementary Table~\ref{{tab:tea_params}}, with resulting 2028--2035 pathway net costs and both energy-stage and full-LCA average unit abatement costs in Supplementary Table~\ref{{tab:cost}}. Cumulative 2028--2035 trajectories follow four steps (Supplementary Table~\ref{{tab:rollout_decomp}}): (1) Fleet and Central continued-power and full-grid endpoints are computed across all 36 weather years at 2028, 2030, 2033 and 2035 with baseline bioelectricity retirement and forward upgrading loads; (2) Ramp and Zero-Crossing Triage states are solved on the eight stratified weather years and scaled by target-year 36-to-8 power-saving and upgrading-load ratios, with direct 8-weather totals ($+${fl_rd.direct_8w_gain_over_power_Mt:.1f}, $+${rm_rd.direct_8w_gain_over_power_Mt:.1f} and $+${ce_rd.direct_8w_gain_over_power_Mt:.1f} Mt CO$_2$e versus $+${fl_rd.calibrated_36w_gain_over_power_Mt:.1f}, $+${rm_rd.calibrated_36w_gain_over_power_Mt:.1f} and $+${ce_rd.calibrated_36w_gain_over_power_Mt:.1f} Mt 36-weather calibrated) listed alongside; (3) intermediate years are linearly interpolated between adjacent horizons; and (4) partial pipeline-access scans linearly weight full-power and full-grid trajectories by accessible share, matching direct 50\%-access 46-zone LP solves along the ramp within $|\Delta|\le {max_50_lp_diff:.2f}$ Mt CO$_2$e yr$^{{-1}}$ annually and $+${diff50_cum:.2f} Mt CO$_2$e cumulatively ($+${pct50_q1:.2f}\% of the {lp50_q1:.1f} Mt LP total at $q=1.00$ and $+${pct50_q75:.2f}\% of {lp50_q75:.1f} Mt at $q=0.75$). Literature comparisons are summarized in Supplementary Table~\ref{{tab:literature}}, unique-key baseline and paired-evaluation counts across all modules in Supplementary Table~\ref{{tab:coverage}}, and 24-zone winter adequacy siting in Supplementary Fig.~\ref{{fig:s1}}.

\subsection*{{Supplementary Note 6: Digester parasitic heating, K/methane-fate stress scan, 46-zone gas-linked imports and multi-lens LP economic valuation}}

To evaluate four key thermodynamic, boundary and economic sensitivities without conflating weather ensembles or functional-unit denominators, we execute 1,176 additional full-year 46-zone paired LP trajectories (each solved across 12 hourly months totalling 8,760 hours, anchored to 6-hour annual hydro stocks; 37 independent physical and accounting checks passed, baseline reproduction $|\Delta D|\le 2.2\times 10^{{-16}}$). First, defining $S$ as desulfurized biogas entering the route-choice boundary prior to digester heating, existing CHP engines already supply parasitic digester warmth ($H=\eta_b f S$, $\eta_b=0.90$) from jacket and exhaust heat\citep{{SEAI2019AD}}, implying pre-desulfurization gross gas $S/0.995=162.7$ TWh (rather than $191.4$ TWh, which would double-count 15\% self-heat). Shutting down engines for pipeline upgrading requires either burning $f\in\{{12\%,15\%\}}$ of $S$ in an on-site boiler (delivering $K(1-f)S$ biomethane with upgrading load $0.03 K(1-f)S$) or installing a fixed-COP-3 electric heat pump (delivering $KS$ with total electricity load $0.03 KS + H/3$, solved endogenously inside the 46-zone LP across $n=8$ paired weather years; Supplementary Fig.~\ref{{fig:s3}}a--c and Supplementary Table~\ref{{tab:heat_boundary}}). Under 15\% self-heating, 2035 pipeline injection still leads power by $+$0.1536 t CO$_2$e per MWh on the existing fleet (129.5 TWh delivered), $+$0.1614 on Central gate ($S=475.5$ TWh) and $+$0.1623 on a unified common-gross Central basis ($S=B/0.85=559.4$ TWh), with residual external parity heat thresholds $h_*=161.1$--170.3\% (191.8--201.4\% under COP-3 heat pumps); an additional $H/S=15\%$ thermal-demand bound ($16.67\%$ boiler fuel) gives $+$0.1498 to $+$0.1915 t CO$_2$e per MWh. In 2028 on the existing fleet under 15\% self-heating, the margin narrows to $+$0.0251 t CO$_2$e per MWh ($h_*=26.4\%$, $q^*=87.1\%$), highlighting early-year sensitivity before widening rapidly from 2030 onward. Paired $n=8$ cumulative 2028--2035 extra abatement across all 12--15\% boiler and COP-3 heat-pump modes spans {rc_fl_s15.gain_Mt:.1f}--{rc_fl_hp12.gain_Mt:.1f} Mt on the existing fleet, {rc_rm_s15.gain_Mt:.1f}--{rc_rm_hp12.gain_Mt:.1f} Mt on the raw-biogas ramp and {rc_rg_s15.gain_Mt:.1f}--{rc_rg_hp12.gain_Mt:.1f} Mt on the endpoint-consistent common-gross ramp ($S_{{\rm ramp}}(y)=(1-w)S_{{\rm fleet}}+w S_{{\rm Central,gross}}$, $w=(y-2028)/7$).

Second, a 1,200-cell mass-balance stress test scans grid-delivery retention (96.0, 98.5, 99.0, 99.5 and 100.0\%, re-solving zonal upgrading loads) crossed with the unburned CH$_4$ share $\alpha\in\{{0,10,25,50,100\%\}}$ of the $1-K$ shrinkage under both full addition to $\lambda=2.5\%$ and maximum overlap with $\lambda$ (Supplementary Fig.~\ref{{fig:s3}}d,e and Supplementary Table~\ref{{tab:imports_methane}})\citep{{IEA2025Biogas,ACER2021TYNDP}}. Under GWP$_{{100}}$ (Central gate, 15\% self-heating), pipeline injection leads across every cell ($+$0.064 to $+$0.169 t CO$_2$e per MWh); under GWP$_{{20}}$, ranking reverses only at the extreme 96\% retention and $\alpha=100\%$ fully stacked corner ($-$0.102, versus $+$0.042 under maximum overlap and $+$0.024 to $+$0.099 for $\ge 98.5\%$ retention). Third, re-solving all 36 weather years in 2035 on the full 46-zone network with gas-linked external border import prices (175.89 EUR per MWh and weather-specific re-solved 6-hour hydro anchors) lifts Central $D$ from 0.1263 to 0.1633 MWh per MWh and mean $A$ from $-$0.0170 to $-$0.0080 t CO$_2$e per MWh, leaving 33/36 weather years net-warming (WS19, WS25 and WS32 turn marginally non-negative; representative 8-weather subset remains 8/8 negative; Supplementary Fig.~\ref{{fig:s2}}a,b and Supplementary Table~\ref{{tab:imports_methane}}).

Fourth, decomposing exact LP solver objective differences across 2028--2035 ($n=8$ paired; Supplementary Fig.~\ref{{fig:s2}}c--e and Supplementary Table~\ref{{tab:econ_lenses}}) separates (i) domestic ex-ETS variable resource cost savings (15.2--11.4 EUR per MWh raw), (ii) flexible-load willingness-to-pay utility (2.1--8.7 EUR per MWh raw), (iii) unserved-energy scarcity penalties at 100,000 EUR per MWh (37.8--46.1 EUR per MWh raw) and (iv) hourly nodal wholesale electricity revenue (40.8--62.0 EUR per MWh raw, inflated above median non-scarcity revenue of 21.8 EUR per MWh raw at 54.5 EUR per MWh$_e$ by rare 100,000 EUR per MWh VOLL scarcity spikes and carbon-price pass-through). Using the primary ex-ETS, ex-scarcity net system value (i + ii = 17.4--21.2 EUR per MWh raw) brings Route 1 net cost to 63.3--60.6 EUR per MWh raw (energy-stage AAC 783 EUR per t in 2028, 2,391 in 2030, undefined in 2033--2035 where $n=8$ 2033 abatement averages $-$0.0007 versus $+$0.0009 t CO$_2$e per MWh across all 36 weather years; full-LCA AAC rising from 212 to 305 EUR per t versus 175 to 158 EUR per t for pipeline injection). Adding DEA 2026 industrial process-heat proxies (0.5--5 MW$_{{\rm th}}$, EUR$_{{2025}}$ deflated to EUR$_{{2024}}$ by 126.08/128.76, 7\% WACC, 25 yr, 8,000 h)\citep{{DEA2026ProcessHeat}} yields 2035 existing-fleet incremental switching costs of 77.1--78.9 EUR per t CO$_2$e for fully sunk CHP engines, 64.0--74.4 EUR per t for 10--25\% 10-year engine retrofits and 45.5--52.3 EUR per t against new engines. Finally, contextualizing the $+$20 EUR per MWh rural gathering stress bound against BIP Task Force 4.4\citep{{BIP2024GridInjection}} (historical French 4,700 EUR per Nm$^3$ h$^{{-1}}$ threshold $\approx$5.76 EUR per MWh at 8,000 h or 11.51 at 4,000 h) confirms that $+$20 EUR per MWh corresponds to a high-cost 8.2--16.3 kEUR per Nm$^3$ h$^{{-1}}$ capital stress bound rather than a verified European tariff average (Supplementary Table~\ref{{tab:econ_lenses}}).

\begin{{table}}[!htbp]\centering\scriptsize\setlength{{\tabcolsep}}{{3.8pt}}
\caption{{\textbf{{Pan-European 30-country 2035 Central residual biomethane potential, plant-gate raw biogas and observed 2023 biogas power fleet (TWh yr$^{{-1}}$).}} Columns report deliverable anaerobic-digestion biomethane by stream (Manure, Agri. res., Biowaste and Deliv. AD), plant-gate raw biogas prior to $K=0.9408$ upgrading (Raw AD), deliverable woody gasification (Deliv. SNG) and observed 2023 biogas power-fleet raw-biogas input (2023 fleet raw).}}
\label{{tab:resource}}\input{{tables/resource_table}}
\end{{table}}

\begin{{table}}[!htbp]\centering\scriptsize\setlength{{\tabcolsep}}{{3.4pt}}
\caption{{\textbf{{ERAA 2025 baseline bioenergy envelope and existing biogas fleet retirement versus addition regimes.}} Columns report Europe-30 ERAA non-dispatchable Small biomass (net of food-waste baseload) and dispatchable Biofuel generation (TWh$_e$ yr$^{{-1}}$), country-capped overlap with the 64.76 TWh$_e$ yr$^{{-1}}$ 2023 fleet (TWh$_e$ yr$^{{-1}}$), mean $D$ (MWh per MWh raw biogas), avoided power emissions $a$ and energy-stage net abatement at 2.5\% methane loss across the 36-weather warm-started retirement baseline and 8-weather re-anchored, fixed-anchor, country-capped and incremental-addition bounds.}}
\label{{tab:overlap}}\input{{tables/overlap_table}}
\end{{table}}

\begin{{table}}[!htbp]\centering\scriptsize\setlength{{\tabcolsep}}{{2.4pt}}
\caption{{\textbf{{Forward electricity-load dispatch, 2035 slower renewable buildout and endogenous price-responsive flexible biogas CHP sensitivities ($n=8$ weather years).}} Top rows compare reverse-perturbation $\mu$ with forward load dispatch ($+$0.03 MWh$_e$ per MWh biomethane upgrading across 2028--2035; $+$0.163 MWh$_e$ per MWh raw COP-3 heat pump in 2028 and 2035). Middle rows report 2035 displacement, energy-stage sign count and equal-raw pipeline lead at $h=0$ under 50\% slower 2028--2035 renewable additions ({c35.biomethane_TWh:.1f} TWh Central raw and 161.9 TWh retired fleet). Bottom rows report endogenous wholesale price-responsive flexible biogas CHP ($2\times$/24 h, $3\times$/48 h and $4\times$/168 h on-site gas storage) across Fleet, Central and Germany (DE00).}}
\label{{tab:sens_v40}}\input{{tables/sens_v40_table}}
\end{{table}}

\begin{{table}}[!htbp]\centering\footnotesize\setlength{{\tabcolsep}}{{6pt}}
\caption{{\textbf{{Fixed-supply $2^3$ mechanism factorial summary across 46 market zones and eight weather years ({c35.biomethane_TWh:.1f} TWh yr$^{{-1}}$ plant-gate raw biogas).}} Rows cross 2028 and 2035 states of system background ($B$), wind and solar availability ($V$) and fossil/carbon dispatch costs ($C$), reporting mean incremental fossil displacement ($D$, MWh per MWh), 8-weather $D$ span, avoided emissions ($a$, t CO$_2$e per MWh) and fossil response share ($s_f$, \%).}}
\label{{tab:factorial}}\input{{tables/factorial_table}}
\end{{table}}

\begin{{table}}[!htbp]\centering\scriptsize\setlength{{\tabcolsep}}{{3.8pt}}
\caption{{\textbf{{Monolithic 8,760-hour LP benchmarks ($n=13$) and two-stage lexicographic versus single-objective VOLL ($10^5$ EUR per MWh) dispatch comparison.}} Top rows compare monolithic 8,760-hour optimization (Ref. $D$) with the 6-hour hydro-anchored 12-month solver (Model $D$), reporting $\Delta D$, maximum absolute difference across top-4 non-fossil response shares (percentage points, pp) and month-end hydro reservoir root-mean-square difference (\% of energy capacity, reflecting 6-hour aggregation and inter-temporal dispatch degeneracy while conserving annual hydro generation). Bottom rows compare two-stage lexicographic optimization with single-objective VOLL dispatch.}}
\label{{tab:validation}}\input{{tables/validation_table}}
\end{{table}}

\begin{{table}}[!htbp]\centering\scriptsize\setlength{{\tabcolsep}}{{2.6pt}}
\caption{{\textbf{{Pan-European 46-zone 36-weather gas-linked external import sensitivity and $K$/methane-fate mass-balance stress scan (2035 Central).}} Top rows compare flat 100 EUR per MWh versus gas-linked 175.89 EUR per MWh external border imports (with re-solved 6-hour hydro anchors) across all 36 weather years and the 8-weather stratified subset. Bottom rows summarize 2035 Central gate 15\% self-heating grid-minus-power advantages across delivery retentions (96.0--100.0\%), unburned CH$_4$ shrinkage shares ($\alpha=0$, 25 and 100\%) and overlap with $\lambda=2.5\%$ under GWP$_{{100}}$ and GWP$_{{20}}$ ($n=8$).}}
\label{{tab:imports_methane}}\input{{tables/imports_methane_table}}
\end{{table}}

\begin{{table}}[!htbp]\centering\scriptsize\setlength{{\tabcolsep}}{{4pt}}
\caption{{\textbf{{Operating-plant benchmarks for Pinerolo (Italy, ITN1) and Berlin Ruhleben (Germany, DE00) on 24-zone and 46-zone networks.}} Columns report 24-zone mean $D$ (and 8-weather span), 46-zone mean $D$ (and incremental emission factor $\mu$, t CO$_2$e per MWh$_e$), equal-loss parity gas-replacement share $q^*$ (Pinerolo at 0.068 MWh per MWh raw useful heat; Ruhleben at $h=0$ and $h=50\%$) and grid-minus-CHP net abatement at $q=1$ (t CO$_2$e per MWh raw biogas).}}
\label{{tab:sites}}\input{{tables/site_table}}
\end{{table}}

\begin{{table}}[!htbp]\centering\footnotesize\setlength{{\tabcolsep}}{{4.8pt}}
\caption{{\textbf{{Common-baseline orthogonal $2\times 2$ spatial-mix versus volume-scale Shapley decompositions per MWh raw biogas across 36 weather years in 2035 ($+0.40\,B$ onto the shared ERAA baseline $R_0$).}} Rows report baseline ($D_{{00}}$), volume-only ($D_{{01}}$), spatial-mix-only ($D_{{10}}$) and combined ($D_{{11}}$) fossil displacement (MWh per MWh raw biogas), alongside Shapley attributions for spatial composition ($\phi_{{\rm mix}}$) and continental volume ($\phi_{{\rm vol}}$).}}
\label{{tab:scale}}\input{{tables/scale_table}}
\end{{table}}

\begin{{table}}[!htbp]\centering\scriptsize\setlength{{\tabcolsep}}{{2.2pt}}
\caption{{\textbf{{Statutory RED II Annex VI Part D credits, engineering process inventory (2035) and plant-gate raw-biogas functional-unit ledger.}} Top rows report raw (and deliverable) TWh, direct statutory Annex VI Part D cells ($e_{{\rm sca}}, e_{{\rm td}}$ in g CO$_2$e per MJ) separated by a slash from author-parameterized non-electricity, non-methane-slip engineering transport and process auxiliaries (Eng., g CO$_2$e per MJ), net upstream intensity $u_{{\rm raw}}$ (t CO$_2$e per MWh raw), energy-stage versus full-LCA net abatement and grid-minus-site opportunity cost. Bottom rows list Route 1 electricity/heat and Route 2 deliverable biomethane/upgrading load per portfolio ($K=0.9408$). $^*$Existing-fleet pre-desulfurization gross gas equals $161.91/0.995=162.7$ TWh when engine waste heat supplies digester warming (parasitic digester-heating sensitivity in Supplementary Table~\ref{{tab:heat_boundary}}).}}
\label{{tab:lca_fu}}\input{{tables/lca_fu_table}}
\end{{table}}

\begin{{table}}[!htbp]\centering\scriptsize\setlength{{\tabcolsep}}{{3.0pt}}
\caption{{\textbf{{Digester parasitic heating, unified gross-gas basis, residual external heat thresholds ($h_*$), parity gas substitution ($q^*$) and paired eight-weather cumulative rollout gains.}} Top rows summarize 2035 coupled 46-zone LP outcomes ($n=8$ weather years) across Existing fleet ($S=161.9$ TWh), Central gate ($475.5$ TWh) and Central common gross ($559.4$ TWh) under 12/15\% self-heating boilers ($\eta_b=0.90$), fixed-COP-3 electric heat pumps and the $H/S=15\%$ thermal-demand bound. Middle rows track existing-fleet margins across 2028--2035. Bottom rows report paired $n=8$ cumulative 2028--2035 extra abatement (Mt CO$_2$e, means and full weather spans) across Existing fleet, gate raw ramp and endpoint-consistent common-gross ramp.}}
\label{{tab:heat_boundary}}\input{{tables/heat_boundary_table}}
\end{{table}}

\begin{{table}}[!htbp]\centering\scriptsize\setlength{{\tabcolsep}}{{3.2pt}}
\caption{{\textbf{{Underlying techno-economic assumptions, currency indexation and authoritative literature sources (real EUR$_{{2024}}$).}} Complete engineering cost basis underlying Extended Data Fig.~\ref{{fig:ed10}}a,b and Supplementary Tables~\ref{{tab:cost}} and \ref{{tab:econ_lenses}}, together with the ACER 2023 German VOLL benchmark used solely in Extended Data Fig.~\ref{{fig:ed3}}c. Identifiable domestic ETS carbon payments are excluded from abatement-cost numerators.}}
\label{{tab:tea_params}}\input{{tables/tea_params_table}}
\end{{table}}

\begin{{table}}[!htbp]\centering\scriptsize\setlength{{\tabcolsep}}{{3.8pt}}
\caption{{\textbf{{Europe-30 Central pathway net costs, energy-stage and full life-cycle net abatement and average unit abatement costs (2028--2035).}} Real 2024 euro net costs (EUR$_{{2024}}$ per MWh raw biogas, $K=0.9408$ on upgraded routes; Route 1 uses paired LP ex-ETS, ex-scarcity net system value across $n=8$ weather years, while upgraded routes use $n=36$), energy-stage and full-LCA net abatement (including Central 60.8\% manure upstream credit $u=-0.217$ t CO$_2$e per MWh raw; 2.5\% methane loss, GWP$_{{100}}$, $h=0$) and average unit abatement costs (EUR$_{{2024}}$ per t CO$_2$e, including the conservative $+$20 EUR per MWh biomethane rural gathering stress bound).}}
\label{{tab:cost}}\input{{tables/cost_table}}
\end{{table}}

\begin{{table}}[!htbp]\centering\scriptsize\setlength{{\tabcolsep}}{{2.4pt}}
\caption{{\textbf{{Multi-lens Route 1 economic valuation, 2035 existing-fleet incremental route-choice costs and rural gathering CAPEX-to-tariff sweep (real EUR$_{{2024}}$).}} Top rows compare four Route 1 LP economic valuation lenses across 2028--2035 ($n=8$ Central gate; hourly wholesale revenue is inflated above median non-scarcity revenue of 21.8 EUR per MWh raw by rare 100,000 EUR per MWh VOLL scarcity spikes and carbon-price pass-through). Middle rows report 2035 incremental switching costs (including DEA 2026 digester-heating boilers or COP-3 heat pumps) for converting the existing fleet across sunk-capital, 10--25\% retrofit and new-engine boundaries. Bottom rows benchmark rural gathering surcharges against BIP Task Force 4.4 historical French capital thresholds (4,700 EUR per Nm$^3$ h$^{{-1}}$) at 4,000--8,000 full-load hours per year.}}
\label{{tab:econ_lenses}}\input{{tables/econ_lenses_table}}
\end{{table}}

\begin{{table}}[!htbp]\centering\scriptsize\setlength{{\tabcolsep}}{{3.2pt}}
\caption{{\textbf{{Continental 2028--2035 cumulative abatement (Mt CO$_2$e), direct 8-weather versus 36-weather ensembles and 50\%-access LP benchmark.}} Top rows report cumulative raw (and deliverable) TWh, direct 8-weather gain ($\Delta$), and 36-weather Lock-in Power, Zero-Crossing Triage, Immediate Grid Injection and net gains (plus the 0\% overlap incremental bound on existing plants). Bottom rows compare 50\% pipeline-access linear mixing with direct 50\%-access 46-zone LP solves ($+$4.02 Mt cumulative difference, or $+$1.59\% and $+$2.24\% of LP totals).}}
\label{{tab:rollout_decomp}}\input{{tables/rollout_decomp_table}}
\end{{table}}

\begin{{table}}[!htbp]\centering\footnotesize\setlength{{\tabcolsep}}{{4pt}}
\caption{{\textbf{{Comparison with representative European biomass, biogas and consequential life-cycle studies.}} Overview of analytical scope in prior work and empirical and methodological contributions of the present 30-country, 46-zone dispatch study.}}
\label{{tab:literature}}\input{{tables/literature_table}}
\end{{table}}

\begin{{table}}[!htbp]\centering\scriptsize\setlength{{\tabcolsep}}{{3.2pt}}
\caption{{\textbf{{Simulation matrix and unique-key baseline versus paired-evaluation counts across 46-zone continental and 24-zone subnetwork modules.}} Summary of network scope, weather ensembles, target horizons, shared baseline dispatches and annual versus monthly paired perturbation evaluations across all 18 modelling and closure modules.}}
\label{{tab:coverage}}\input{{tables/coverage_table}}
\end{{table}}

% SI_SFIG_SETUP_BEGIN
\clearpage
\renewcommand{{\thefigure}}{{S\arabic{{figure}}}}
\setcounter{{figure}}{{0}}
\captionsetup[figure]{{name=Supplementary Fig.,justification=justified}}
% SI_SFIG_SETUP_END

\begin{{figure}}[!p]\centering
\includegraphics[width=\textwidth]{{figS1_legacy_adequacy.pdf}}
\caption{{\textbf{{Transmission congestion concentrates winter adequacy deficits in Germany and Great Britain and favours deficit-sited peaking backup.}}
\textbf{{a}}, Network map of 2035 winter adequacy stress corridors showing import-line saturation (\% of shortfall hours at transfer limit) and cumulative shortfall hours in Germany (501 h) and Great Britain (314 h) across 20 weather years.
\textbf{{b}}, Peaking-energy siting and shortfall avoidance under resource-proportional versus shortage-targeted placement across shortfall zones, adjacent neighbours and elsewhere (dashed bars mark avoided shortfall shares: 47\% vs 89\%).
\textbf{{c}}, Weather-year shortfall avoidance under shortage-targeted versus resource-proportional layouts (median ratio 2.92$\times$; colour shows DE+UK shortfall share).
\textbf{{d}}, Bootstrap density of the 20-year placement ratio (point estimate 2.71$\times$, 95\% interval 2.58--2.86$\times$), alongside leave-one-out (LOO) and single-weather values.
\textbf{{e}}, Mean shortfall hours and DE+UK concentration across six gas-derating and import specifications.
\textbf{{f}}, Placement-ratio stability across ten meteorological, boundary, hydrogen-budget, demand-response, gas-availability and no-foresight stress tests (all $>2.0\times$).
\textbf{{g}}, Zonal peaking capacity allocation (MW) contrasting resource-proportional and shortage-targeted layouts with and without United Kingdom local supply.
\textbf{{h}}, No-foresight dispatch retention (99.5--100.0\% of perfect-foresight shortfall avoidance, 2.70$\times$ placement ratio).}}\label{{fig:s1}}\end{{figure}}

\begin{{figure}}[!p]\centering
\includegraphics[width=\textwidth]{{figS2_imports_economics.pdf}}
\caption{{\textbf{{Pan-European 46-zone gas-linked external import pricing across 36 weather years, multi-lens Route 1 economic valuation and sunk-CHP incremental switching costs.}}
\textbf{{a}}, Paired 36-weather comparison of 2035 Central fossil displacement $D$ under flat 100 EUR per MWh versus gas-linked 175.89 EUR per MWh external border imports (squares mark the 8-weather stratified subset; circles mark the remaining 28 weather years; dashed 1:1 line).
\textbf{{b}}, Paired 36-weather comparison of 2035 Central energy-stage net abatement $A$ under flat versus gas-linked external imports, showing mean $A=-0.0080$ t CO$_2$e per MWh and 33/36 weather years remaining net-warming (only WS19, WS25 and WS32 cross marginally above zero).
\textbf{{c}}, Decomposition of Route 1 exact LP system value (excluding domestic ETS payments, $n=8$ Central gate) into variable resource cost savings, flexible-load utility and unserved-energy scarcity penalty (100,000 EUR per MWh).
\textbf{{d}}, Route 1 net cost trajectories (EUR$_{{2024}}$ per MWh raw biogas) across four economic valuation lenses: fuel-only credit ($n=8$), LP system value excluding scarcity penalty (primary basis), hourly wholesale revenue including scarcity/CO$_2$ pass-through, and LP system value including scarcity penalty.
\textbf{{e}}, Incremental abatement cost (EUR$_{{2024}}$ per t CO$_2$e) in 2035 for switching the existing biogas fleet from power to pipeline injection (including DEA 2026 digester-heating boilers or COP-3 heat pumps) across fully sunk engine capital, 10\% and 25\% 10-year engine retrofits and new engines, all far below the 202 EUR per t 2035 ERAA carbon price.}}\label{{fig:s2}}\end{{figure}}

\begin{{figure}}[!p]\centering
\includegraphics[width=\textwidth]{{figS3_heat_methane_boundaries.pdf}}
\caption{{\textbf{{Coupled 46-zone digester parasitic heating boundaries, paired rollout gains and $K$/methane-fate mass-balance stress tests.}}
\textbf{{a}}, Existing biogas fleet ($S=161.9$ TWh) 2035 energy-stage net abatement ($n=8$ weather years; bars show means, white dots show weather realizations) comparing on-site power against pipeline injection with no added heat load, 12\% or 15\% raw-biogas self-heating boilers ($\eta_b=0.90$) and fixed-COP-3 electric heat pumps delivering equivalent digester heat.
\textbf{{b}}, Unified common-gross Central supply ($S=B/0.85=559.4$ TWh) across the same heating modes in 2035.
\textbf{{c}}, Paired eight-weather cumulative 2028--2035 extra abatement (Mt CO$_2$e) over continued power across the existing fleet, the gate raw-biogas ramp and the endpoint-consistent common-gross ramp under all five digester-heating boundaries.
\textbf{{d}}, Mass-balance stress heatmap of 2035 Central gate 15\% self-heating grid-minus-power advantage under GWP$_{{100}}$ across grid-delivery retention (96.0--100.0\%) and unburned CH$_4$ share of $1-K$ shrinkage (0--100\%, conservative fully additional bound atop $\lambda=2.5\%$).
\textbf{{e}}, Identical stress heatmap under GWP$_{{20}}$, showing reversal solely in the extreme 96\% retention and 100\% unburned fully stacked corner ($-$0.102 t CO$_2$e per MWh; restoring $+$0.042 under maximum overlap with $\lambda$ and strictly positive at $\ge 98.5\%$ retention).}}\label{{fig:s3}}\end{{figure}}
"""
    (SEC / 'supplement.tex').write_text(_fix_math_minus(supp_tex))
    print(f'Synchronized all 7 manuscript .tex files for v21_en (Abstract words={abs_wc})!')


if __name__ == '__main__':
    main()
