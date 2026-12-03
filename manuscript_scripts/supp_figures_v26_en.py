"""Reproduce Extended Data / Supplementary figures (13 figures) directly from source_data/ (Europe-30 / 46-zone, v26)."""
from __future__ import annotations
import sys
import hashlib
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import zoom
from matplotlib import colors
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
from matplotlib.patches import Rectangle, FancyArrowPatch, Patch, Ellipse, Polygon
from style_v26_en import (
    plt, fig, ax, label, grid, yearaxis, band, textheat, repel, laea,
    countrymap, export, read, read_json, C, YC, YC_WARM, SEQ, BLUE, WARM, DIV,
    INK, MUTED, GREY, GRID, FIG, QA, SD, V, SOURCES, ribbon
)

YEARS = [2028, 2030, 2033, 2035]
RHO = 0.072
GWP100_BIO = 27.0
GWP20_BIO = 79.7


def read52(name: str) -> pd.DataFrame:
    p = SD / 'site52' / f'{name}.csv'
    SOURCES[f'site52/{p.name}'] = hashlib.sha256(p.read_bytes()).hexdigest()
    return pd.read_csv(p)


def read57(name: str) -> pd.DataFrame:
    p = SD / 'review57' / f'{name}.csv'
    SOURCES[f'review57/{p.name}'] = hashlib.sha256(p.read_bytes()).hexdigest()
    return pd.read_csv(p)


def finish(f, axes, name, letters='abcdefghij'):
    for a_obj, ltr in zip(axes, letters):
        label(f, a_obj, ltr)
    export(f, name)


def ed1_system_resources():
    cap = read('eraa_capacities_46zones').set_index('technology')
    cf = read('counterfactual_46zones')
    pr = read('eraa_dispatch_costs')
    scope = read('resource_scope_summary_v39')
    res = read('resource_v39_pan_europe')
    obs = read('observed_biogas_and_gas_2023_eu30')

    f = fig(188)
    a = ax(f, 13, 8, 54, 41)
    b = ax(f, 82, 8, 44, 41)
    c = ax(f, 141, 8, 37, 41)

    d = ax(f, 13, 65, 47, 41)
    e = ax(f, 75, 65, 47, 41)
    f_ax = ax(f, 136, 65, 42, 41)

    g = ax(f, 1.5, 120, 78, 47)
    h = ax(f, 96, 126, 82, 41)

    # --- a: 46-zone installed capacity (GW) ---
    order_cap = [
        ('Coal and lignite', C['brown']), ('Nuclear', C['purple']), ('Gas', C['power']),
        ('Hydropower', '#4B7B9D'), ('Hydrogen turbines', C['sand']), ('Batteries', C['blue']),
        ('Wind', '#7BA7CA'), ('Solar', '#E5C365')
    ]
    xf = np.linspace(2028, 2035, 120)
    vals_c = {k: PchipInterpolator(YEARS, cap.loc[k, [str(y) for y in YEARS]].to_numpy())(xf) for k, _ in order_cap}
    base = np.zeros_like(xf)
    mids = []
    for k, col in order_cap:
        a.fill_between(xf, base, base + vals_c[k], color=col, lw=0, alpha=0.95)
        a.plot(xf, base + vals_c[k], color='white', lw=0.3)
        mids.append(base[-1] + vals_c[k][-1] / 2.0)
        base = base + vals_c[k]
    ly = repel(mids, 200.0)
    ly = ly + max(0.0, 65.0 - ly.min())
    short_n = {'Coal and lignite': 'Coal', 'Hydrogen turbines': 'H$_2$', 'Batteries': 'Batt.', 'Hydropower': 'Hydro'}
    for (k, _), m_, l_ in zip(order_cap, mids, ly):
        a.plot([2035, 2035.4], [m_, l_], color=GREY, lw=0.45)
        a.text(2035.5, l_, f'{short_n.get(k, k)} {cap.loc[k, "2035"]:.0f}', fontsize=7.0, va='center', ha='left')
    a.set_xlim(2028, 2040.2)
    a.set_ylim(0, max(2400.0, float(base.max()) * 1.10))
    a.set_xticks(YEARS)
    a.set_xticklabels(["'28", "'30", "'33", "'35"])
    a.set_xlabel('Target year')
    a.set_ylabel('Installed capacity, 46 zones (GW)')

    # --- b: 46-zone counterfactual curtailment rate vs fossil share ---
    for y in YEARS:
        t = cf[cf.year == y]
        b.scatter(100.0 * t.curtail_rate, 100.0 * t.fossil_share, s=7, color=YC_WARM[y], alpha=0.55, lw=0, zorder=2)
    mn = cf.groupby('year')[['curtail_rate', 'fossil_share']].mean() * 100.0
    b.plot(mn.curtail_rate, mn.fossil_share, color=INK, lw=1.0, zorder=3)
    for y in YEARS:
        b.scatter(mn.loc[y, 'curtail_rate'], mn.loc[y, 'fossil_share'], s=24, color=YC_WARM[y], edgecolor=INK, lw=0.55, zorder=4)
        dx, dy, ha = {2028: (0.45, 0.2, 'left'), 2030: (-0.45, -0.4, 'right'), 2033: (0.4, 0.4, 'left'), 2035: (0.45, 0.0, 'left')}[y]
        b.text(mn.loc[y, 'curtail_rate'] + dx, mn.loc[y, 'fossil_share'] + dy, str(y), fontsize=7.0, ha=ha, va='center')
    b.set_xlim(max(0.0, float(cf.curtail_rate.min() * 100) - 1.0), float(cf.curtail_rate.max() * 100) + 2.2)
    b.set_ylim(0, float(cf.fossil_share.max() * 100) + 2.5)
    b.set_xlabel('Curtailment (% of VRE)')
    b.set_ylabel('Fossil share of demand (%)')
    grid(b)

    # --- c: Dispatch cost crossing ---
    for col_k, lab_c, col_c, ls_c in [
        ('hard_coal_EUR_per_MWhe', 'Hard coal', '#2D2A28', '-'),
        ('lignite_G2_EUR_per_MWhe', 'Lignite', C['brown'], '--'),
        ('gas_CCGT_EUR_per_MWhe', 'Gas CCGT', C['power'], '-'),
        ('hydrogen_CCGT_EUR_per_MWhe', 'H$_2$ CCGT', C['sand'], '-'),
    ]:
        c.plot(pr.year, pr[col_k], color=col_c, ls=ls_c, lw=1.2, marker='o', ms=2.6, label=lab_c)
    c.set_xticks(YEARS)
    c.set_xticklabels(["'28", "'30", "'33", "'35"])
    c.set_ylim(60, 225)
    c.set_xlabel('Target year')
    c.set_ylabel('Dispatch cost (EUR MWh$_e^{-1}$)')
    c.legend(loc='upper left', fontsize=7.0, handlelength=1.2, labelspacing=0.2)
    grid(c)

    # --- d: Europe-30 JRC ENSPRESO Zero-ILUC Feedstock Stack (Low / Central / High, 2035) ---
    s35 = scope[(scope.scope == 'Europe30') & (scope.year == 2035)].set_index('scenario').loc[['Low', 'Central', 'High']]
    xd = np.arange(3)
    bot = np.zeros(3)
    for col_f, lab_f, c_f in [
        ('manure_TWh', 'Manure AD', C['manure']),
        ('agri_residues_TWh', 'Agri. res. AD', C['agri']),
        ('biowaste_sludge_TWh', 'Biowaste AD', C['biowaste']),
        ('woody_biosng_TWh', 'Woody Bio-SNG', C['woody']),
    ]:
        vv = s35[col_f].to_numpy()
        d.bar(xd, vv, bottom=bot, width=0.56, color=c_f, alpha=0.90, edgecolor='white', lw=0.4, label=lab_f)
        bot += vv
    for i_d in range(3):
        ad_v = float(s35['sustainable_ad_TWh'].iloc[i_d])
        d.text(i_d, bot[i_d] + 18, f'{bot[i_d]:.0f}\n({ad_v:.0f} AD)', fontsize=7.0, ha='center', va='bottom', linespacing=1.0)
    d.set_xticks(xd, ['Low', 'Central', 'High'])
    d.set_ylim(0, 1180)
    d.set_xlabel('JRC ENSPRESO scenario (2035)')
    d.set_ylabel('Deliverable supply (TWh yr$^{-1}$)')
    d.legend(loc='upper left', fontsize=7.0, handlelength=0.85, labelspacing=0.16)
    grid(d)

    # --- e: Harmonized Raw-Biogas vs Deliverable-Biomethane Scope Comparison (P0-1) ---
    k_raw = 0.9408
    k_sng = 0.96
    eu30_c35 = float(s35.loc['Central', 'sustainable_ad_TWh'])
    eu27_c35 = float(scope[(scope.scope == 'EU27') & (scope.scenario == 'Central') & (scope.year == 2035)]['sustainable_ad_TWh'].iloc[0])
    fl30_raw = float(s35.loc['Central', 'observed_fleet_fuel_2023_TWh'])
    all30_raw = float(s35.loc['Central', 'observed_all_biogases_2023_TWh'])
    sng30_deliv = float(s35.loc['Central', 'total_with_biosng_TWh'])
    woody30_deliv = sng30_deliv - eu30_c35
    sng30_raw = eu30_c35 / k_raw + woody30_deliv / k_sng
    # (label, deliverable_CH4_TWh, plant_gate_raw_TWh, color)
    bars_e = [
        ('Food waste\n(15 nations)', 7.30, 7.30 / k_raw, C['foodwaste']),
        ('Biogas fleet\n(2023, 30)', fl30_raw * k_raw, fl30_raw, C['fleet']),
        ('All biogas\n(2023, 30)', all30_raw * k_raw, all30_raw, C['blue']),
        ('EU-27 AD\n(2035)', eu27_c35, eu27_c35 / k_raw, C['teal']),
        ('Europe-30 AD\n(2035)', eu30_c35, eu30_c35 / k_raw, C['inject']),
        ('AD+Bio-SNG\n(2035)', sng30_deliv, sng30_raw, C['woody']),
    ]
    ye = np.arange(len(bars_e))
    deliv_vals = [x[1] for x in bars_e]
    raw_vals = [x[2] for x in bars_e]
    loss_vals = [r_v - d_v for d_v, r_v in zip(deliv_vals, raw_vals)]
    e.barh(ye, deliv_vals, height=0.60, color=[x[3] for x in bars_e], alpha=0.88, edgecolor='white', lw=0.35, zorder=2)
    e.barh(ye, loss_vals, left=deliv_vals, height=0.60, color=[x[3] for x in bars_e], alpha=0.28,
           edgecolor=[x[3] for x in bars_e], hatch='////', lw=0.45, zorder=2)
    for i_e, (_, dv, rv, vc) in enumerate(bars_e):
        lbl_e = f'{rv:.1f} ({dv:.1f})' if rv < 20 else f'{rv:.0f} ({dv:.0f})'
        e.text(rv + 10.0, i_e, lbl_e, fontsize=7.0, va='center', ha='left', weight='bold', color=vc, bbox=dict(facecolor='white', edgecolor='none', alpha=0.88, pad=0.25), zorder=5)
    e.axvline(349.0, color=MUTED, ls='--', lw=0.75, zorder=1)
    e.text(364.0, 0.05, 'REPowerEU\n35 bcm CH$_4$', fontsize=7.0, color=MUTED, va='top', ha='left')
    e.legend(handles=[
        Patch(facecolor=C['inject'], alpha=0.88, edgecolor='white', label='Deliverable CH$_4$'),
        Patch(facecolor=C['inject'], alpha=0.28, edgecolor=C['inject'], hatch='////', label='Upgrading loss (1\u2212K)'),
    ], loc='lower left', bbox_to_anchor=(-0.06, 1.01), ncol=2, fontsize=7.0, handlelength=0.85,
             columnspacing=0.65, handletextpad=0.32, frameon=False)
    e.set_yticks(ye, [x[0] for x in bars_e])
    e.invert_yaxis()
    e.set_xlim(0, 825)
    e.set_xlabel('Raw biogas (deliverable CH$_4$, TWh yr$^{-1}$)')
    grid(e, 'x')

    # --- f: Top-10 Countries 2035 Feedstock Breakdown ---
    r35 = res[(res.scenario == 'Central') & (res.year == 2035)].sort_values('sustainable_ad_TWh', ascending=False).head(10)
    yf = np.arange(len(r35))
    lf = np.zeros(len(r35))
    for col_f, c_f in [('manure_TWh', C['manure']), ('agri_residues_TWh', C['agri']), ('biowaste_sludge_TWh', C['biowaste'])]:
        vv = r35[col_f].to_numpy()
        f_ax.barh(yf, vv, left=lf, height=0.68, color=c_f, alpha=0.90, edgecolor='white', lw=0.3)
        lf += vv
    f_ax.set_yticks(yf, ['UK' if k == 'GB' else k for k in r35.country_code])
    f_ax.invert_yaxis()
    f_ax.set_xlim(0, float(lf.max()) * 1.15)
    f_ax.set_xlabel('2035 deliverable AD (TWh yr$^{-1}$)')
    grid(f_ax, 'x')

    # --- g: Europe-30 2035 Central Sustainable AD Choropleth ---
    r35_all = res[(res.scenario == 'Central') & (res.year == 2035)].set_index('country_code')
    vals_m = {('UK' if k == 'GB' else k): float(v) for k, v in r35_all['sustainable_ad_TWh'].to_dict().items()}
    sm = countrymap(g, vals_m, cmap=BLUE, vmin=0.0, vmax=max(vals_m.values()), extent='pan_europe', aspect=0.78, target_wh=78.0 / 47.0)
    cb_g = f.colorbar(sm, cax=ax(f, 8, 171, 64, 2.4), orientation='horizontal')
    cb_g.set_label('2035 Central deliverable AD (TWh yr$^{-1}$)', fontsize=7.0)
    cb_g.ax.tick_params(labelsize=7.0)

    # --- h: 2035 Central AD vs Observed 2023 Biogas Power Fleet (Harmonized Plant-Gate Raw Biogas!) ---
    top12 = r35_all.sort_values('sustainable_ad_TWh', ascending=False).head(12)
    xh = np.arange(len(top12))
    h.bar(xh - 0.19, top12['sustainable_ad_TWh'] / k_raw, width=0.36, color=C['inject'], alpha=0.88, label='2035 Central AD (raw)')
    h.bar(xh + 0.19, top12['fleet_fuel_TWh'], width=0.36, color=C['fleet'], alpha=0.88, label='2023 biogas fleet (raw)')
    h.set_xticks(xh, ['UK' if k == 'GB' else k for k in top12.index])
    h.set_ylabel('Raw biogas (TWh yr$^{-1}$)')
    h.set_xlabel('Top-12 Europe-30 countries')
    h.legend(loc='upper right', fontsize=7.0, handlelength=0.9)
    grid(h)

    finish(f, [a, b, c, d, e, f_ax, g, h], 'figED1_system_resources')


def ed2_weather_methane():
    pbw = read('portfolios_by_weather')
    cf = read('counterfactual_46zones')
    sv_bw = read57('slow_vre_reanalysis_by_weather')
    sv_sum = read57('slow_vre_reanalysis_summary').set_index('scenario')

    dc = pbw[pbw.tag == 'Central'].copy()
    f = fig(196)
    a = ax(f, 13.5, 6.5, 125.0, 27.5)
    b = ax(f, 13.5, 59.0, 73.5, 33.5)
    c = ax(f, 105.5, 59.0, 73.0, 33.5)
    d_ax = ax(f, 13.5, 106.5, 69.0, 33.5)
    e = ax(f, 105.5, 106.5, 73.0, 33.5)
    f_ax = ax(f, 13.5, 154.5, 73.5, 30.5)
    g_ax = ax(f, 105.5, 154.5, 73.0, 30.5)

    # --- a: 4-horizon x 36-weather ensemble matrix + docked horizon distribution strip ---
    mat = dc.pivot(index='year', columns='weather', values='D').loc[YEARS]
    im = a.pcolormesh(
        np.arange(37), np.arange(5), mat.to_numpy(),
        cmap=BLUE, vmin=0.05, vmax=0.52, edgecolors='white', linewidth=0.45
    )
    a.set_xlim(0, 36)
    a.set_ylim(4, 0)
    a.set_yticks([0.5, 1.5, 2.5, 3.5], [str(y) for y in YEARS])
    a.set_xticks(np.arange(0, 36, 2) + 0.5, [f'{w:02d}' for w in range(1, 37, 2)])
    a.set_ylabel('Target year')
    a.set_xlabel('Weather identifier (01–36; ▼ = 8-weather stratified subset)')
    a.tick_params(length=1.8, pad=1.8)
    for sp in ('top', 'right', 'left', 'bottom'):
        a.spines[sp].set_visible(False)
    strat_w = [3, 6, 9, 11, 20, 23, 28, 33]
    a.scatter([w - 0.5 for w in strat_w], [-0.14] * len(strat_w), marker='v', s=11,
              color=INK, lw=0, clip_on=False, zorder=5)
    cb = f.colorbar(im, cax=ax(f, 13.5, 43.5, 125.0, 2.0), orientation='horizontal')
    cb.set_label('Incremental fossil-fuel displacement D (MWh MWh$^{-1}$ raw biogas)', fontsize=7.0)
    cb.ax.tick_params(labelsize=7.0)

    a_sum = a.inset_axes([1.032, 0.0, 0.312, 1.0])
    a_sum.set_facecolor('#F8FAFC')
    for sp in ('top', 'right'):
        a_sum.spines[sp].set_visible(False)
    a_sum.spines['left'].set_color(GREY)
    a_sum.spines['left'].set_linewidth(0.5)
    a_sum.spines['bottom'].set_linewidth(0.5)
    a_sum.axhspan(0, 1, facecolor='#EEF3F8', alpha=0.55, zorder=0)
    a_sum.axhspan(2, 3, facecolor='#EEF3F8', alpha=0.55, zorder=0)
    a_sum.grid(axis='x', color=GRID, lw=0.45, zorder=0)
    for ri, y in enumerate(YEARS):
        vals_r = mat.loc[y].to_numpy()
        q25_r, q75_r = np.percentile(vals_r, [25, 75])
        mu_r = float(vals_r.mean())
        col_r = YC[y]
        a_sum.plot([vals_r.min(), vals_r.max()], [ri + 0.5, ri + 0.5], color=col_r, lw=0.95, zorder=2)
        a_sum.plot([vals_r.min(), vals_r.min()], [ri + 0.36, ri + 0.64], color=col_r, lw=0.75, zorder=2)
        a_sum.plot([vals_r.max(), vals_r.max()], [ri + 0.36, ri + 0.64], color=col_r, lw=0.75, zorder=2)
        a_sum.barh(ri + 0.5, q75_r - q25_r, left=q25_r, height=0.40, color=col_r, alpha=0.38,
                   edgecolor=col_r, lw=0.7, zorder=3)
        jit_r = ri + 0.5 + np.linspace(-0.14, 0.14, len(vals_r))
        a_sum.scatter(np.sort(vals_r), jit_r, s=5.0, color=col_r, alpha=0.50, lw=0, zorder=3)
        a_sum.plot([mu_r, mu_r], [ri + 0.25, ri + 0.75], color=INK, lw=1.25, zorder=4)
        a_sum.text(vals_r.max() + 0.018, ri + 0.5, f'{mu_r:.3f}', fontsize=7.0, weight='bold',
                   va='center', ha='left', color=INK, zorder=5)
    a_sum.set_ylim(4, 0)
    a_sum.set_xlim(0.04, 0.67)
    a_sum.set_yticks([])
    a_sum.set_xticks([0.1, 0.3, 0.5])
    a_sum.tick_params(labelsize=7.0, length=1.8, pad=1.6)
    a_sum.set_xlabel('36w mean & span', fontsize=7.0)

    # --- b: Supply-chain methane-loss sensitivity (1.0%, 2.5%, 4.2%, GWP100) ---
    b.axhspan(-0.072, 0.0, facecolor='#FBEAE7', alpha=0.42, zorder=0)
    b.axhline(0, color=INK, lw=0.75, zorder=2)
    xf_b = np.linspace(2028.0, 2035.0, 140)
    leak_specs = [
        (0.010, '-', 'o', C['teal'], '1.0% loss'),
        (0.025, '--', 's', C['blue'], '2.5% loss'),
        (0.042, '-.', '^', C['power'], '4.2% loss'),
    ]
    for leak, ls, mk, col, lab_l in leak_specs:
        col_k = f'net_{leak}'
        dc[col_k] = dc['avoided_GWP100'] - leak * RHO * GWP100_BIO
        grp_b = dc.groupby('year')[col_k]
        mu_y = grp_b.mean().loc[YEARS].to_numpy()
        lo_y = grp_b.min().loc[YEARS].to_numpy()
        hi_y = grp_b.max().loc[YEARS].to_numpy()
        q25_y = grp_b.quantile(0.25).loc[YEARS].to_numpy()
        q75_y = grp_b.quantile(0.75).loc[YEARS].to_numpy()
        b.fill_between(xf_b, PchipInterpolator(YEARS, lo_y)(xf_b), PchipInterpolator(YEARS, hi_y)(xf_b),
                       color=col, alpha=0.10, lw=0, zorder=1)
        b.fill_between(xf_b, PchipInterpolator(YEARS, q25_y)(xf_b), PchipInterpolator(YEARS, q75_y)(xf_b),
                       color=col, alpha=0.24, lw=0, zorder=2)
        b.plot(xf_b, PchipInterpolator(YEARS, mu_y)(xf_b), color=col, ls=ls, lw=1.35, label=lab_l, zorder=4)
        b.scatter(YEARS, mu_y, marker=mk, s=16, facecolor=col, edgecolor='white', lw=0.45, zorder=5)
        neg35 = int((dc[(dc.year == 2035)][col_k] < 0).sum())
        b.text(2035.22, mu_y[-1], f'{neg35}/36', fontsize=7.0, va='center', ha='left', color=col, weight='bold')

    for x_zc, col_zc, ty_zc, va_zc in [(2029.76, C['power'], -0.025, 'top'), (2033.10, C['blue'], 0.009, 'bottom')]:
        b.scatter([x_zc], [0.0], s=22, facecolor='white', edgecolor=col_zc, lw=1.15, zorder=6)
        b.plot([x_zc, x_zc], [0.0, ty_zc * 0.80], color=col_zc, ls=':', lw=0.75, zorder=3)
        b.text(x_zc, ty_zc, f'~{int(round(x_zc))}', fontsize=7.0, ha='center', va=va_zc, color=col_zc, weight='bold',
               bbox=dict(boxstyle='round,pad=0.08', facecolor='white', edgecolor='none', alpha=0.86))
    b.text(2028.05, -0.064, 'Net warming (< 0)', fontsize=7.0, color=C['power'], va='bottom', ha='left')
    b.set_xlim(2027.7, 2036.55)
    b.set_ylim(-0.070, 0.132)
    b.set_yticks([-0.05, 0.00, 0.05, 0.10])
    b.set_ylabel('Net abatement\n(t CO$_2$e MWh$^{-1}$ raw)')
    yearaxis(b, short=True)
    b.legend(ncol=3, fontsize=7.0, columnspacing=0.65, handlelength=1.25, loc='upper right')
    grid(b)

    # --- c: Warming-horizon comparison (GWP100 vs GWP20 at 2.5% methane loss) ---
    c.axhspan(-0.134, 0.0, facecolor='#FBEAE7', alpha=0.42, zorder=0)
    c.axhline(0, color=INK, lw=0.75, zorder=2)
    xc_idx = np.arange(4, dtype=float)
    m100 = [float(dc[dc.year == y]['net_site_GWP100_25'].mean()) for y in YEARS]
    m20 = [float(dc[dc.year == y]['net_site_GWP20_25'].mean()) for y in YEARS]
    xf_c = np.linspace(0.0, 3.0, 120)
    c.fill_between(xf_c, PchipInterpolator(xc_idx, m20)(xf_c), PchipInterpolator(xc_idx, m100)(xf_c),
                    color='#E8C5BE', alpha=0.26, lw=0, zorder=1)
    c.plot(xf_c, PchipInterpolator(xc_idx, m100)(xf_c), color=C['blue'], lw=1.2, ls='-', zorder=3)
    c.plot(xf_c, PchipInterpolator(xc_idx, m20)(xf_c), color=C['power'], lw=1.2, ls='--', zorder=3)
    for i_c, y in enumerate(YEARS):
        sub_c = dc[dc.year == y]
        for dx_c, key_c, col_c in [(-0.15, 'net_site_GWP100_25', C['blue']), (0.15, 'net_site_GWP20_25', C['power'])]:
            arr_c = sub_c[key_c].to_numpy()
            pos_c = i_c + dx_c
            c.boxplot([arr_c], positions=[pos_c], widths=0.22, patch_artist=True, showfliers=False,
                      boxprops={'facecolor': col_c, 'alpha': 0.34, 'edgecolor': col_c, 'lw': 0.7},
                      medianprops={'color': INK, 'lw': 1.05}, whiskerprops={'color': col_c, 'lw': 0.65},
                      capprops={'color': col_c, 'lw': 0.65}, zorder=4)
            c.scatter(pos_c + np.linspace(-0.055, 0.055, len(arr_c)), np.sort(arr_c),
                      s=5.5, color=col_c, alpha=0.62, lw=0, zorder=5)
    c.annotate('', xy=(3.0, m20[-1]), xytext=(3.0, m100[-1]),
               arrowprops=dict(arrowstyle='<->', lw=0.8, color=MUTED), zorder=6)
    c.text(2.90, 0.5 * (m100[-1] + m20[-1]), f'{m20[-1] - m100[-1]:.2f}', fontsize=7.0,
           ha='right', va='center', color=MUTED, weight='bold',
           bbox=dict(boxstyle='round,pad=0.10', facecolor='white', edgecolor='none', alpha=0.80))
    c.text(0.15, -0.042, '16/36 < 0', fontsize=7.0, ha='center', va='top', color=C['power'], weight='bold')
    c.text(0.04, -0.126, '36/36 < 0 from 2030 (GWP$_{20}$)', fontsize=7.0, ha='left', va='bottom', color=C['power'])
    c.set_xticks(xc_idx, ["'28", "'30", "'33", "'35"])
    c.set_xlim(-0.46, 3.44)
    c.set_ylim(-0.134, 0.108)
    c.set_xlabel('Target year')
    c.set_ylabel('Net abatement\n(t CO$_2$e MWh$^{-1}$ raw)')
    c.legend(handles=[
        Patch(facecolor=C['blue'], alpha=0.55, edgecolor=C['blue'], label='GWP$_{100}$ (27.0)'),
        Patch(facecolor=C['power'], alpha=0.55, edgecolor=C['power'], label='GWP$_{20}$ (79.7)'),
    ], fontsize=7.0, ncol=2, loc='upper right', handlelength=0.95, columnspacing=0.7)
    grid(c)

    # --- d: Pooled vs within-horizon curtailment-displacement phase plane (n = 144) ---
    z = dc.merge(cf[['year', 'weather', 'curtail_rate']], on=['year', 'weather'])
    r_pool = float(np.corrcoef(z.curtail_rate, z.D)[0, 1])
    zm = z.assign(cd=z.curtail_rate - z.groupby('year').curtail_rate.transform('mean'),
                  dd=z.D - z.groupby('year').D.transform('mean'))
    r_in = float(np.corrcoef(zm.cd, zm.dd)[0, 1])
    k_fit = np.polyfit(z.curtail_rate * 100.0, z.D, 1)
    xx_f = np.linspace(float(z.curtail_rate.min() * 100) - 0.15, float(z.curtail_rate.max() * 100) + 0.15, 60)
    d_ax.plot(xx_f, np.polyval(k_fit, xx_f), color=INK, lw=0.95, ls='--', zorder=2)

    lbl_off_d = {2028: (0.52, 0.026, 'left'), 2030: (0.92, 0.042, 'left'),
                 2033: (1.58, 0.045, 'left'), 2035: (-1.38, -0.022, 'right')}
    for y in YEARS:
        gy = z[z.year == y]
        xv_d = gy.curtail_rate.to_numpy() * 100.0
        yv_d = gy.D.to_numpy()
        col_d = YC_WARM[y]
        cov_d = np.cov(xv_d, yv_d)
        vals_e, vecs_e = np.linalg.eigh(cov_d)
        ord_e = vals_e.argsort()[::-1]
        vals_e, vecs_e = vals_e[ord_e], vecs_e[:, ord_e]
        ang_d = float(np.degrees(np.arctan2(*vecs_e[:, 0][::-1])))
        w_e, h_e = 2.0 * 1.65 * np.sqrt(np.maximum(vals_e, 1e-9))
        d_ax.add_patch(Ellipse((xv_d.mean(), yv_d.mean()), w_e, h_e, angle=ang_d,
                               facecolor=col_d, alpha=0.13, edgecolor=col_d, lw=0.7, ls=':', zorder=1))
        d_ax.scatter(xv_d, yv_d, s=11, color=col_d, edgecolor='white', lw=0.25, alpha=0.86, zorder=3)
        kw_y = np.polyfit(xv_d, yv_d, 1)
        xs_y = np.array([xv_d.min(), xv_d.max()])
        d_ax.plot(xs_y, np.polyval(kw_y, xs_y), color=col_d, lw=1.3, zorder=4)
        d_ax.scatter([xv_d.mean()], [yv_d.mean()], marker='D', s=24, facecolor=col_d, edgecolor=INK, lw=0.65, zorder=5)
        dx_l, dy_l, ha_l = lbl_off_d[y]
        d_ax.text(xv_d.mean() + dx_l, yv_d.mean() + dy_l, str(y), fontsize=7.0, weight='bold',
                  color=col_d, ha=ha_l, va='center')

    d_ax.text(0.04, 0.06, f'Pooled r = {r_pool:.2f}\nWithin-yr r = {r_in:.2f}', transform=d_ax.transAxes,
              ha='left', va='bottom', fontsize=7.0, color=INK,
              bbox=dict(boxstyle='round,pad=0.24', facecolor='#F8FAFC', edgecolor=GRID, lw=0.6))
    d_ax.set_xlim(1.55, 9.85)
    d_ax.set_ylim(0.035, 0.545)
    d_ax.set_xlabel('Counterfactual VRE curtailment (%)')
    d_ax.set_ylabel('Displacement D\n(MWh MWh$^{-1}$ raw)')
    grid(d_ax)

    # --- e: Zero-crossing horizon shift & 36-weather ensemble across 7 variants (zero lollipops) ---
    def _cross_vec(ys_v):
        if ys_v[0] <= 0:
            return 2027.4
        if ys_v[-1] > 0:
            return 2036.6
        for idx_y in range(3):
            if ys_v[idx_y] > 0 >= ys_v[idx_y + 1]:
                return YEARS[idx_y] + ys_v[idx_y] / (ys_v[idx_y] - ys_v[idx_y + 1]) * (YEARS[idx_y + 1] - YEARS[idx_y])
        return 2036.6

    def _variant_stats(df_sub, col_v, off_v):
        piv_v = df_sub.pivot(index='weather', columns='year', values=col_v).loc[:, YEARS] + off_v
        w_c = np.array([_cross_vec(piv_v.loc[w].to_numpy()) for w in piv_v.index])
        m_c = _cross_vec(piv_v.mean(axis=0).to_numpy())
        return m_c, w_c

    heat_c = 0.488 * 0.243023076 / 0.90
    base_yr, _ = _variant_stats(dc, 'avoided_GWP100', -0.025 * RHO * GWP100_BIO)
    spec_e = [
        ('GWP$_{20}$ (2.5%)', dc, 'avoided_GWP20', -0.025 * RHO * GWP20_BIO),
        ('4.2% CH$_4$ loss', dc, 'avoided_GWP100', -0.042 * RHO * GWP100_BIO),
        ('AD + Bio-SNG', pbw[pbw.tag == 'AllBioSNG'], 'avoided_GWP100', -0.025 * RHO * GWP100_BIO),
        ('Biogas fleet', pbw[pbw.tag == 'Fleet'], 'avoided_GWP100', -0.025 * RHO * GWP100_BIO),
        ('Food waste (7.8)', pbw[pbw.tag == 'Legacy15_FoodWaste'], 'avoided_GWP100', -0.025 * RHO * GWP100_BIO),
        ('Heat h = 25%', dc, 'avoided_GWP100', 0.25 * heat_c - 0.025 * RHO * GWP100_BIO),
        ('1.0% CH$_4$ loss', dc, 'avoided_GWP100', -0.010 * RHO * GWP100_BIO),
    ]
    e.axvspan(2026.8, base_yr, facecolor='#FBEAE7', alpha=0.28, zorder=0)
    e.axvspan(base_yr, 2036.85, facecolor='#E6F4F1', alpha=0.25, zorder=0)
    e.axvspan(2036.85, 2039.25, facecolor='#F8FAFC', alpha=0.95, zorder=0)
    e.axvline(base_yr, color=INK, lw=0.95, zorder=4)
    e.axvline(2036.85, color=GRID, lw=0.6, zorder=2)
    for i_e, (vlab, df_sub, col_v, off_v) in enumerate(spec_e):
        m_c, w_c = _variant_stats(df_sub, col_v, off_v)
        col_cs = C['power'] if m_c < base_yr - 0.05 else C['teal']
        lo_b, hi_b = sorted([base_yr, m_c])
        e.barh(i_e, hi_b - lo_b, left=lo_b, height=0.56, facecolor=col_cs, alpha=0.26,
               edgecolor=col_cs, lw=0.65, zorder=2)
        q25_e, q75_e = np.percentile(w_c, [25, 75])
        if w_c.max() - w_c.min() > 0.05:
            e.plot([w_c.min(), w_c.max()], [i_e, i_e], color=col_cs, lw=0.85, zorder=3)
            e.barh(i_e, max(q75_e - q25_e, 0.16), left=q25_e, height=0.24, color=col_cs, alpha=0.92, zorder=4)
        else:
            e.barh(i_e, 0.22, left=m_c - 0.11, height=0.38, color=col_cs, alpha=0.95, zorder=4)
        txt_v = '<2028' if m_c <= 2027.5 else ('>2035' if m_c >= 2036.4 else f'~{int(round(m_c))}')
        e.text(2039.02, i_e, txt_v, fontsize=7.0, va='center', ha='right', color=col_cs, weight='bold', zorder=5)

    e.set_yticks(range(len(spec_e)), [x[0] for x in spec_e])
    e.invert_yaxis()
    e.set_xlim(2027.0, 2039.25)
    e.set_xticks([2028, 2030, 2033.1, 2035, 2036.6], ['2028', '2030', '~33', '2035', '>35'])
    e.set_xlabel(f'Interpolated zero-crossing (spine: Central ~{int(round(base_yr))})')
    grid(e, 'x')

    # --- f & g: Paired 8-weather slower renewable buildout (50% VRE growth) & 2028 baseline ---
    sc_ord = [
        ('2028_NationalTrends', '2028\nNat. Trends', C['blue']),
        ('2035_NationalTrends', '2035\nNat. Trends', C['power']),
        ('2035_half_VRE_growth', '2035\nHalf VRE', C['sand']),
    ]
    x_sv = np.arange(len(sc_ord))
    rng_sv = np.random.default_rng(21)
    for i_sv, (sk, slab, scol) in enumerate(sc_ord):
        sub_sv = sv_bw[sv_bw.scenario == sk]
        jit_sv = rng_sv.uniform(-0.14, 0.14, len(sub_sv))
        m_d = float(sv_sum.loc[sk, 'D'])
        m_gap = float(sv_sum.loc[sk, 'gap'])
        f_ax.bar(i_sv, m_d, width=0.52, color=scol, alpha=0.80, edgecolor=scol, lw=0.6, zorder=2)
        f_ax.scatter(i_sv + jit_sv, sub_sv['D'].to_numpy(), s=13, facecolor='white', edgecolor=INK, lw=0.55, zorder=4)
        f_ax.text(i_sv, float(sub_sv['D'].max()) + 0.018, f'{m_d:.3f}', fontsize=7.0, weight='bold',
                  color=scol, ha='center', va='bottom', zorder=5)

        col_g = C['inject'] if sk == '2035_NationalTrends' else scol
        g_ax.bar(i_sv, m_gap, width=0.52, color=col_g, alpha=0.80, edgecolor=col_g, lw=0.6, zorder=2)
        g_ax.scatter(i_sv + jit_sv, sub_sv['gap'].to_numpy(), s=13, facecolor='white', edgecolor=INK, lw=0.55, zorder=4)
        g_ax.text(i_sv, float(sub_sv['gap'].max()) + 0.008, f'+{m_gap:.3f}', fontsize=7.0, weight='bold',
                  color=col_g, ha='center', va='bottom', zorder=5)

    f_ax.set_xticks(x_sv, [x[1] for x in sc_ord])
    f_ax.set_ylim(0.0, 0.58)
    f_ax.set_yticks([0.0, 0.2, 0.4])
    f_ax.set_ylabel('Fossil displacement $D$\n(MWh MWh$^{-1}$ raw)')
    f_ax.text(0.97, 0.94, 'Paired n = 8 weather years', transform=f_ax.transAxes,
              fontsize=7.0, color=MUTED, ha='right', va='top')
    grid(f_ax)

    g_ax.set_xticks(x_sv, [x[1] for x in sc_ord])
    g_ax.set_ylim(0.0, 0.245)
    g_ax.set_yticks([0.0, 0.08, 0.16, 0.24])
    g_ax.set_ylabel('Grid minus power\n(t CO$_2$e MWh$^{-1}$ raw)')
    g_ax.text(0.03, 0.94, 'Pipeline leads in 8/8 yr', transform=g_ax.transAxes,
              fontsize=7.0, color='#125C55', weight='bold', ha='left', va='top')
    grid(g_ax)

    finish(f, [a, b, c, d_ax, e, f_ax, g_ax], 'figED2_weather_methane')


def ed3_flexible_reserve():
    d = read('reserve')
    v = read('reserve_diverted')
    ps = read('portfolio_trajectory_summary')
    pbw = read('portfolios_by_weather')
    flx = read('flex_chp_by_weather')
    u_inj = ps[ps.tag == 'Central'].set_index('year')['net_grid_GWP100_mean']
    f = fig(188)
    a = ax(f, 15, 9, 86, 46)
    b = ax(f, 116, 9, 62, 46)
    c = ax(f, 15, 72, 82, 45)
    d_ax = ax(f, 107, 72, 71, 45)
    e = ax(f, 15, 134, 73, 42)
    f_p = ax(f, 104, 134, 74, 42)

    d['dEENS_GWh'] = d.dEENS / 1000.0
    for i, y in enumerate(YEARS):
        sub_a = d[d.year == y].sort_values('dEENS_GWh')
        vals_a = sub_a.dEENS_GWh.to_numpy()
        pos_mask = vals_a > 1e-4
        col_y = YC_WARM[y]
        jit_x = i - 0.18 + np.linspace(-0.10, 0.10, len(vals_a))
        a.scatter(jit_x[~pos_mask], vals_a[~pos_mask], s=9, facecolors='white', edgecolors=GREY, lw=0.45, zorder=2)
        a.scatter(jit_x[pos_mask], vals_a[pos_mask], s=10, color=col_y, edgecolor='white', lw=0.25, alpha=0.86, zorder=3)
        kde_a = gaussian_kde(vals_a[pos_mask], bw_method=0.42)
        gy_a = np.linspace(0.0, vals_a.max() + 1.2, 120)
        dens_a = kde_a(gy_a)
        dens_a = dens_a / dens_a.max() * 0.34
        a.fill_betweenx(gy_a, i + 0.04, i + 0.04 + dens_a, color=col_y, alpha=0.46, lw=0, zorder=2)
        a.plot([i + 0.04, i + 0.04], [0.0, gy_a.max()], color=col_y, lw=0.65, zorder=3)
        q25, q75 = np.percentile(vals_a, [25, 75])
        a.plot([i + 0.04, i + 0.04], [q25, q75], color=INK, lw=2.0, zorder=4)
        mu_a = vals_a.mean()
        a.plot([i + 0.04, i + 0.36], [mu_a, mu_a], color=INK, lw=1.1, zorder=5)
        a.text(i + 0.22, mu_a + 1.1, f'{mu_a:.2f}', fontsize=7.0, ha='center', va='bottom', weight='bold', color=INK)
    a.text(0.02, 0.96, '24-zone peaking reserve (6.2–7.3 TWh) · shortfall yrs: 28, 28, 28, 23 / 36', transform=a.transAxes,
           fontsize=7.0, ha='left', va='top', color=MUTED)
    a.set_xticks(range(4), [str(y) for y in YEARS])
    a.set_xlim(-0.48, 3.55)
    a.set_ylim(-1.2, 31.5)
    a.set_xlabel('Target year')
    a.set_ylabel('Unserved energy avoided\n(GWh yr$^{-1}$)')
    grid(a)

    for i, y in enumerate(YEARS):
        t = d[(d.year == y) & (d.EENS_R0 > 1.0)]
        vals_b = 100.0 * t.dEENS.to_numpy() / t.EENS_R0.to_numpy()
        col_y = YC_WARM[y]
        b.boxplot([vals_b], positions=[i], widths=0.42, patch_artist=True, showfliers=False,
                  boxprops={'facecolor': col_y, 'alpha': 0.26, 'edgecolor': col_y, 'lw': 0.65},
                  medianprops={'color': col_y, 'lw': 0.9, 'ls': ':'}, whiskerprops={'color': col_y, 'lw': 0.6},
                  capprops={'color': col_y, 'lw': 0.6}, zorder=2)
        xs_b = np.full(len(vals_b), float(i))
        srt = np.argsort(np.log10(vals_b))
        bins = np.round(np.log10(vals_b[srt]) / 0.055)
        for bk in np.unique(bins):
            idx = srt[bins == bk]
            nb = len(idx)
            xs_b[idx] = i + (np.arange(nb) - (nb - 1) / 2.0) * 0.075
        b.scatter(xs_b, vals_b, s=10, color=col_y, edgecolor='white', lw=0.25, zorder=3)
        tot_r = 100.0 * t.dEENS.sum() / t.EENS_R0.sum()
        b.plot([i - 0.26, i + 0.26], [tot_r, tot_r], color=INK, lw=1.2, zorder=4)
        b.text(i, vals_b.max() * 1.12, f'{tot_r:.1f}%', fontsize=7.0, ha='center', va='bottom', weight='bold')
    b.set_yscale('log')
    b.set_ylim(0.72, 31.0)
    b.set_yticks([1, 2, 5, 10, 20], ['1%', '2%', '5%', '10%', '20%'])
    b.minorticks_off()
    b.set_xticks(range(4), [str(y) for y in YEARS])
    b.set_xlim(-0.55, 3.55)
    b.set_xlabel('Target year')
    b.set_ylabel('System shortfall avoided (%)')
    grid(b)

    xc = np.arange(4)
    f_means, f_ci, a_means, a_ci = [], [], [], []
    for y in YEARS:
        gy_c = d[d.year == y]
        fv = gy_c.fuel_saving.to_numpy() / 1e6
        av = gy_c.dEENS.to_numpy() * 12240.0 / 1e6
        f_means.append(fv.mean()); f_ci.append(1.96 * fv.std(ddof=1) / np.sqrt(len(fv)))
        a_means.append(av.mean()); a_ci.append(1.96 * av.std(ddof=1) / np.sqrt(len(av)))
    c.bar(xc - 0.19, f_means, width=0.34, color=C['sand'], alpha=0.86, label='Fuel-saving value', zorder=3)
    c.bar(xc + 0.19, a_means, width=0.34, color=C['reserve'], alpha=0.86, label='Adequacy scarcity value', zorder=3)
    c.errorbar(xc - 0.19, f_means, yerr=f_ci, fmt='none', ecolor=INK, elinewidth=0.65, capsize=1.6, zorder=4)
    c.errorbar(xc + 0.19, a_means, yerr=a_ci, fmt='none', ecolor=INK, elinewidth=0.65, capsize=1.6, zorder=4)
    for i_c in range(4):
        rat = a_means[i_c] / f_means[i_c]
        top_c = max(f_means[i_c] + f_ci[i_c], a_means[i_c] + a_ci[i_c])
        c.text(i_c, top_c + 2.5, f'{rat:.2f}×', ha='center', va='bottom', fontsize=7.0,
               weight='bold', color=C['reserve'] if rat >= 1.0 else MUTED)
    c.set_xticks(xc, [str(y) for y in YEARS])
    c.set_xlim(-0.55, 3.55)
    c.set_ylim(0, 102)
    c.set_xlabel('Target year')
    c.set_ylabel('Annual value (M EUR yr$^{-1}$)')
    c.legend(loc='lower left', bbox_to_anchor=(0.0, 1.01), ncol=2, fontsize=7.0, handlelength=0.9, columnspacing=0.8)
    grid(c)

    d_ax.set_xlim(0, 10.4)
    d_ax.set_ylim(-0.48, 3.22)
    d_ax.axis('off')
    ribbon(d_ax, 2.32, [0.2, 2.8, 5.2, 7.4], [0.75, 0.75, 0.75, 0.75], C['power'], H=1.02, alpha=0.86, z=2)
    ribbon(d_ax, 1.15, [0.2, 2.6, 4.4, 7.4], [0.25, 0.25, 0.2453, 0.2453], C['teal'], H=1.02, alpha=0.82, z=2)
    ribbon(d_ax, 1.52, [2.6, 4.6, 7.4], [0.025, 0.035, 0.035], C['sand'], H=1.02, alpha=0.95, z=3)
    d_ax.text(0.2, 2.96, '100% biomethane budget', fontsize=7.0, weight='bold', va='bottom', ha='left')
    d_ax.text(3.8, 2.32, '75.0% continuous baseload\n(0.30 MWh$_e$)', fontsize=7.0, color='white', weight='bold', va='center', ha='center', linespacing=1.05, zorder=4)
    d_ax.text(7.55, 2.32, '75.0%\nbaseload', fontsize=7.0, color=C['power'], weight='bold', va='center', ha='left', linespacing=1.04)
    d_ax.text(7.55, 1.56, '0.47% called\npeaking', fontsize=7.0, color=C['sand'], weight='bold', va='center', ha='left', linespacing=1.04)
    d_ax.text(7.55, 0.98, '24.53%\nuncalled', fontsize=7.0, color=C['teal'], weight='bold', va='center', ha='left', linespacing=1.04)

    ins_d = d_ax.inset_axes([0.06, -0.05, 0.58, 0.31])
    ins_d.set_facecolor('#FAFBFD')
    for sp_s in ('top', 'right'):
        ins_d.spines[sp_s].set_visible(False)
    ins_d.spines['left'].set_linewidth(0.45)
    ins_d.spines['bottom'].set_linewidth(0.45)
    called_pct = [((d[d.year == y].B - d[d.year == y].diverted) / d[d.year == y].B * 100.0 - 75.0).to_numpy() for y in YEARS]
    ins_d.boxplot(called_pct, positions=range(4), widths=0.45, patch_artist=True, showfliers=False,
                  boxprops={'facecolor': C['sand'], 'alpha': 0.45, 'edgecolor': C['sand'], 'lw': 0.6},
                  medianprops={'color': INK, 'lw': 0.9})
    ins_d.set_xticks(range(4), ["'28", "'30", "'33", "'35"])
    ins_d.set_ylim(0.22, 0.82)
    ins_d.set_yticks([0.3, 0.5, 0.7])
    ins_d.tick_params(labelsize=7.0, length=1.6, pad=1.2)
    ins_d.text(0.98, 0.92, 'Called peaking (% of gas)', transform=ins_d.transAxes, fontsize=7.0, ha='right', va='top', color=MUTED)

    e.axhline(0, color=INK, lw=0.6, zorder=1)
    e.plot(range(4), [u_inj.loc[y] for y in YEARS], color=C['inject'], ls='--', lw=0.95, marker='s', ms=3.0,
           label='100% direct gas-grid injection benchmark', zorder=3)
    for i_e, y in enumerate(YEARS):
        sub_v = v[v.year == y]
        vp = sub_v['net_GWP100_leak0.025'].to_numpy()
        vg = sub_v['net_with_diverted'].to_numpy()
        for dx_e, arr_e, col_e in [(-0.17, vp, C['power']), (0.17, vg, C['teal'])]:
            px_e = i_e + dx_e
            e.boxplot([arr_e], positions=[px_e], widths=0.24, patch_artist=True, showfliers=False,
                      boxprops={'facecolor': col_e, 'alpha': 0.32, 'edgecolor': col_e, 'lw': 0.7},
                      medianprops={'color': INK, 'lw': 1.0}, whiskerprops={'color': col_e, 'lw': 0.65},
                      capprops={'color': col_e, 'lw': 0.65}, zorder=3)
            e.scatter(px_e + np.linspace(-0.06, 0.06, len(arr_e)), arr_e, s=7, color=col_e, alpha=0.68, lw=0, zorder=4)
        gain_e = vg.mean() - vp.mean()
        e.annotate('', xy=(i_e + 0.02, vg.mean()), xytext=(i_e + 0.02, vp.mean()),
                   arrowprops=dict(arrowstyle='->', lw=0.8, color=C['teal']), zorder=5)
        e.text(i_e + 0.04, (vg.mean() + vp.mean()) / 2.0, f'+{gain_e:.3f}', fontsize=7.0, va='center', ha='left', color='#0E5A4D', weight='bold')
    e.set_xticks(range(4), ["'28", "'30", "'33", "'35"])
    e.set_xlim(-0.52, 3.55)
    e.set_ylim(-0.032, 0.232)
    e.set_xlabel('Target year')
    e.set_ylabel('Net abatement\n(t CO$_2$e MWh$^{-1}$)')
    e.legend(handles=[
        Patch(facecolor=C['power'], alpha=0.55, edgecolor=C['power'], label='Uncalled idle'),
        Patch(facecolor=C['teal'], alpha=0.55, edgecolor=C['teal'], label='Uncalled to grid'),
        plt.Line2D([0], [0], color=C['inject'], ls='--', marker='s', ms=2.8, label='100% gas grid'),
    ], loc='upper right', bbox_to_anchor=(0.99, 0.78), fontsize=7.0, handlelength=0.95, labelspacing=0.14,
             frameon=True, facecolor='white', edgecolor='none', framealpha=0.88)
    grid(e)

    # --- f: 46-zone 2035 Price-Responsive Flexible Biogas CHP vs Baseload & Gas Grid (P1-1) ---
    rep_w = [3, 6, 9, 11, 20, 23, 28, 33]
    flx35 = flx[flx.year == 2035]
    tiers_f = [
        ('1×\nbase', None),
        ('2×\n24 h', '2x_24h'),
        ('3×\n48 h', '3x_48h'),
        ('4×\n168 h', '4x_168h'),
    ]
    xf = np.arange(len(tiers_f))
    bw_f = 0.34
    rng_f = np.random.default_rng(56)
    f_p.axhline(0.0, color=INK, lw=0.6, zorder=1)
    grid35_ref = float(u_inj.loc[2035])
    f_p.axhline(grid35_ref, color=C['inject'], ls='--', lw=0.95, zorder=2)
    f_p.text(0.02, grid35_ref + 0.006, f'Gas grid: +{grid35_ref:.3f}', fontsize=7.0, color=C['inject'], weight='bold', va='bottom', ha='left')
    for idx_t, (tlab, suf) in enumerate(tiers_f):
        for dx_f, port_k, col_f, lab_f in [
            (-0.18, 'Fleet', C['fleet'], 'Fleet (162 TWh)'),
            (0.18, 'Central', C['power'], 'Central (475 TWh)'),
        ]:
            if suf is None:
                arr = pbw[(pbw.tag == port_k) & (pbw.year == 2035) & (pbw.weather.isin(rep_w))]['net_site_GWP100_25'].to_numpy()
            else:
                arr = flx35[flx35.tag == f'{port_k}_Flex_{suf}']['net_site_GWP100_25'].to_numpy()
            mu_v = float(arr.mean())
            px_f = idx_t + dx_f
            f_p.bar(px_f, mu_v, width=bw_f, color=col_f, alpha=0.58, edgecolor=col_f, lw=0.7,
                    label=lab_f if idx_t == 0 else None, zorder=3)
            f_p.plot([px_f, px_f], [arr.min(), arr.max()], color=INK, lw=0.65, zorder=4)
            f_p.scatter(px_f + rng_f.uniform(-0.07, 0.07, len(arr)), arr, s=7.0, color=col_f,
                        edgecolor='white', lw=0.25, alpha=0.88, zorder=5)
            va_t = 'bottom' if mu_v >= 0 else 'top'
            y_t = arr.max() + 0.006 if mu_v >= 0 else arr.min() - 0.006
            px_t = px_f + (-0.06 if (idx_t == 0 and dx_f < 0) else 0.06 if (idx_t == 0 and dx_f > 0) else 0.0)
            f_p.text(px_t, y_t, f'{mu_v:+.3f}'.replace('-', '\u2212'), fontsize=7.0, ha='center', va=va_t,
                     color=col_f, weight='bold' if idx_t in (0, 2) else 'normal', zorder=6)
    f_p.set_xticks(xf, [x[0] for x in tiers_f])
    f_p.set_xlim(-0.58, 3.55)
    f_p.set_ylim(-0.056, 0.232)
    f_p.set_xlabel('2035 flexible power, h = 0 (46 zones, 8 yr)')
    f_p.set_ylabel('Net abatement\n(t CO$_2$e MWh$^{-1}$)')
    f_p.legend(loc='upper right', bbox_to_anchor=(0.99, 0.78), fontsize=7.0, handlelength=0.95, labelspacing=0.14,
               frameon=True, facecolor='white', edgecolor='none', framealpha=0.88)
    grid(f_p)

    finish(f, [a, b, c, d_ax, e, f_p], 'figED3_flexible_reserve')


def ed4_temporal_prices():
    d = read('month_hour_46zones')
    cf = read('counterfactual_46zones')
    pdc = read('nodal_pdc_summary').set_index('year')
    pr = read('eraa_dispatch_costs').set_index('year')

    f = fig(176)
    curt_cmap = colors.LinearSegmentedColormap.from_list(
        'curt_ocean_v19', ['#F7FBF9', '#D3EEE4', '#76C8B2', '#2B8CBE', '#084081']
    )
    vmax = float(d.curtail_GW.max())
    norm_c = colors.PowerNorm(gamma=0.65, vmin=0.0, vmax=vmax)
    x_cols = [12.5, 55.2, 97.9, 140.6]
    hm_axes = []
    xg = np.linspace(0.0, 23.0, 24 * 6)
    yg = np.linspace(0.0, 11.0, 12 * 6)
    hrs = np.arange(24, dtype=float)

    for i, y in enumerate(YEARS):
        a_hm = ax(f, x_cols[i], 28.0, 37.8, 41.5)
        hm_axes.append(a_hm)
        m = d[d.year == y].pivot(index='month', columns='hour', values='curtail_GW')
        z_up = np.clip(zoom(m.to_numpy(dtype=float), 6, order=1), 0.0, vmax)
        a_hm.pcolormesh(xg, yg, z_up, cmap=curt_cmap, norm=norm_c, shading='gouraud', rasterized=True)
        cs_lv = [lv for lv in (22.0, 45.0, 72.0, 100.0) if z_up.max() > lv + 4.0]
        mid_col = z_up[:, z_up.shape[1] // 2]
        for lv in cs_lv:
            c_lv = '#164A6B' if lv < 55 else 'white'
            cs1 = a_hm.contour(xg, yg, z_up, levels=[lv], colors=[c_lv], linewidths=0.55, alpha=0.88)
            abv = np.where(mid_col >= lv)[0]
            if len(abv) > 2:
                y_top_lv = float(yg[abv[-1]])
                if 0.8 <= y_top_lv <= 10.2:
                    a_hm.clabel(cs1, fmt='%d', fontsize=7.0, inline=True, inline_spacing=1.5, manual=[(11.2, y_top_lv)])
                else:
                    mid_row = z_up[z_up.shape[0] // 2, :]
                    rgt = np.where(mid_row >= lv)[0]
                    if len(rgt) > 2 and 1.5 <= float(xg[rgt[-1]]) <= 21.5:
                        a_hm.clabel(cs1, fmt='%d', fontsize=7.0, inline=True, inline_spacing=1.5, manual=[(float(xg[rgt[-1]]), 5.5)])
        a_hm.set_xlim(0, 23)
        a_hm.set_ylim(0, 11)
        a_hm.set_xticks([0, 6, 12, 18, 23])
        a_hm.set_xlabel('Hour of day')
        if i == 0:
            a_hm.set_yticks([0, 3, 6, 9, 11], ['Jan', 'Apr', 'Jul', 'Oct', 'Dec'])
            a_hm.set_ylabel('Calendar month')
        else:
            a_hm.set_yticks([0, 3, 6, 9, 11], ['', '', '', '', ''])

        # Docked diurnal profile strip directly above each Month x Hour panel
        a_top = a_hm.inset_axes([0.0, 1.055, 1.0, 0.36])
        a_top.set_facecolor('#F8FAFC')
        for sp_t in ('top', 'right'):
            a_top.spines[sp_t].set_visible(False)
        a_top.spines['left'].set_linewidth(0.5)
        a_top.spines['bottom'].set_linewidth(0.5)
        a_top.grid(axis='y', color=GRID, lw=0.4, zorder=0)
        cur_mean = m.mean(axis=0).to_numpy(dtype=float)
        cur_apr = m.loc[3].to_numpy(dtype=float)
        a_top.fill_between(hrs, 0.0, cur_mean, color='#2B8CBE', alpha=0.28, lw=0, zorder=2)
        a_top.plot(hrs, cur_mean, color='#1D6996', lw=1.15, zorder=3, label='Mean' if i == 0 else None)
        a_top.plot(hrs, cur_apr, color='#084081', lw=1.0, ls='--', zorder=4, label='Apr' if i == 0 else None)
        tot_twh = float(cf[cf.year == y]['curtail_TWh'].mean())
        rate_pct = float(cf[cf.year == y]['curtail_rate'].mean() * 100.0)
        a_top.text(1.0, 1.06, f'{y} · {tot_twh:.0f} TWh ({rate_pct:.1f}%)', transform=a_top.transAxes,
                   fontsize=7.0, weight='bold', va='bottom', ha='right', color=INK)
        if i == 0:
            a_top.set_yticks([0, 60, 120])
            a_top.set_ylabel('GW', fontsize=7.0, labelpad=1.5)
            a_top.legend(loc='upper right', bbox_to_anchor=(1.0, 0.98), ncol=2, fontsize=7.0,
                         handlelength=1.0, columnspacing=0.5, handletextpad=0.3)
        else:
            a_top.set_yticks([0, 60, 120], ['', '', ''])
        a_top.set_xlim(0, 23)
        a_top.set_ylim(0, 124)
        a_top.set_xticks([])
        a_top.tick_params(labelsize=7.0, length=1.8, pad=1.5)

    sm_c = plt.cm.ScalarMappable(norm=norm_c, cmap=curt_cmap)
    cb = f.colorbar(sm_c, cax=ax(f, 12.5, 80.5, 164.6, 2.4), orientation='horizontal')
    cb.set_ticks([0, 5, 15, 30, 50, 75, 100, 115])
    cb.set_label('Mean 46-zone counterfactual curtailed wind and solar generation (GW)', fontsize=7.0)
    cb.ax.tick_params(labelsize=7.0)

    # --- e: Alluvial merit-order wholesale price-band transition (2028 -> 2035) ---
    e = ax(f, 12.5, 107.0, 82.5, 55.5)
    q_cols = [f'q_{i:03d}' for i in range(201)]
    b_lt1, b_1_30, b_30_g, b_geg, med_p, p25_p, p75_p, p10_p, p90_p = ([] for _ in range(9))
    for y in YEARS:
        arr_p = pdc.loc[y, q_cols].to_numpy(dtype=float)
        p1 = float((arr_p < 1.0).mean() * 100.0)
        p30 = float(((arr_p >= 1.0) & (arr_p < 30.0)).mean() * 100.0)
        pg = float(pdc.loc[y, 'share_priced_at_or_above_gas_pct'])
        pmid = max(0.0, 100.0 - p1 - p30 - pg)
        b_lt1.append(p1); b_1_30.append(p30); b_30_g.append(pmid); b_geg.append(pg)
        med_p.append(float(arr_p[100]))
        p75_p.append(float(arr_p[50]))
        p25_p.append(float(arr_p[150]))
        p90_p.append(float(arr_p[20]))
        p10_p.append(float(arr_p[180]))

    bands_e = [
        (np.asarray(b_lt1), '<1', '#CFE0EA', INK, '{:.0f}%'),
        (np.asarray(b_1_30), '1–30', C['green'], 'white', '{:.0f}%'),
        (np.asarray(b_30_g), '30–gas cost', C['blue'], 'white', '{:.0f}%'),
        (np.asarray(b_geg), '≥ gas cost', C['power'], 'white', '{:.1f}%'),
    ]
    xe = np.arange(4, dtype=float)
    bw_e = 0.44
    bot_e = np.zeros(4)
    ts_rib = np.linspace(0.0, 1.0, 48)
    s_rib = 0.5 - 0.5 * np.cos(np.pi * ts_rib)
    for vals_b, lab_b, col_b, txt_col, fmt_s in bands_e:
        top_e = bot_e + vals_b
        e.bar(xe, vals_b, bottom=bot_e, width=bw_e, color=col_b, edgecolor='white', lw=0.45, label=lab_b, zorder=3)
        for k_e in range(3):
            xr = (xe[k_e] + bw_e / 2.0) + (1.0 - bw_e) * ts_rib
            yr_lo = bot_e[k_e] * (1.0 - s_rib) + bot_e[k_e + 1] * s_rib
            yr_hi = top_e[k_e] * (1.0 - s_rib) + top_e[k_e + 1] * s_rib
            e.fill_between(xr, yr_lo, yr_hi, color=col_b, alpha=0.22, lw=0, zorder=2)
        for k_e in range(4):
            if vals_b[k_e] >= 7.5:
                e.text(xe[k_e], 0.5 * (bot_e[k_e] + top_e[k_e]), fmt_s.format(vals_b[k_e]),
                       fontsize=7.0, weight='bold', color=txt_col, ha='center', va='center', zorder=4)
        bot_e = top_e

    nongas_35 = 100.0 - b_geg[-1]
    bx0, bx1 = 3.27, 3.36
    e.plot([bx0, bx1, bx1, bx0], [0.5, 0.5, nongas_35 - 0.5, nongas_35 - 0.5], color=C['navy'], lw=0.85, zorder=4)
    e.text(3.41, 0.5 * nongas_35, f'{nongas_35:.1f}%\n< gas\ncost', fontsize=7.0, weight='bold',
           color=C['navy'], ha='left', va='center', linespacing=1.02)
    e.set_xticks(xe, [str(y) for y in YEARS])
    e.set_xlim(-0.36, 3.92)
    e.set_ylim(0, 102)
    e.set_xlabel('Target year')
    e.set_ylabel('Biogas electricity by price band (%)')
    e.legend(ncol=4, loc='lower left', bbox_to_anchor=(-0.02, 1.02), fontsize=7.0,
             handlelength=0.85, columnspacing=0.65, handletextpad=0.35)
    grid(e)

    # --- f: Diverging gas dispatch cost vs full nodal site electricity price distribution ---
    f_ax = ax(f, 109.5, 107.0, 69.0, 55.5)
    xf_p = np.linspace(2028.0, 2035.0, 140)
    gas_y = np.array([float(pdc.loc[y, 'gas_mc_EUR_per_MWh']) for y in YEARS])
    med_y = np.asarray(med_p)
    f_ax.fill_between(xf_p, PchipInterpolator(YEARS, p10_p)(xf_p), PchipInterpolator(YEARS, p90_p)(xf_p),
                      color=C['blue'], alpha=0.12, lw=0, label='Site P10–P90', zorder=1)
    f_ax.fill_between(xf_p, PchipInterpolator(YEARS, p25_p)(xf_p), PchipInterpolator(YEARS, p75_p)(xf_p),
                      color=C['blue'], alpha=0.25, lw=0, label='Site P25–P75', zorder=2)
    f_ax.fill_between(xf_p, PchipInterpolator(YEARS, med_y)(xf_p), PchipInterpolator(YEARS, gas_y)(xf_p),
                      color=C['power'], alpha=0.08, lw=0, zorder=1)
    f_ax.axhline(30.0, color=MUTED, ls=':', lw=0.75, zorder=2)
    f_ax.text(2028.05, 32.5, '30 EUR MWh$^{-1}$', fontsize=7.0, color=MUTED, va='bottom', ha='left')

    f_ax.plot(xf_p, PchipInterpolator(YEARS, gas_y)(xf_p), color=C['power'], lw=1.4, label='Gas dispatch cost', zorder=4)
    f_ax.scatter(YEARS, gas_y, marker='s', s=18, facecolor=C['power'], edgecolor='white', lw=0.45, zorder=5)
    f_ax.plot(xf_p, PchipInterpolator(YEARS, med_y)(xf_p), color=C['navy'], lw=1.4, label='Site median (P50)', zorder=4)
    f_ax.scatter(YEARS, med_y, marker='o', s=18, facecolor=C['navy'], edgecolor='white', lw=0.45, zorder=5)

    f_ax.text(2028.0, gas_y[0] + 5.0, f'{gas_y[0]:.1f}', fontsize=7.0, weight='bold', color=C['power'], ha='center', va='bottom')
    f_ax.text(2035.0, gas_y[-1] + 4.5, f'{gas_y[-1]:.1f}', fontsize=7.0, weight='bold', color=C['power'], ha='center', va='bottom')
    f_ax.text(2028.0, med_y[0] - 5.5, f'{med_y[0]:.1f}', fontsize=7.0, weight='bold', color=C['navy'], ha='center', va='top')
    f_ax.text(2035.0, med_y[-1] - 5.5, f'{med_y[-1]:.1f}', fontsize=7.0, weight='bold', color=C['navy'], ha='center', va='top')

    f_ax.annotate('', xy=(2034.65, med_y[-1] + 2.0), xytext=(2034.65, gas_y[-1] - 2.0),
                  arrowprops=dict(arrowstyle='<->', lw=0.85, color=C['power']), zorder=5)
    f_ax.text(2034.48, 0.5 * (med_y[-1] + gas_y[-1]) + 6.0, f'{med_y[-1] - gas_y[-1]:.1f}\nEUR MWh$^{{-1}}$',
              fontsize=7.0, weight='bold', color=C['power'], ha='right', va='center', linespacing=1.0,
              bbox=dict(boxstyle='round,pad=0.10', facecolor='white', edgecolor='none', alpha=0.82), zorder=6)

    yearaxis(f_ax, short=True)
    f_ax.set_xlim(2027.55, 2035.60)
    f_ax.set_ylim(-4, 185)
    f_ax.set_ylabel('Wholesale price / cost (EUR MWh$^{-1}$)')
    f_ax.legend(ncol=2, loc='lower left', bbox_to_anchor=(-0.02, 1.02), fontsize=7.0,
                handlelength=1.0, columnspacing=0.65, handletextpad=0.35)
    grid(f_ax)

    for a_hm_i, ltr_i in zip(hm_axes, 'abcd'):
        label(f, a_hm_i, ltr_i, y_abs=9.2)
    label(f, e, 'e', y_abs=96.5)
    label(f, f_ax, 'f', y_abs=96.5)
    export(f, 'figED4_temporal_prices')


def ed5_factorial():
    m = read('mechanism_2x3_by_weather')
    s = read('shapley_by_weather')
    it = read('mobius_by_weather')

    f = fig(194)
    a = ax(f, 11, 9, 167, 44)
    b = ax(f, 13, 73, 165, 44)
    c = ax(f, 11, 137, 78, 44)
    d_ax = ax(f, 108, 137, 70, 44)

    x = m.pivot_table(index='weather', columns=['background_year', 'vre_year', 'price_year'], values='D')
    a.imshow(x, cmap=BLUE, vmin=0, vmax=max(0.55, float(x.max().max())), aspect='auto')
    textheat(a, x, '.3f', float(x.max().max()) * 0.55, fs=7.0)
    a.set_xticks(range(8), ['/'.join(str(int(v))[-2:] for v in col) for col in x.columns])
    a.set_xlabel('Background / wind-solar / fossil-cost year (B/V/C)')
    a.set_yticks(range(8), [f'WS{w:02}' for w in x.index])
    a.tick_params(length=0)

    cats = [
        ('Gas', 'resp_gas', C['power']),
        ('Coal/oil', 'resp_coal_oil', C['brown']),
        ('Imports', 'resp_imports', C['grey']),
        ('Nuclear', 'resp_nuclear', C['purple']),
        ('Curtailment', 'resp_curtailment', C['green']),
        ('Flex. load', ['resp_electrolysis', 'resp_p2h'], C['blue']),
        ('H$_2$ power', 'resp_h2_power', C['sand']),
    ]
    g8 = m.groupby(['background_year', 'vre_year', 'price_year']).mean(numeric_only=True)
    xlabs = ['/'.join(str(int(v))[-2:] for v in idx) for idx in g8.index]
    pos = np.zeros(len(g8))
    for lab_k, col_spec, col_c in cats:
        vals_b = (g8[col_spec].sum(axis=1) if isinstance(col_spec, list) else g8[col_spec]).to_numpy() * 100.0
        b.bar(range(len(g8)), np.maximum(vals_b, 0), bottom=pos, width=0.65, color=col_c, label=lab_k, edgecolor='white', lw=0.3)
        pos += np.maximum(vals_b, 0)
    b.bar(range(len(g8)), np.maximum(100.0 - pos, 0), bottom=pos, width=0.65, color=C['light'], label='Other')
    b.set_xticks(range(len(g8)), xlabs)
    b.set_ylim(0, 104)
    b.set_ylabel('Response share (%)')
    b.legend(loc='lower left', bbox_to_anchor=(0, 1.02), ncol=8, fontsize=7.0, handlelength=0.8, columnspacing=0.6)

    t_sh = s[(s.kind == 'mechanism') & (s.metric == 'D')]
    z_sh = t_sh.pivot(index='weather', columns='factor', values='effect')[['vre_year', 'price_year', 'background_year']]
    lim_s = max(0.28, float(np.abs(z_sh.to_numpy()).max()) * 1.05)
    c.imshow(z_sh, cmap=DIV, vmin=-lim_s, vmax=lim_s, aspect='auto')
    textheat(c, z_sh, '+.3f', lim_s * 0.55, fs=7.0)
    c.set_xticks(range(3), ['Wind/solar', 'Fossil costs', 'System (B)'])
    c.set_yticks(range(8), [f'WS{w:02}' for w in z_sh.index])
    c.set_xlabel('Shapley effect (MWh MWh$^{-1}$)')
    c.tick_params(length=0)

    it_a = it[(it.kind == 'mechanism') & (it.metric == 'avoided_GWP100')]
    facs = ['background_year+vre_year', 'background_year+price_year', 'vre_year+price_year', 'background_year+vre_year+price_year']
    for i, fk in enumerate(facs):
        v = it_a[it_a.factors == fk].effect.to_numpy() * 1000.0
        d_ax.scatter(i + np.linspace(-0.14, 0.14, len(v)), v, s=15, color=C['blue'], alpha=0.75)
        d_ax.plot([i - 0.24, i + 0.24], [v.mean()] * 2, color=INK, lw=1.2)
    d_ax.axhline(0, color=GREY, lw=0.7)
    d_ax.set_xticks(range(4), ['B×V', 'B×C', 'V×C', 'B×V×C'])
    d_ax.set_ylabel('Avoided-emission\ninteraction (kg CO$_2$e MWh$^{-1}$)')
    grid(d_ax)

    finish(f, [a, b, c, d_ax], 'figED5_factorial')


def ed6_robustness():
    ctrl = read('controls_by_weather')
    sup = read('superposition_vs_saturation_30country')
    c5x = read('country_5x_checks_2035')
    mono = read_json('monolithic_vs_monthly_anchor_qa.json')
    imp_w = read52('import_windows')
    fac_e = read52('factorial_effects')
    pbw = read('portfolios_by_weather')

    f = fig(192)
    a = ax(f, 15, 9, 44, 42)
    b = ax(f, 77, 9, 42, 42)
    c = ax(f, 135, 9, 43, 42)

    d_ax = ax(f, 15, 68, 44, 42)
    e = ax(f, 75, 68, 44, 42)
    f_ax = ax(f, 135, 68, 43, 42)

    g = ax(f, 15, 130, 44, 42)
    h = ax(f, 88, 134, 89, 38)

    # a: With vs without flexible load across 46 zones (32 runs)
    sp_fl = ctrl[ctrl.control_kind == 'no_flex']
    for y, grp_y in sp_fl.groupby('year'):
        a.scatter(grp_y.D_main, grp_y.D, s=14, color=YC_WARM[y], label=str(y), alpha=0.82, lw=0)
    a.plot([0, 0.55], [0, 0.55], color=GREY, ls='--', lw=0.75)
    a.set_xlim(0, 0.55); a.set_ylim(0, 0.55)
    a.set_xlabel('With flex. load (MWh MWh$^{-1}$)')
    a.set_ylabel('Without flex. load\n(MWh MWh$^{-1}$)')
    a.legend(ncol=2, fontsize=7.0, loc='upper left', handletextpad=0.2, columnspacing=0.5)

    # b: Fixed nuclear & No 72-h gas cut delta_D by horizon
    sub_b = ctrl[ctrl.control_kind.isin(['fixed_nuclear', 'no_gascut'])].groupby(['control_kind', 'year'])['delta_D_kWh_per_MWh'].agg(['mean', 'min', 'max']).reset_index()
    for i, r in enumerate(sub_b.itertuples()):
        col_b = C['purple'] if r.control_kind == 'fixed_nuclear' else C['sand']
        b.barh(i, r.mean, color=col_b, alpha=0.72, height=0.56)
        b.errorbar(r.mean, i, xerr=[[max(0, r.mean - r.min)], [max(0, r.max - r.mean)]],
                   fmt='none', ecolor=INK, capsize=1.5, lw=0.7)
    b.set_yticks(range(len(sub_b)), [('Nuc.' if r.control_kind == 'fixed_nuclear' else 'Gas') + f" '{str(r.year)[2:]}" for r in sub_b.itertuples()])
    b.axvline(0, color=GREY, lw=0.65)
    fn_aud = read('fixed_nuclear_sink_audit')
    fn_lo = float(fn_aud['resp_nuclear_main_pct'].min())
    fn_hi = float(fn_aud['resp_nuclear_main_pct'].max())
    b.text(0.98, 0.16, f'Nuc. share: {fn_lo:.1f}–{fn_hi:.1f}% → 0.0%\n(|ΔD| < 10$^{{-13}}$; to curt./P2H/stor.)', transform=b.transAxes,
           fontsize=7.0, ha='right', va='bottom', color=C['purple'], linespacing=1.08,
           bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=0.4))
    b.set_xlabel('ΔD (kWh MWh$^{-1}$)')
    grid(b, 'x')

    # c: Expanded 13-Case Exact Monolithic 8,760-h LP vs 6h-Hydro-Anchored 12-Month LP verification
    comps = mono['cases']
    xm_c = [float(r['D_monolithic_8760h']) for r in comps]
    ym_c = [float(r['D_monthly_anchored_8760h']) for r in comps]
    max_e = max(abs(x - y) for x, y in zip(xm_c, ym_c))
    lim_mc = max(0.58, max(max(xm_c), max(ym_c)) + 0.05)
    c.plot([0.0, lim_mc], [0.0, lim_mc], color=GREY, ls='--', lw=0.8, zorder=1)
    m_base = [r.get('max_abs_sink_diff_pp') is None for r in comps]
    c.scatter([x for x, m_ in zip(xm_c, m_base) if m_], [y for y, m_ in zip(ym_c, m_base) if m_],
              s=22, color=C['teal'], edgecolor=INK, lw=0.45, zorder=4, label='2035 WS03 (7)')
    c.scatter([x for x, m_ in zip(xm_c, m_base) if not m_], [y for y, m_ in zip(ym_c, m_base) if not m_],
              s=24, marker='s', color=C['power'], edgecolor=INK, lw=0.45, zorder=5, label='Expanded (6)')
    short_mc = {
        'CY': ('CY', (-16, 6), False),
        'PL': ('PL', (6, -5), False),
        'Central_2028_WS20_wet_curt': ("C'28 wet", (-42, 4), True),
        'Central_2028_WS06_dry': ("C'28 dry", (-10, -24), True),
        'Factorial_B35_V28_C35_WS03': ('B35/V28', (-50, 4), True),
        'Scale1000TWh_2035_WS06': ('1,000 TWh', (-22, 16), True),
        'Central_2035_WS03_median': ("C'35", (8, -8), True),
    }
    for r in comps:
        if r['case'] in short_mc:
            lb_m, (ox, oy), use_ld = short_mc[r['case']]
            c.annotate(lb_m, (float(r['D_monolithic_8760h']), float(r['D_monthly_anchored_8760h'])),
                       xytext=(ox, oy), textcoords='offset points', fontsize=7.0,
                       arrowprops=dict(arrowstyle='-', lw=0.45, color=MUTED) if use_ld else None)
    c.text(0.04, 0.78, f'n = {len(comps)}\nMax |ΔD| = {max_e:.4f}', transform=c.transAxes,
           fontsize=7.0, va='top', ha='left', color='#125C55', weight='bold', linespacing=1.08)
    c.legend(loc='lower right', fontsize=7.0, handletextpad=0.2, labelspacing=0.14)
    c.set_xlim(0.0, lim_mc); c.set_ylim(0.0, lim_mc)
    c.set_xlabel('Exact monolithic 8,760-h D')
    c.set_ylabel('6h-anchored monthly D')
    grid(c)

    # d: External import-pricing boundary regimes: primary 46-zone Europe-30 (36 yr) + NW-Europe 24-zone corridor reference
    imp46 = read57('import_pricing_summary')
    imp46_all = imp46[imp46.ensemble == 'all36'].set_index('price')
    ps46 = read('portfolio_trajectory_summary')
    pc46 = ps46[ps46.tag == 'Central'].set_index('year')
    imp_specs = [
        ('all_hours', 'fixed', 'NW-Europe 24z: 100 EUR', '#D6897E', '--', 's'),
        ('all_hours', 'linked', 'NW-Europe 24z: gas-linked', '#7CB8AE', '--', 'D'),
    ]
    for av, pr_m, lab_i, col_i, ls_i, mk_i in imp_specs:
        sub_i = imp_w[(imp_w.availability == av) & (imp_w.price == pr_m)].sort_values('year')
        d_ax.plot(sub_i.year, sub_i.D, color=col_i, ls=ls_i, lw=0.95, marker=mk_i, ms=2.4, alpha=0.80, label=lab_i, zorder=2)
    # Primary 46-zone Europe-30 (36 weather years) bold trajectory + 2035 flat vs gas-linked spans
    d46_f = float(imp46_all.loc['flat', 'D'])
    d46_l = float(imp46_all.loc['linked', 'D'])
    d_ax.plot(YEARS, [float(pc46.loc[y, 'D_mean']) for y in YEARS], color=C['power'], lw=1.6, marker='o', ms=3.4,
              label='Europe-30 46z: 100 EUR', zorder=4)
    d_ax.plot([2028, 2035.25], [float(pc46.loc[2028, 'D_mean']), d46_l], color=C['teal'], lw=1.45, ls=':', marker='^', ms=3.8,
              label='Europe-30 46z: gas-linked', zorder=5)
    d_ax.errorbar([2035.02], [d46_f], yerr=[[d46_f - float(imp46_all.loc['flat', 'D_min'])], [float(imp46_all.loc['flat', 'D_max']) - d46_f]],
                  fmt='o', ms=3.8, color='white', mec=C['power'], mew=1.1, ecolor=C['power'], elinewidth=0.9, capsize=1.6, zorder=6)
    d_ax.errorbar([2035.25], [d46_l], yerr=[[d46_l - float(imp46_all.loc['linked', 'D_min'])], [float(imp46_all.loc['linked', 'D_max']) - d46_l]],
                  fmt='^', ms=4.0, color='white', mec=C['teal'], mew=1.1, ecolor=C['teal'], elinewidth=0.9, capsize=1.6, zorder=6)
    d_ax.annotate(f'46z (36 yr):\n{d46_f:.3f} → {d46_l:.3f}\n(33/36 < 0)', xy=(2035.12, d46_f + 0.005),
                  xytext=(2028.8, 0.03), fontsize=7.0, color=INK, ha='left', va='bottom', linespacing=1.05,
                  bbox=dict(facecolor='white', edgecolor=GRID, lw=0.5, pad=0.35),
                  arrowprops=dict(arrowstyle='->', color=INK, lw=0.6), zorder=7)
    yearaxis(d_ax, short=True)
    d_ax.set_xlim(2027.7, 2035.75)
    d_ax.set_ylim(0.0, 0.64)
    d_ax.set_ylabel('Mean D\n(MWh MWh$^{-1}$)')
    d_ax.legend(loc='upper right', fontsize=7.0, handlelength=1.0, labelspacing=0.14)
    grid(d_ax)

    # e: Shapley attribution under flat vs gas-linked import pricing
    fa_m = fac_e.groupby('trade')[['vre', 'cost', 'background']].mean()
    x_fa = np.arange(3)
    e.axhline(0, color=INK, lw=0.55)
    e.bar(x_fa - 0.18, fa_m.loc['flat_all', ['vre', 'cost', 'background']], width=0.34, color=C['power'], alpha=0.85, label='Fixed 100 EUR')
    e.bar(x_fa + 0.18, fa_m.loc['linked_event', ['vre', 'cost', 'background']], width=0.34, color=C['teal'], alpha=0.85, label='Gas-linked')
    e.set_xticks(x_fa, ['VRE (V)', 'Cost (C)', 'System (B)'])
    e.set_ylim(-0.36, 0.12)
    e.set_ylabel('Shapley effect\n(MWh MWh$^{-1}$)')
    e.legend(loc='lower right', fontsize=7.0, handlelength=0.9)
    grid(e)

    # f: 30-country Joint Continental Saturation vs Linear Superposition (2028-2035)
    for y, grp_s in sup.groupby('year'):
        vals_r = grp_s['saturation_pct'].to_numpy()
        f_ax.scatter(np.full(len(vals_r), y) + np.linspace(-0.14, 0.14, len(vals_r)), vals_r, s=13, color=YC_WARM[y])
        f_ax.plot([y - 0.22, y + 0.22], [vals_r.mean()] * 2, color=INK, lw=1.15)
        f_ax.text(y, vals_r.min() - 1.2, f'{vals_r.mean():+.1f}%', fontsize=7.0, ha='center', va='top', weight='bold')
    f_ax.axhline(0.0, color=GREY, ls='--', lw=0.75)
    yearaxis(f_ax, short=True)
    f_ax.set_ylim(float(sup['saturation_pct'].min()) - 4.5, max(2.5, float(sup['saturation_pct'].max()) + 2.5))
    f_ax.set_ylabel('Joint vs superposition\nsaturation ΔD/D (%)')
    grid(f_ax)

    # g: Top-6 5x single-country dose scaling in 2035
    g5 = c5x.groupby('country')['rel_change_pct'].agg(['mean', 'min', 'max']).reset_index().sort_values('mean')
    yg = np.arange(len(g5))
    g.axvline(0, color=INK, lw=0.6)
    g.barh(yg, g5['mean'], height=0.56, color=C['blue'], alpha=0.75)
    g.errorbar(g5['mean'], yg, xerr=[np.maximum(0, g5['mean'] - g5['min']), np.maximum(0, g5['max'] - g5['mean'])],
               fmt='none', ecolor=INK, capsize=1.5, lw=0.7)
    g.set_yticks(yg, ['UK' if k == 'GB' else k for k in g5['country']])
    g.set_xlabel('5× single-country dose ΔD/D (%)')
    grid(g, 'x')

    # h: 2035 Response-sink allocation across Europe-30 portfolios (Food Waste, Fleet, Low, Central, High, AllBioSNG)
    p35 = pbw[pbw.year == 2035].groupby('tag').mean(numeric_only=True)
    ord_h = [
        ('Legacy15_FoodWaste', f"FW ({p35.loc['Legacy15_FoodWaste', 'biomethane_TWh']:.0f})"),
        ('Fleet', f"Fleet ({p35.loc['Fleet', 'biomethane_TWh']:.0f})"),
        ('Low', f"Low AD ({p35.loc['Low', 'biomethane_TWh']:.0f})"),
        ('Central', f"Central ({p35.loc['Central', 'biomethane_TWh']:.0f})"),
        ('AllBioSNG', f"Bio-SNG ({p35.loc['AllBioSNG', 'biomethane_TWh']:.0f})"),
        ('High', f"High ({p35.loc['High', 'biomethane_TWh']:.0f})")
    ]
    cats_h = [
        ('Gas', 'resp_gas', C['power']), ('Coal/oil', 'resp_coal_oil', C['brown']),
        ('Nuclear', 'resp_nuclear', C['purple']), ('Imports', 'resp_imports', C['grey']),
        ('Curt.', 'resp_curtailment', C['green']), ('Electrol.', 'resp_electrolysis', C['blue']),
        ('P2H', 'resp_p2h', '#8EC0D6'), ('H$_2$ power', 'resp_h2_power', C['sand'])
    ]
    left_h = np.zeros(len(ord_h))
    for lab_c, col_k, col_c in cats_h:
        vv = np.array([max(0.0, float(p35.loc[tg, col_k]) * 100.0) for tg, _ in ord_h])
        h.barh(range(len(ord_h)), vv, left=left_h, height=0.60, color=col_c, label=lab_c, edgecolor='white', lw=0.3)
        left_h += vv
    h.barh(range(len(ord_h)), np.maximum(0.0, 100.0 - left_h), left=left_h, height=0.60, color=C['light'], label='Other')
    h.set_yticks(range(len(ord_h)), [x[1] for x in ord_h])
    h.invert_yaxis()
    h.set_xlim(0, 100)
    h.set_xlabel('2035 added electricity response allocation (%)')
    h.legend(loc='lower left', bbox_to_anchor=(-0.06, 1.02), ncol=5, fontsize=7.0, handlelength=0.75, columnspacing=0.50)

    finish(f, [a, b, c, d_ax, e, f_ax, g, h], 'figED6_robustness')


def ed7_country_spillover():
    c30 = read('country_30_summary')
    sp30 = read('spillover_30x30_2035').set_index('injecting_country')

    f = fig(222)
    a = ax(f, 13, 9, 165, 42)
    b = ax(f, 14, 67, 76, 78)
    c = ax(f, 102, 67, 22, 133)
    d_ax = ax(f, 129, 67, 22, 133)
    e = ax(f, 156, 67, 22, 133)

    order = c30[c30.year == 2035].sort_values('D', ascending=False).country.tolist()
    lbls_o = ['UK' if k == 'GB' else k for k in order]
    g = c30[c30.year == 2035].set_index('country').loc[order]
    cats = [
        ('resp_gas', 'Gas', C['power']), ('resp_coal_oil', 'Coal/oil', C['brown']),
        ('resp_nuclear', 'Nuclear', C['purple']), ('resp_imports', 'Imports', C['grey']),
        ('resp_curtailment', 'Curtailment', C['green']), ('resp_flex', 'Flex. load', C['blue']),
        ('resp_other', 'Other', '#CFD8E1')
    ]
    pos = np.zeros(len(order))
    neg = np.zeros(len(order))
    for key, lab_k, col_k in cats:
        vals = g[key].to_numpy() * 100.0
        bot = np.where(vals >= 0, pos, neg)
        ec_k = '#94A3B8' if key == 'resp_other' else 'white'
        a.bar(range(len(order)), vals, bottom=bot, color=col_k, label=lab_k, width=0.74, edgecolor=ec_k, lw=0.25)
        pos += np.maximum(vals, 0)
        neg += np.minimum(vals, 0)
    a.set_xticks(range(len(order)), lbls_o, rotation=90)
    a.set_ylabel('Response (%)')
    a.axhline(0, color=INK, lw=0.55)
    a.axhline(100, color=MUTED, ls=':', lw=0.55, zorder=0)
    a.set_ylim(min(neg.min() - 4.0, -6.5), max(pos.max() + 4.5, 106.0))
    a.legend(ncol=7, loc='lower left', bbox_to_anchor=(0, 1.02), fontsize=7.0, handlelength=0.8, columnspacing=0.6)

    # b: 30x30 Cross-Border Fossil Displacement Spillover Matrix in 2035
    m_sp = sp30.loc[order, order]
    row_tot = m_sp.sum(axis=1)
    sp_pct = m_sp.div(row_tot.where(row_tot > 1.0, np.nan), axis=0) * 100.0
    cmap_sp = BLUE.copy()
    cmap_sp.set_bad('#EEF2F6')
    im_b = b.imshow(np.ma.masked_invalid(sp_pct.to_numpy()), cmap=cmap_sp, vmin=0, vmax=100, aspect='auto')
    b.set_xticks(range(30), lbls_o, rotation=90, fontsize=7.0)
    b.set_yticks(range(30), lbls_o, fontsize=7.0)
    b.set_xlabel('Destination country where thermal drops (2035)')
    b.set_ylabel('Injecting country (30 nations)')
    b.tick_params(axis='both', length=1.5, width=0.4, pad=1.4)
    cb_b = f.colorbar(im_b, cax=ax(f, 14, 157.5, 76, 2.4), orientation='horizontal')
    cb_b.set_label('Share of triggered fossil displacement (%)', fontsize=7.0)
    cb_b.ax.tick_params(labelsize=7.0)

    # Put a crisp 2035 domestic-vs-crossborder summary mini-bar beneath panel b
    b_sub = ax(f, 14, 173.5, 76, 35.5)
    dom_vals = g['domestic_share_pct'].fillna(0.0).to_numpy()
    b_sub.bar(range(len(order)), dom_vals, color=C['teal'], alpha=0.85, width=0.72)
    b_sub.axhline(50, color=MUTED, ls='--', lw=0.65)
    b_sub.set_xticks(range(30), lbls_o, rotation=90, fontsize=7.0)
    b_sub.tick_params(axis='x', length=1.8, width=0.4, pad=1.4)
    b_sub.set_ylim(-5, 106)
    b_sub.set_ylabel('2035 domestic\nshare (%)')
    b_sub.set_xlabel('Injecting country (ordered by 2035 D)')
    grid(b_sub)

    # c, d_ax, e: Full 30-country x 4-year strips for D, Net Abatement, and h* (clean colorbar below x-ticks)
    mat_d = c30.pivot(index='country', columns='year', values='D').loc[order]
    im_c = c.imshow(mat_d, cmap=BLUE, vmin=0, vmax=0.85, aspect='auto')
    c.set_xticks(range(4), ["'28", "'30", "'33", "'35"])
    c.set_yticks(range(30), lbls_o)
    c.tick_params(length=0)
    cb_c = f.colorbar(im_c, cax=ax(f, 102, 209.5, 22, 2.2), orientation='horizontal')
    cb_c.set_ticks([0.0, 0.4, 0.8]); cb_c.ax.tick_params(labelsize=7.0)
    cb_c.set_label('D (MWh MWh$^{-1}$)', fontsize=7.0, labelpad=1.5)

    mat_net = c30.pivot(index='country', columns='year', values='net_site_GWP100_25').loc[order] * 1000.0
    im_d = d_ax.imshow(mat_net, cmap=DIV, norm=colors.TwoSlopeNorm(vmin=-55, vcenter=0, vmax=155), aspect='auto')
    d_ax.set_xticks(range(4), ["'28", "'30", "'33", "'35"])
    d_ax.set_yticks([])
    d_ax.tick_params(length=0)
    cb_d = f.colorbar(im_d, cax=ax(f, 129, 209.5, 22, 2.2), orientation='horizontal')
    cb_d.set_ticks([-50, 0, 100]); cb_d.ax.tick_params(labelsize=7.0)
    cb_d.set_label('Net (kg CO$_2$e MWh$^{-1}$)', fontsize=7.0, labelpad=1.5)

    mat_h = c30.pivot(index='country', columns='year', values='h_match_grid_pct').loc[order]
    im_e = e.imshow(mat_h, cmap=WARM, vmin=30, vmax=190, aspect='auto')
    e.set_xticks(range(4), ["'28", "'30", "'33", "'35"])
    e.set_yticks([])
    e.tick_params(length=0)
    cb_e = f.colorbar(im_e, cax=ax(f, 156, 209.5, 22, 2.2), orientation='horizontal')
    cb_e.set_ticks([50, 100, 160]); cb_e.ax.tick_params(labelsize=7.0)
    cb_e.set_label('$h^*$ (%)', fontsize=7.0, labelpad=1.5)

    finish(f, [a, b, b_sub, c, d_ax, e], 'figED7_country_spillover', letters='abcdef')


def ed8_de_it_sites():
    sy46 = read('exp_site_46z_by_weather')
    ms = read52('matched_sites')
    sp_c = read52('site_partition_check')
    it_t = read52('pinerolo_thresholds')
    it_e = read52('pinerolo_yield_envelope')
    it_b = read52('pinerolo_energy_basis')
    de_t = read52('ruhleben_thresholds')

    f = fig(192)
    a = ax(f, 15, 9, 44, 42)
    b = ax(f, 75, 9, 44, 42)
    c = ax(f, 135, 9, 43, 42)
    d_ax = ax(f, 15, 68, 44, 42)
    e = ax(f, 75, 68, 44, 42)
    f_ax = ax(f, 135, 68, 43, 42)
    g = ax(f, 15, 130, 76, 44)
    h = ax(f, 108, 130, 70, 44)

    specs_s = [('Site46_Pinerolo', 'Pinerolo (ITN1)', C['teal'], 'o', -0.10),
               ('Site46_Ruhleben', 'Ruhleben (DE00)', C['power'], 's', 0.10)]
    for st_k, st_lab, st_col, st_mk, dx in specs_s:
        sub = sy46[sy46.tag == st_k]
        for _, gw in sub.groupby('weather'):
            gw = gw.sort_values('year')
            a.plot([0 + dx, 1 + dx], gw.D, color=st_col, alpha=0.25, lw=0.65)
        m28, m35 = sub[sub.year == 2028].D.mean(), sub[sub.year == 2035].D.mean()
        a.plot([0 + dx, 1 + dx], [m28, m35], color=st_col, marker=st_mk, ms=3.5, lw=1.3, label=st_lab, zorder=4)
        if st_k == 'Site46_Pinerolo':
            a.text(0 + dx, m28 + 0.025, f'{m28:.3f}', ha='center', va='bottom', fontsize=7.0, color=st_col, weight='bold')
            a.text(1 + dx, m35 + 0.048, f'{m35:.3f}', ha='center', va='bottom', fontsize=7.0, color=st_col, weight='bold')
        else:
            a.text(0 + dx, m28 - 0.088, f'{m28:.3f}', ha='center', va='top', fontsize=7.0, color=st_col, weight='bold')
            a.text(1 + dx, m35 - 0.055, f'{m35:.3f}', ha='center', va='top', fontsize=7.0, color=st_col, weight='bold')
    a.text(0.97, 0.96, '46-zone (n = 8)', transform=a.transAxes, ha='right', va='top', fontsize=7.0, color=MUTED)
    a.set_xticks([0, 1], ['2028', '2035']); a.set_xlim(-0.38, 1.38); a.set_ylim(-0.02, 0.78)
    a.set_xlabel('Target year'); a.set_ylabel('Fossil displaced D\n(MWh MWh$^{-1}$ raw gas)')
    a.legend(loc='lower left', fontsize=7.0, handlelength=1.0); grid(a)

    for st_k, _, st_col, _, dx in specs_s:
        sub = sy46[sy46.tag == st_k]
        for yc_i, yr in enumerate([2028, 2035]):
            vals = sub[sub.year == yr].MEF.to_numpy()
            pos = yc_i * 1.1 + (dx * 1.8)
            b.boxplot([vals], positions=[pos], widths=0.28, patch_artist=True, showfliers=False,
                      boxprops={'facecolor': st_col, 'alpha': 0.30}, medianprops={'color': INK, 'lw': 1.0})
            b.scatter(pos + np.linspace(-0.06, 0.06, len(vals)), vals, s=10, color=st_col, zorder=4)
    b.text(0.97, 0.96, '46-zone (n = 8)', transform=b.transAxes, ha='right', va='top', fontsize=7.0, color=MUTED)
    b.set_xticks([0, 1.1], ['2028', '2035']); b.set_xlim(-0.45, 1.55); b.set_ylim(0.0, 0.52)
    b.set_xlabel('Target year'); b.set_ylabel('Avoided emissions μ\n(t CO$_2$e MWh$_e^{-1}$)'); grid(b)

    for st_k, st_lab, st_col, st_mk in [('Pinerolo', 'ITN1 (1.635 MW)', C['teal'], 'o'),
                                        ('Ruhleben', 'DE00 (1.635 MW)', C['power'], 's')]:
        gm = ms[ms.site == st_k].groupby('year').D.agg(['mean', 'min', 'max'])
        c.fill_between(gm.index, gm['min'], gm['max'], color=st_col, alpha=0.12, lw=0)
        c.plot(gm.index, gm['mean'], color=st_col, marker=st_mk, ms=3.0, label=st_lab)
    yearaxis(c, short=True); c.set_ylim(-0.03, 0.82); c.set_ylabel('Matched-power D\n(MWh MWh$^{-1}$)')
    c.legend(loc='upper right', fontsize=7.0, handlelength=1.0); grid(c)

    d_ax.plot([0.1, 0.72], [0.1, 0.72], color=GREY, ls='--', lw=0.75)
    for r_p in sp_c.itertuples():
        col_p = C['teal'] if r_p.site == 'Pinerolo' else C['power']
        mk_p = 'o' if r_p.year == 2028 else 's'
        d_ax.scatter(r_p.D, r_p.D_month, s=22, color=col_p, edgecolor=INK, lw=0.4, marker=mk_p, zorder=4)
        ox = -28 if (r_p.site == 'Pinerolo' and r_p.year == 2028) else 4
        oy = -3 if (r_p.site == 'Pinerolo' and r_p.year == 2028) else (-7 if r_p.year == 2028 else 4)
        d_ax.annotate(f"{r_p.site[:3]} '{str(r_p.year)[2:]}", (r_p.D, r_p.D_month), xytext=(ox, oy), textcoords='offset points', fontsize=7.0)
    d_ax.text(0.05, 0.92, 'Max |ΔD| = 0.0079', transform=d_ax.transAxes, fontsize=7.0, color=MUTED, va='top')
    d_ax.set_xlim(0.08, 0.74); d_ax.set_ylim(0.08, 0.74)
    d_ax.set_xlabel('Weekly-anchored D'); d_ax.set_ylabel('Monthly-anchored D'); grid(d_ax)

    it_med = it_t[(it_t.gas_basis == 'adjusted_median') & np.isclose(it_t.heat_delivery_fraction, 0.85)]
    slips = [(-0.032, 'Grid −3.2%', C['teal']), (0.0, 'Equal leak.', C['blue']), (0.032, 'Grid +3.2%', C['power'])]
    x_it = np.arange(2)
    e.axhline(0, color=INK, lw=0.6)
    for idx_s, (sl_v, sl_lab, sl_col) in enumerate(slips):
        vals_28 = it_med[(it_med.year == 2028) & np.isclose(it_med.leak_grid_minus_site, sl_v)].grid_minus_chp_at_q1
        vals_35 = it_med[(it_med.year == 2035) & np.isclose(it_med.leak_grid_minus_site, sl_v)].grid_minus_chp_at_q1
        pos_x = x_it + (idx_s - 1) * 0.24
        means_s = [vals_28.mean(), vals_35.mean()]
        e.bar(pos_x, means_s, width=0.21, color=sl_col, alpha=0.82, label=sl_lab)
        e.errorbar(pos_x, means_s,
                   yerr=[[means_s[0] - vals_28.min(), means_s[1] - vals_35.min()],
                         [vals_28.max() - means_s[0], vals_35.max() - means_s[1]]],
                   fmt='none', ecolor=INK, lw=0.65, capsize=1.6)
    e.set_xticks(x_it, ['2028', '2035']); e.set_ylim(-0.10, 0.13)
    e.set_xlabel('Pinerolo target year'); e.set_ylabel('Grid minus CHP at q=1\n(t CO$_2$e MWh$^{-1}$ raw)')
    e.legend(loc='upper left', fontsize=7.0, handlelength=0.8, labelspacing=0.18); grid(e)

    q_med = it_e[(it_e.year == 2035) & (it_e.electric_basis == 'it_chp_electric') & (it_e.gas_basis == 'it_grid_adjusted')].qstar * 100.0
    q_all = it_e[it_e.year == 2035].qstar * 100.0
    q_lhv = it_b[(it_b.year == 2035) & np.isclose(it_b.input_reported_to_lhv, 1.0) & np.isclose(it_b.gas_reported_to_lhv, 0.90)].qstar * 100.0
    for idx_q, (arr_q, col_q) in enumerate([(q_med, C['teal']), (q_all, C['blue']), (q_lhv, C['sand'])]):
        f_ax.boxplot([arr_q], positions=[idx_q], widths=0.42, patch_artist=True, showfliers=False,
                     boxprops={'facecolor': col_q, 'alpha': 0.32}, medianprops={'color': INK, 'lw': 1.0})
        f_ax.text(idx_q, arr_q.max() + 1.5, f'{arr_q.mean():.1f}%', ha='center', va='bottom', fontsize=7.0, weight='bold')
    f_ax.axhline(100, color=GREY, ls='--', lw=0.75)
    f_ax.set_xticks(range(3), ['Median\nyield', 'Q1–Q3\nspan', '0.90 LHV\nbasis'])
    f_ax.set_ylim(58, 106); f_ax.set_ylabel('Pinerolo 2035 parity $q^*$ (%)'); grid(f_ax)

    d35 = de_t[de_t.year == 2035]
    grp_de = [
        (d35[(d35.h == 0.0) & np.isclose(d35.leak_grid_minus_site, -0.032)].grid_minus_chp_at_q1, 'h=0\nΔλ−3.2%', C['teal']),
        (d35[(d35.h == 0.0) & np.isclose(d35.leak_grid_minus_site, 0.0)].grid_minus_chp_at_q1, 'h=0\nEqual', C['blue']),
        (d35[(d35.h == 0.0) & np.isclose(d35.leak_grid_minus_site, 0.032)].grid_minus_chp_at_q1, 'h=0\nΔλ+3.2%', C['sand']),
        (d35[(d35.h == 0.5) & np.isclose(d35.leak_grid_minus_site, -0.032)].grid_minus_chp_at_q1, 'h=50%\nΔλ−3.2%', C['teal']),
        (d35[(d35.h == 0.5) & np.isclose(d35.leak_grid_minus_site, 0.0)].grid_minus_chp_at_q1, 'h=50%\nEqual', C['blue']),
        (d35[(d35.h == 0.5) & np.isclose(d35.leak_grid_minus_site, 0.032)].grid_minus_chp_at_q1, 'h=50%\nΔλ+3.2%', C['power']),
    ]
    g.axhline(0, color=INK, lw=0.65)
    for idx_d, (arr_d, _, col_d) in enumerate(grp_de):
        g.boxplot([arr_d], positions=[idx_d], widths=0.45, patch_artist=True, showfliers=False,
                  boxprops={'facecolor': col_d, 'alpha': 0.32}, medianprops={'color': INK, 'lw': 1.0})
    g.text(0.98, 0.95, 'Ruhleben 2035: 738 / 768 (96.1%) > 0', transform=g.transAxes, fontsize=7.0, weight='bold', ha='right', va='top')
    g.set_xticks(range(6), [x[1] for x in grp_de]); g.set_ylim(-0.06, 0.34)
    g.set_ylabel('Grid minus CHP at q=1\n(t CO$_2$e MWh$^{-1}$ raw)'); grid(g)

    for idx_yr, (yr_h, col_h) in enumerate([(2028, C['navy']), (2035, C['teal'])]):
        for idx_hv, hv_d in enumerate([0.0, 0.5]):
            pos_h = idx_yr * 2.2 + idx_hv * 0.85
            arr_h = de_t[(de_t.year == yr_h) & np.isclose(de_t.h, hv_d) & np.isclose(de_t.leak_grid_minus_site, 0.0)].qstar * 100.0
            h.boxplot([arr_h], positions=[pos_h], widths=0.52, patch_artist=True, showfliers=False,
                      boxprops={'facecolor': col_h, 'alpha': 0.32}, medianprops={'color': INK, 'lw': 1.0})
            h.text(pos_h, arr_h.max() + 3.5, f'{np.median(arr_h):.0f}%', ha='center', va='bottom', fontsize=7.0, weight='bold')
    h.axhline(100, color=GREY, ls='--', lw=0.75)
    h.set_xticks([0.0, 0.85, 2.2, 3.05], ["'28\nh=0", "'28\nh=50%", "'35\nh=0", "'35\nh=50%"])
    h.set_ylim(0, 196); h.set_ylabel('Ruhleben parity $q^*$ (%, equal leak.)'); grid(h)

    finish(f, [a, b, c, d_ax, e, f_ax, g, h], 'figED8_de_it_sites')


def ed9_product_boundaries():
    fs = read('feedstock_spatial_summary')
    th_sum = read('threshold_summary_v39')
    cm_cr = read('common_credit_v39')
    acc_tm = read('access_and_timing_v39')

    f = fig(194)
    a = ax(f, 15, 9, 75, 44)
    b = ax(f, 104, 9, 74, 44)
    c = ax(f, 18, 70, 78, 45)
    d_ax = ax(f, 110, 70, 68, 45)
    e = ax(f, 18, 132, 62, 45)
    f_ax = ax(f, 94, 132, 84, 45)

    # --- a: 2035 Multi-Feedstock Statutory RED II Annex VI Part D Full-LCA vs Energy-Stage Net Abatement ---
    fs35 = fs[fs.year == 2035].set_index('tag')
    f_specs_a = [
        ('Central_Mix', f"Mix\n({fs35.loc['Central_Mix', 'biomethane_TWh']:.0f})", C['inject']),
        ('Manure_Only', f"Manure\n({fs35.loc['Manure_Only', 'biomethane_TWh']:.0f})", C['manure']),
        ('Agri_Only', f"Agri.\n({fs35.loc['Agri_Only', 'biomethane_TWh']:.0f})", C['agri']),
        ('Biowaste_Only', f"Biowaste\n({fs35.loc['Biowaste_Only', 'biomethane_TWh']:.0f})", C['biowaste']),
        ('WoodyBioSNG_Only', f"Woody\n({fs35.loc['WoodyBioSNG_Only', 'biomethane_TWh']:.0f})", C['woody']),
    ]
    f_specs = f_specs_a[1:]
    xa = np.arange(len(f_specs_a))
    a.axhline(0.0, color=INK, lw=0.65, zorder=2)
    s_en = [float(fs35.loc[k, 'energy_stage_site_net_25']) for k, _, _ in f_specs_a]
    g_en = [float(fs35.loc[k, 'energy_stage_grid_net_25']) for k, _, _ in f_specs_a]
    s_fl = [float(fs35.loc[k, 'full_lca_site_net_25']) for k, _, _ in f_specs_a]
    g_fl = [float(fs35.loc[k, 'full_lca_grid_net_25']) for k, _, _ in f_specs_a]
    a.bar(xa - 0.27, s_en, width=0.17, color=C['power'], alpha=0.85, label='Site (energy stage)')
    a.bar(xa - 0.09, s_fl, width=0.17, color='#E48B7D', alpha=0.90, edgecolor=C['power'], lw=0.5, label='Site (RED II Part D)')
    a.bar(xa + 0.09, g_en, width=0.17, color=C['inject'], alpha=0.85, label='Grid (energy stage)')
    a.bar(xa + 0.27, g_fl, width=0.17, color='#82C8BA', alpha=0.92, edgecolor=C['inject'], lw=0.5, label='Grid (RED II Part D)')
    for i_a in range(len(f_specs_a)):
        opp = g_fl[i_a] - s_fl[i_a]
        top_a = max(g_en[i_a], g_fl[i_a]) + 0.015
        a.text(i_a, top_a, f'+{opp:.2f}', fontsize=7.0, weight='bold', color='#125C55', ha='center', va='bottom')
    a.set_xticks(xa, [x[1] for x in f_specs_a])
    a.set_ylim(-0.08, 0.81)
    a.set_ylabel('2035 net abatement\n(t CO$_2$e MWh$^{-1}$)')
    a.legend(loc='upper right', ncol=2, fontsize=7.0, handlelength=0.8, columnspacing=0.55, labelspacing=0.15)
    grid(a)

    # --- b: Feedstock-Pure Unit Fossil Displacement D (2028 vs 2035) ---
    fs28 = fs[fs.year == 2028].set_index('tag')
    xb = np.arange(len(f_specs))
    d28_f = [float(fs28.loc[k, 'D']) for k, _, _ in f_specs]
    d35_f = [float(fs35.loc[k, 'D']) for k, _, _ in f_specs]
    b.bar(xb - 0.19, d28_f, width=0.35, color=C['navy'], alpha=0.85, label='2028')
    b.bar(xb + 0.19, d35_f, width=0.35, color=C['power'], alpha=0.85, label='2035')
    for i_b in range(len(f_specs)):
        b.text(i_b - 0.19, d28_f[i_b] + 0.012, f'{d28_f[i_b]:.2f}', ha='center', va='bottom', fontsize=7.0, color=C['navy'], weight='bold')
        b.text(i_b + 0.19, d35_f[i_b] + 0.012, f'{d35_f[i_b]:.2f}', ha='center', va='bottom', fontsize=7.0, color=C['power'], weight='bold')
    b.set_xticks(xb, [x[1] for x in f_specs])
    b.set_ylim(0.0, max(d28_f) + 0.10)
    b.set_ylabel('Pure-feedstock spatial $D$\n(MWh MWh$^{-1}$)')
    b.legend(loc='upper right', ncol=2, fontsize=7.0, handlelength=0.9)
    grid(b)

    # --- c: All 270 equal-raw-biogas differential-leakage reversal cells (46-zone Europe-30 Central AD) ---
    t35_all = th_sum[th_sum.year == 2035].copy()
    t35_all['leak_grp'] = np.where(t35_all.site_leak > t35_all.grid_leak + 1e-6, 0,
                          np.where(np.isclose(t35_all.site_leak, t35_all.grid_leak), 1, 2))
    grp_labels = ['Site > grid\nleak. (n=90)', 'Equal leak.\n(n=90)', 'Grid > site\nleak. (n=90)']
    n_pos_c = int((t35_all.grid_minus_site_q1 > 0).sum())
    n_neg_c = len(t35_all) - n_pos_c
    c.axvline(0, color=INK, lw=0.75, zorder=2)
    c.axvspan(-0.075, 0.0, color=C['power'], alpha=0.07, lw=0, zorder=0)
    rng_c = np.random.default_rng(42)
    for g_idx in range(3):
        sub_g = t35_all[t35_all.leak_grp == g_idx]
        vals_g = sub_g.grid_minus_site_q1.to_numpy()
        c.boxplot([vals_g], positions=[g_idx], vert=False, widths=0.50, patch_artist=True, showfliers=False,
                  boxprops={'facecolor': '#E2E8F0', 'alpha': 0.55, 'edgecolor': MUTED, 'lw': 0.65},
                  medianprops={'color': INK, 'lw': 1.1}, whiskerprops={'color': MUTED, 'lw': 0.6},
                  capprops={'color': MUTED, 'lw': 0.6}, zorder=2)
        jit_y = g_idx + rng_c.uniform(-0.19, 0.19, size=len(sub_g))
        hi_heat = sub_g.h >= 0.74
        c.scatter(vals_g[~hi_heat], jit_y[~hi_heat], s=9, color=C['teal'], alpha=0.78, lw=0, zorder=3,
                  label='h ≤ 50%' if g_idx == 0 else None)
        c.scatter(vals_g[hi_heat], jit_y[hi_heat], s=10, color=C['power'], alpha=0.82, edgecolor='white', lw=0.2, zorder=4,
                  label='h = 75–100%' if g_idx == 0 else None)
    c.text(0.98, 0.06, f'{n_pos_c} / {len(t35_all)} ({100.0*n_pos_c/len(t35_all):.1f}%) > 0\n{n_neg_c} / {len(t35_all)} ({100.0*n_neg_c/len(t35_all):.1f}%) < 0',
           transform=c.transAxes, fontsize=7.0, ha='right', va='bottom', weight='bold', color=INK, linespacing=1.1)
    c.set_yticks(range(3), grp_labels); c.invert_yaxis(); c.set_xlim(-0.072, 0.295)
    c.set_xlabel('2035 grid minus CHP at q=1 (t CO$_2$e MWh$^{-1}$ raw)')
    c.legend(loc='lower right', bbox_to_anchor=(1.0, 1.01), ncol=2, fontsize=7.0, handlelength=0.8, columnspacing=0.7)
    grid(c, 'x')

    # --- d: Minimum fossil-gas replacement q* across heat tiers (46-zone Europe-30 Central AD) ---
    t_q = th_sum[(th_sum.site_leak == 0.025) & (th_sum.grid_leak == 0.025) &
                 (th_sum.credits == 'domestic') & (th_sum.compression == 'domestic')]
    hs_d = [0.0, 0.25, 0.50, 1.0]
    xd = np.arange(len(hs_d))
    d_ax.axhline(100, color=GREY, ls='--', lw=0.75, zorder=1)
    for k_y, (yr_q, col_q) in enumerate([(2028, C['navy']), (2030, C['blue']), (2033, '#58A6A6'), (2035, C['teal'])]):
        sub_y = t_q[t_q.year == yr_q].set_index('h')
        means_q = [sub_y.loc[hv, 'qstar'] * 100.0 for hv in hs_d]
        lo_q = [(sub_y.loc[hv, 'qstar'] - sub_y.loc[hv, 'qstar_min']) * 100.0 for hv in hs_d]
        hi_q = [(sub_y.loc[hv, 'qstar_max'] - sub_y.loc[hv, 'qstar']) * 100.0 for hv in hs_d]
        px_d = xd + (k_y - 1.5) * 0.19
        d_ax.bar(px_d, means_q, width=0.17, color=col_q, alpha=0.88, label=str(yr_q), zorder=3)
        d_ax.errorbar(px_d, means_q, yerr=[lo_q, hi_q], fmt='none', ecolor=INK, elinewidth=0.55, capsize=1.3, zorder=4)
        if yr_q == 2035:
            d_ax.annotate(f'{means_q[0]:.1f}%', xy=(px_d[0], means_q[0] + hi_q[0] + 1.0), xytext=(0.24, 48.0),
                          ha='center', va='bottom', fontsize=7.0, color=C['teal'], weight='bold',
                          arrowprops=dict(arrowstyle='->', lw=0.55, color=C['teal']))
    d_ax.set_xticks(xd, ['0%', '25%', '50%', '100%']); d_ax.set_xlabel('Effective heat use (%)')
    d_ax.set_ylim(0, 146); d_ax.set_ylabel('Gas replacement $q^*$ needed (%)')
    d_ax.legend(ncol=2, loc='upper left', fontsize=7.0, handlelength=0.85, columnspacing=0.6, labelspacing=0.16)
    grid(d_ax)

    # --- e: Shared upstream credit sensitivity (46-zone Europe-30 Central AD, 36 weathers) ---
    credits_e = [(-0.010, '−0.010'), (0.000, '0 (base)'), (0.004, '+0.004'), (0.010, '+0.010'), (0.020, '+0.020')]
    for i_c, (wc_v, _) in enumerate(credits_e):
        n35 = int(cm_cr[(cm_cr.year == 2035) & np.isclose(cm_cr.common_t_per_MWh, wc_v)].n_negative.iloc[0])
        n33 = int(cm_cr[(cm_cr.year == 2033) & np.isclose(cm_cr.common_t_per_MWh, wc_v)].n_negative.iloc[0])
        e.barh(i_c, n35, height=0.54, color=C['power'], alpha=0.85, label='2035 (< 0)' if i_c == 0 else None, zorder=3)
        e.barh(i_c, 36 - n35, left=n35, height=0.54, color='#DCE6EE', edgecolor='none', label='2035 (≥ 0)' if i_c == 0 else None, zorder=2)
        e.scatter([n33], [i_c], marker='D', s=18, color=C['sand'], edgecolor=INK, lw=0.55, zorder=5, label='2033 (< 0)' if i_c == 0 else None)
        if n35 >= 14 and n33 >= n35 - 10:
            e.text(2.0, i_c, f'{n35}/36', va='center', ha='left', fontsize=7.0, color='white', weight='bold', zorder=4)
        else:
            tx_pos = n35 - 1.5 if n35 >= 14 else n35 + 1.2
            e.text(tx_pos, i_c, f'{n35}/36', va='center', ha='right' if n35 >= 14 else 'left',
                   fontsize=7.0, color='white' if n35 >= 14 else C['power'], weight='bold', zorder=4)
    e.set_yticks(range(len(credits_e)), [x[1] for x in credits_e]); e.invert_yaxis()
    e.set_xlim(-1.2, 37.2); e.set_xticks([0, 12, 24, 36])
    e.set_ylabel('Shared upstream credit (t CO$_2$e MWh$^{-1}$)'); e.set_xlabel('Weather years < 0 (of 36)')
    e.legend(loc='lower right', bbox_to_anchor=(1.02, 1.01), ncol=3, fontsize=7.0, handlelength=0.8, columnspacing=0.5)

    # --- f: Pan-European Rural / Dispersed Pipeline-Access Rollout (Gradual Ramp 162->447 TWh) ---
    acc_rmp = acc_tm[acc_tm.portfolio_basis == 'Gradual_Transition_Ramp']
    shares_f = [0.25, 0.50, 0.75, 1.00]
    qs_f = [(0.50, 'q = 0.50', '#94A8BA'), (0.75, 'q = 0.75', C['blue']), (1.00, 'q = 1.00', C['teal'])]
    xf_s = np.arange(len(shares_f))
    for k_q, (qv, qlab, qcol) in enumerate(qs_f):
        v28_s = [float(acc_rmp[(acc_rmp.start_year == 2028) & np.isclose(acc_rmp.eligible_share, es) & np.isclose(acc_rmp.fossil_share, qv)].increment_over_keep_Mt.iloc[0]) for es in shares_f]
        v30_s = [float(acc_rmp[(acc_rmp.start_year == 2030) & np.isclose(acc_rmp.eligible_share, es) & np.isclose(acc_rmp.fossil_share, qv)].increment_over_keep_Mt.iloc[0]) for es in shares_f]
        v32_s = [float(acc_rmp[(acc_rmp.start_year == 2032) & np.isclose(acc_rmp.eligible_share, es) & np.isclose(acc_rmp.fossil_share, qv)].increment_over_keep_Mt.iloc[0]) for es in shares_f]
        px_s = xf_s + (k_q - 1) * 0.25
        f_ax.bar(px_s, v28_s, width=0.22, color=qcol, alpha=0.85, label=f'{qlab} (2028)', zorder=3)
        f_ax.scatter(px_s, v30_s, marker='o', s=12, facecolor='white', edgecolor=INK, lw=0.65, zorder=4, label='Start 2030' if k_q == 0 else None)
        f_ax.scatter(px_s, v32_s, marker='^', s=13, facecolor=C['sand'], edgecolor=INK, lw=0.45, zorder=5, label='Start 2032' if k_q == 0 else None)
    f_ax.axhline(0, color=INK, lw=0.55)
    f_ax.set_xticks(xf_s, ['25%', '50%', '75%', '100%']); f_ax.set_xlim(-0.52, 3.52); f_ax.set_ylim(0, 465)
    f_ax.set_xlabel('Pipeline-accessible energy share (gradual ramp)'); f_ax.set_ylabel('2028–2035 gain (Mt CO$_2$e)')
    f_ax.legend(loc='upper left', ncol=2, fontsize=7.0, handlelength=0.85, columnspacing=0.6, labelspacing=0.16)
    grid(f_ax)

    finish(f, [a, b, c, d_ax, e, f_ax], 'figED9_product_boundaries')


def ed10_costs_pathways():
    co = read('cost_components')
    ps = read('portfolio_trajectory_summary')
    pr = read('eraa_dispatch_costs').set_index('year')
    ra = read('rollout_annual_2028_2035')
    pe57 = read57('power_economics_summary')
    s10_full = read57('original_S10_full_LCA_addendum')

    f = fig(156)
    a = ax(f, 13, 10, 95, 54)
    b = ax(f, 128, 10, 50, 54)
    c = ax(f, 23, 86, 73, 54)
    d_ax = ax(f, 112, 86, 66, 54)

    pc = ps[ps.tag == 'Central'].set_index('year').loc[YEARS]
    # a: Cost components (homogeneous EUR per MWh plant-gate raw biogas; Route 1 uses LP net system value ex-ETS ex-scarcity)
    order_u = ['Site power', 'Grid injection', 'CNG truck (vs diesel)']
    labels_x = []
    pos = 0
    site_nets, grid_nets, cng_nets = [], [], []
    for y in YEARS:
        for key in order_u:
            r = co[(co.year == y) & (co.use == key)].iloc[0]
            fs_val = float(r.fuel_saving)
            net_val = float(r.net)
            if key == 'Site power': site_nets.append(net_val)
            elif key == 'Grid injection': grid_nets.append(net_val)
            else: cng_nets.append(net_val)
            a.bar(pos, r.production, color=GREY, width=0.7, label='Raw biogas' if pos == 0 else None)
            a.bar(pos, r.use_specific, bottom=r.production, color=C['blue'], width=0.7, label='Conversion / upg.' if pos == 0 else None)
            a.bar(pos, fs_val, color=C['teal'], width=0.7, label='System / fuel value' if pos == 0 else None)
            a.scatter(pos, net_val, marker='_', s=45, color=INK, zorder=5)
            labels_x.append(f"{str(y)[2:]}\n" + ('P' if 'Site' in key else 'G' if 'Grid' in key else 'T'))
            pos += 1
    a.set_xticks(range(pos), labels_x)
    a.set_xlabel('Year / P power (LP ex-scarcity, n=8), G grid, T transport')
    a.set_ylabel('Cost (EUR MWh$^{-1}$ raw biogas)')
    a.axhline(0, color=INK, lw=0.6)
    a.legend(ncol=3, loc='lower left', bbox_to_anchor=(0, 1.03), fontsize=7.0, columnspacing=0.7, handlelength=0.95)
    grid(a)

    # b: Energy-stage (solid) and full-LCA (dashed) average abatement costs on log scale vs ERAA CO2 price
    pe_sub = pe57[(pe57.portfolio == 'Central_gate') & (pe57.asset == 'new_engine') &
                  (pe57.valuation == 'system_ex_ETS_ex_scarcity')].set_index('year').loc[YEARS]
    s10_g = s10_full[s10_full.pathway == 'Grid injection'].set_index('year').loc[YEARS]
    s10_t = s10_full[s10_full.pathway == 'CNG truck (vs diesel)'].set_index('year').loc[YEARS]

    # Power energy-stage AAC (2028 & 2030 finite; 2033 & 2035 net-warming -> explicit upward arrow!)
    pwr_e_yrs = [2028, 2030]
    pwr_e_vals = [float(pe_sub.loc[2028, 'cost_energy']), float(pe_sub.loc[2030, 'cost_energy'])]
    b.plot(pwr_e_yrs, pwr_e_vals, marker='o', ms=3.4, color=C['power'], lw=1.35, label='Power (energy)', zorder=4)
    b.annotate('', xy=(2031.1, 14500), xytext=(2030.08, pwr_e_vals[1] * 1.12),
               arrowprops=dict(arrowstyle='-|>', color=C['power'], lw=1.2, ls='--'), zorder=4)
    b.text(2031.25, 16500, "Net warming\n('33–'35)", fontsize=7.0, color=C['power'],
           ha='left', va='top', linespacing=1.02, weight='bold')

    # Grid & Transport energy-stage AAC
    grid_e = s10_g['cost_energy'].to_numpy()
    grid_r = (s10_g['net_cost'].to_numpy() + 20.0 * 0.9408) / s10_g['A'].to_numpy()
    cng_e = s10_t['cost_energy'].to_numpy()
    b.plot(YEARS, grid_e, marker='s', ms=3.0, color=C['inject'], lw=1.3, label='Gas grid (energy)', zorder=4)
    b.fill_between(YEARS, grid_e, grid_r, color=C['inject'], alpha=0.16, lw=0, label='Rural +20 EUR')
    b.plot(YEARS, grid_r, color=C['inject'], ls=':', lw=0.8)
    b.plot(YEARS, cng_e, marker='^', ms=3.0, color=C['truck'], lw=1.2, label='CNG (energy)', zorder=3)

    # Full-LCA AAC (dashed, incl. 60.8% manure upstream credit)
    b.plot(YEARS, pe_sub['cost_full_LCA'].to_numpy(), marker='o', ms=2.6, mfc='white',
           color=C['power'], ls='--', lw=1.05, label='Power (full LCA)', zorder=4)
    b.plot(YEARS, s10_g['cost_full_LCA'].to_numpy(), marker='s', ms=2.6, mfc='white',
           color=C['inject'], ls='--', lw=1.05, label='Grid (full LCA)', zorder=4)
    b.plot(YEARS, pr.loc[YEARS, 'CO2_price_EUR_per_t'], color=INK, ls='-.', lw=1.0, drawstyle='steps-mid', label='ERAA CO$_2$')

    # Sunk-CHP incremental switch callout (77-79 EUR/t in 2035)
    b.scatter([2035], [78.0], marker='D', s=24, color='#0E5A4D', edgecolor='white', lw=0.5, zorder=6)
    b.annotate('Sunk-CHP\nswitch: 77–79', xy=(2034.85, 78.0), xytext=(2031.2, 68.0),
               fontsize=7.0, color='#0E5A4D', weight='bold', ha='center', va='center', linespacing=1.02,
               arrowprops=dict(arrowstyle='->', color='#0E5A4D', lw=0.65), zorder=6)

    b.set_yscale('log'); b.set_ylim(42, 22000)
    b.set_yticks([50, 100, 300, 1000, 3000, 10000], ['50', '100', '300', '1,000', '3,000', '10,000'])
    b.minorticks_off(); b.set_ylabel('Avg. abatement cost (EUR t$^{-1}$)'); yearaxis(b, short=True); grid(b)
    b.legend(fontsize=7.0, loc='upper right', bbox_to_anchor=(1.02, 0.82), handlelength=0.95, labelspacing=0.11, frameon=True, framealpha=0.92, edgecolor='none')

    # c: 7-Portfolio x 4-Year Annual Opportunity Cost Matrix (Mt CO2e yr^-1)
    ps35 = ps[ps.year == 2035].set_index('tag')
    port_ord = [
        ('Legacy15_FoodWaste', f"Food waste ({ps35.loc['Legacy15_FoodWaste', 'biomethane_TWh']:.0f})"),
        ('Fleet', f"Biogas fleet ({ps35.loc['Fleet', 'biomethane_TWh']:.0f})"),
        ('Low', f"Low AD ({ps35.loc['Low', 'biomethane_TWh']:.0f})"),
        ('EU27_Central', f"EU-27 AD ({ps35.loc['EU27_Central', 'biomethane_TWh']:.0f})"),
        ('Central', f"Europe-30 AD ({ps35.loc['Central', 'biomethane_TWh']:.0f})"),
        ('AllBioSNG', f"AD+Bio-SNG ({ps35.loc['AllBioSNG', 'biomethane_TWh']:.0f})"),
        ('High', f"High AD ({ps35.loc['High', 'biomethane_TWh']:.0f})"),
    ]
    mat_opp = ps.pivot(index='tag', columns='year', values='annual_opp_cost_MtCO2e_mean').loc[[p[0] for p in port_ord], YEARS]
    c.imshow(mat_opp, cmap=WARM, aspect='auto', vmin=0, vmax=float(mat_opp.max().max()))
    textheat(c, mat_opp, '.1f', float(mat_opp.max().max()) * 0.55, fs=7.0)
    c.set_xticks(range(4), [str(y) for y in YEARS])
    c.set_yticks(range(len(port_ord)), [p[1] for p in port_ord])
    c.set_xlabel('Annual opportunity cost (Mt CO$_2$e yr$^{-1}$)')
    c.tick_params(length=0)

    # d: Cumulative 2028-2035 Net Abatement Trajectories (Gradual Ramp, Existing Fleet & Full Potential Ceiling)
    ra_rmp = ra[ra.portfolio_basis == 'Gradual_Transition_Ramp'].pivot(index='year', columns='strategy', values='net_abatement_MtCO2e').cumsum()
    ra_fl = ra[ra.portfolio_basis == 'Existing_Biogas_Fleet'].pivot(index='year', columns='strategy', values='net_abatement_MtCO2e').cumsum()
    ra_ad = ra[ra.portfolio_basis == 'PanEurope_Central_AD'].pivot(index='year', columns='strategy', values='net_abatement_MtCO2e').cumsum()
    d_ax.plot(ra_ad.index, ra_ad['Immediate_Grid_Injection'], color='#9BBBC7', ls='--', lw=1.1, label='Ceiling: Gas grid')
    for sk, lab_s, col_s in [
        ('Immediate_Grid_Injection', 'Gradual ramp: Grid', C['inject']),
        ('Zero_Crossing_Triage', 'Gradual ramp: Triage', C['switch']),
        ('Lock_in_Power', 'Gradual ramp: Power', C['power']),
    ]:
        d_ax.plot(ra_rmp.index, ra_rmp[sk], color=col_s, marker='o', ms=2.8, lw=1.35, label=lab_s)
    d_ax.plot(ra_fl.index, ra_fl['Immediate_Grid_Injection'], color=C['fleet'], ls='--', marker='s', ms=2.5, lw=1.15, label='Fleet: Gas grid')
    d_ax.plot(ra_fl.index, ra_fl['Lock_in_Power'], color=C['fleet'], ls=':', lw=1.15, label='Fleet: Power')
    d_ax.set_xticks([2028, 2030, 2033, 2035]); d_ax.set_xlabel('Year (2028–2035)')
    d_ax.set_ylabel('Cumulative net abatement\n(Mt CO$_2$e)')
    grid(d_ax); d_ax.legend(loc='upper left', fontsize=7.0, handlelength=1.0, labelspacing=0.12)

    finish(f, [a, b, c, d_ax], 'figED10_costs_pathways')


def s1_legacy_adequacy():
    v35 = SD / 'v35'

    def vsrc(fn):
        p = v35 / fn
        SOURCES[f'v35/{fn}'] = hashlib.sha256(p.read_bytes()).hexdigest()
        if fn.endswith('.csv'): return pd.read_csv(p)
        if fn.endswith('.json'): return json.loads(p.read_text())
        return np.load(p)

    PLAIN = FuncFormatter(lambda v, _: f'{v:,.0f}' if v >= 1 else f'{v:g}')

    def plain_log(a_obj, x=True, y=True):
        for on, axis in [(x, a_obj.xaxis), (y, a_obj.yaxis)]:
            if on:
                axis.set_major_locator(LogLocator(base=10, numticks=6))
                axis.set_major_formatter(PLAIN)
                axis.set_minor_formatter(NullFormatter())

    s = vsrc('v35_summary.json')
    f = fig(194)
    a = ax(f, 1.5, 6, 81, 47)
    b = ax(f, 99, 8, 54, 41)
    c = ax(f, 14, 63, 64, 35)
    d = ax(f, 96, 63, 82, 35)
    e = ax(f, 14, 110, 64, 35)
    f_ax = ax(f, 122, 108, 56, 39)
    g = ax(f, 16, 162, 72, 24)
    h = ax(f, 106, 162, 72, 24)

    cor = vsrc('mechanism_corridors.csv')
    zs = vsrc('zone_shares.csv')
    short = (zs.assign(cc=zs.zone.str[:2]).groupby('cc').share.sum() * 100.0).to_dict()
    short = {('UK' if k == 'GB' else k): v for k, v in short.items()}
    soft = colors.LinearSegmentedColormap.from_list('soft18', ['#FBF4E6', '#F1CFA0', '#E3A06A'])
    countrymap(a, short, cmap=soft, norm=colors.LogNorm(0.1, 70.0), zero_color='#F3F5F7', extent='legacy15', frame=False)
    x0, y0 = laea(-8.5, 45.2)
    x1, _ = laea(17.5, 45.2)
    _, y1 = laea(8.0, 57.6)
    a.set_xlim(x0, x1); a.set_ylim(y0, y1)
    a.set_aspect(((x1 - x0) / (y1 - y0)) * (47.0 / 81.0))
    a.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec='#CBD5E1', lw=0.45, zorder=4))
    from matplotlib.transforms import Bbox
    from matplotlib.patches import Polygon as _Poly
    win = Bbox([[x0, y0], [x1, y1]])
    for patch in list(a.patches):
        if not isinstance(patch, _Poly): continue
        xy_p = patch.get_xy()
        if xy_p[:, 0].max() < x0 or xy_p[:, 0].min() > x1 or xy_p[:, 1].max() < y0 or xy_p[:, 1].min() > y1:
            patch.remove(); continue
        clipped = patch.get_path().clip_to_bbox(win, inside=True)
        if clipped is None or len(clipped.vertices) < 3:
            patch.remove(); continue
        patch.set_xy(clipped.vertices)
    LONLAT = {'FR00': (2.6, 47.0), 'BE00': (4.7, 50.6), 'DE00': (10.2, 51.0), 'DKW1': (9.1, 56.1), 'DKE1': (12.0, 55.4),
              'CZ00': (15.3, 49.8), 'AT00': (14.4, 47.5), 'UK00': (-1.6, 52.6), 'UKNI': (-6.6, 54.6)}
    SHORT_Z = {'DE00': 'DE', 'UK00': 'UK', 'FR00': 'FR', 'BE00': 'BE', 'DKW1': 'DK-W', 'DKE1': 'DK-E',
               'CZ00': 'CZ', 'AT00': 'AT', 'UKNI': 'NI'}
    FULL = colors.LinearSegmentedColormap.from_list('full18', ['#C9D6E2', '#9DB4C8', '#E7A35E', '#C4473A'])
    xy = {k: laea(*v) for k, v in LONLAT.items()}
    rad = {('UK00', 'DE00'): 0.25, ('DE00', 'UK00'): 0.25}
    for r_c in cor.itertuples():
        p0, p1 = xy[r_c.from_zone], xy[r_c.shortfall_zone]
        lw = 0.6 + 2.4 * np.sqrt(r_c.mean_capacity_MW / 8000.0)
        a.add_patch(FancyArrowPatch(p0, p1, connectionstyle=f"arc3,rad={rad.get((r_c.from_zone, r_c.shortfall_zone), 0.12)}",
                                    arrowstyle='-|>', mutation_scale=6 + 1.8 * lw, lw=lw,
                                    color=FULL(r_c.share_hours_full), shrinkA=7, shrinkB=9, zorder=5, alpha=0.95))
    offs_a = {'FR00': (0, -95, 'center'), 'BE00': (-60, 42, 'right'), 'DKW1': (-70, 0, 'right'),
              'DKE1': (70, 0, 'left'), 'CZ00': (75, 0, 'left'), 'AT00': (75, -10, 'left'),
              'UKNI': (0, 72, 'center'), 'UK00': (-80, -60, 'right'), 'DE00': (80, 50, 'left')}
    for k, (px, py) in xy.items():
        big = k in ('DE00', 'UK00')
        a.scatter([px], [py], s=30 if big else 10, color=INK if big else 'white', edgecolor=INK, lw=0.6, zorder=6)
        dx, dy, ha_k = offs_a[k]
        a.text(px + dx, py + dy, SHORT_Z[k], fontsize=7.0, fontweight='bold' if big else 'normal',
               ha=ha_k, va='center', zorder=7, bbox=dict(boxstyle='square,pad=0.06', fc='white', ec='none', alpha=0.78))
    lim = vsrc('mechanism_import_limits.csv')
    hrs = lim.groupby('zone').shortfall_hours.sum()
    a.text(0.48, 0.97, f"DE {int(hrs['DE00'])} h, UK {int(hrs['UK00'])} h", transform=a.transAxes,
           ha='center', va='top', fontsize=7.0, color=MUTED, bbox=dict(facecolor='white', edgecolor='none', alpha=0.82, pad=0.4))
    cax_a = a.inset_axes([0.025, 0.08, 0.18, 0.042])
    cb_a = plt.colorbar(plt.cm.ScalarMappable(norm=colors.Normalize(0, 100), cmap=FULL), cax=cax_a, orientation='horizontal')
    cb_a.set_ticks([0, 100]); cb_a.ax.tick_params(labelsize=7.0, length=1.5, pad=1); cax_a.set_title('Line full (%)', fontsize=7.0, pad=2, bbox=dict(facecolor='white', edgecolor='none', alpha=0.82, pad=0.3))

    mb = vsrc('mechanism_boost_by_weather.csv')
    order_b = [('resource', 'Resource'), ('eens', 'Shortage')]
    cols_b = [('boost_in_shortfall_zones', 'Shortfall zones', C['teal']),
              ('boost_in_neighbours', 'Adjacent', '#9CCFC4'), ('boost_elsewhere', 'Elsewhere', '#C9D0D6')]
    xb = 0.0
    for rule, lab_b in order_b:
        gb = mb[mb.rule == rule]
        tot = gb.boost_MWh.sum() / 1e3
        yb = 0.0
        for col_n, _, col_c in cols_b:
            sh = gb[col_n].sum() / gb.boost_MWh.sum() * 100.0
            b.add_patch(Rectangle((xb, yb), tot, sh, fc=col_c, ec='white', lw=0.7))
            if sh > 10:
                b.text(xb + tot / 2.0, yb + sh / 2.0, f'{sh:.0f}%', ha='center', va='center', fontsize=7.0,
                       color='white' if col_c == C['teal'] else INK)
            yb += sh
        net_b = gb.net_MWh.sum() / gb.boost_MWh.sum() * 100.0
        b.plot([xb, xb + tot], [net_b, net_b], color=INK, lw=0.9, ls=(0, (3, 1.5)), zorder=5)
        b.text(xb + tot / 2.0, net_b - 3.0, f'{net_b:.0f}%', ha='center', va='top', fontsize=7.0, weight='bold',
               bbox=dict(boxstyle='square,pad=0.06', fc='white', ec='none', alpha=0.85), zorder=6)
        b.text(xb + tot / 2.0, 102.0, lab_b, ha='center', va='bottom', fontsize=7.0)
        xb += tot + 1.8
    b.set(xlim=(-0.3, xb - 1.5), ylim=(0, 100), xlabel='Boost energy, 20 yr (GWh)', ylabel='Boost share (%)')
    b.set_yticks([0, 50, 100]); b.set_xticks([0, 10, 14.8, 24.8], ['0', '10', '0', '10'])
    b.legend(handles=[Patch(fc=col_c, ec='none', label=nm) for _, nm, col_c in cols_b],
             loc='center left', bbox_to_anchor=(1.01, 0.55), fontsize=7.0, handlelength=0.9)

    dfc = vsrc('weather_uncertainty_by_weather.csv')
    dc = dfc[dfc.resource_net_MWh > 1e-3]
    lo_c, hi_c = 8.0, 6000.0
    for k_m, lab_m in [(1, '1×'), (2, '2×'), (3, '3×')]:
        c.plot([lo_c, hi_c / k_m], [lo_c * k_m, hi_c], color='#B9C2CB' if k_m != 2 else C['red'], lw=0.65,
               ls='-' if k_m == 1 else (0, (3, 2)), zorder=1)
        c.text(hi_c / k_m, hi_c * 1.06, lab_m, ha='center', va='bottom', fontsize=7.0, color=C['red'] if k_m == 2 else MUTED)
    sc_c = c.scatter(dc.resource_net_MWh, dc.eens_net_MWh,
                     s=10 + 26 * np.sqrt(dc.baseline_EENS_MWh / dc.baseline_EENS_MWh.max()),
                     c=dc.DE_UK_share * 100.0, cmap=BLUE, vmin=80, vmax=100, edgecolor='white', lw=0.4, zorder=3)
    c.set(xscale='log', yscale='log', xlim=(lo_c, hi_c), ylim=(lo_c, hi_c), xlabel='Resource layout (MWh)', ylabel='Shortage layout (MWh)')
    plain_log(c)
    cax_c = c.inset_axes([0.58, 0.12, 0.36, 0.05])
    cb_c = plt.colorbar(sc_c, cax=cax_c, orientation='horizontal')
    cb_c.set_ticks([80, 100]); cb_c.ax.tick_params(labelsize=7.0, length=1.5, pad=1); cax_c.set_title('DE+UK (%)', fontsize=7.0, pad=2)
    wu = vsrc('weather_uncertainty.json')
    c.text(0.04, 0.95, f"Median {wu['per_weather_ratio_median']:.2f}×", transform=c.transAxes, fontsize=7.0, va='top')

    boot = vsrc('weather_bootstrap_ratios.npy')
    xs = np.linspace(1.9, 3.1, 400)
    kde = gaussian_kde(boot)(xs)
    d.set(xlim=(1.9, 3.1), ylim=(-2.8, kde.max() * 1.22))
    lo_b, hi_b = wu['bootstrap_percentile_95']
    msk = (xs >= lo_b) & (xs <= hi_b)
    d.fill_between(xs[msk], 0, kde[msk], color=C['teal'], alpha=0.32, lw=0, zorder=2)
    d.plot(xs, kde, color=C['teal'], lw=1.1, zorder=3)
    d.plot([wu['point_ratio']] * 2, [0, kde.max() * 1.02], color=INK, lw=0.85, zorder=4)
    d.text(wu['point_ratio'], kde.max() * 1.06, f"{wu['point_ratio']:.2f} ({lo_b:.2f}–{hi_b:.2f})", ha='center', va='bottom', fontsize=7.0)
    d.axvline(2.0, color=C['red'], lw=0.75, ls=(0, (3, 2)))
    d.text(2.03, kde.max() * 0.55, '2.0× ratio', fontsize=7.0, color=C['red'], va='center')
    loo = [(dfc.eens_net_MWh.sum() - r_.eens_net_MWh) / (dfc.resource_net_MWh.sum() - r_.resource_net_MWh) for r_ in dfc.itertuples()]
    d.scatter(loo, np.full(len(loo), -0.85), marker='|', s=36, color=INK, lw=0.7, zorder=4)
    pw = dfc.ratio.dropna()
    jit = (np.arange(len(pw)) % 3 - 1) * 0.30
    d.scatter(pw, -2.0 + jit, s=9, color='white', edgecolor=C['navy'], lw=0.6, zorder=4)
    d.text(3.08, -0.85, 'LOO', ha='right', va='center', fontsize=7.0, color=MUTED)
    d.text(2.26, -2.0, 'Single yr', ha='right', va='center', fontsize=7.0, color=MUTED)
    d.set_yticks([]); d.spines['left'].set_visible(False); d.set_xlabel('Placement ratio (shortage / resource)')

    ge = vsrc('v35_boundary_geography.csv')
    ge = ge[~ge.boundary.str.contains('UK')]
    e.axvspan(23.0, 92.0, color='#EEF4F2', zorder=0, lw=0)
    e.text(46.0, 100.6, 'Calibration window', ha='center', va='bottom', fontsize=7.0, color=C['teal'])
    lab_e = {'main': 'Gas −30%, imp. 0.5', 'cut0.3_ext0.75': '−30%, 0.75', 'cut0.3_ext1': '−30%, 1.0',
             'cut0_ext0.5': '0%, 0.5', 'cut0_ext0.75': '0%, 0.75', 'cut0.5_ext0.75': '−50%, 0.75'}
    off_e = {'main': (7, -9), 'cut0.3_ext0.75': (-7, 8), 'cut0.3_ext1': (7, 3),
             'cut0_ext0.5': (7, -6), 'cut0_ext0.75': (7, -6), 'cut0.5_ext0.75': (5, 10)}
    div_e = colors.LinearSegmentedColormap.from_list('deuk18', [C['blue'], '#E9EDF1', C['sand']])
    for r_e in ge.itertuples():
        xv = max(r_e.mean_shortage_hours, 0.3)
        yv = (r_e.DE_share + r_e.UK_share) * 100.0
        e.scatter([xv], [yv], s=8 + 14 * np.sqrt(r_e.mean_EENS_GWh),
                  c=[div_e(r_e.DE_share / (r_e.DE_share + r_e.UK_share))], edgecolor=INK, lw=0.5, zorder=3)
        dx, dy = off_e.get(r_e.boundary, (6, 0))
        e.annotate(lab_e.get(r_e.boundary, r_e.boundary), (xv, yv), xytext=(dx, dy), textcoords='offset points',
                   fontsize=7.0, ha='left' if dx > 0 else 'right', va='center', color=INK)
    e.set(xscale='log', xlim=(0.3, 180.0), ylim=(84, 100.5), xlabel='Mean system shortfall (h yr$^{-1}$)', ylabel='DE + UK shortfall (%)')
    plain_log(e, y=False)

    rob = vsrc('robustness.csv')
    loss = vsrc('b5r_losses.csv')
    coin = []
    for (_, _), gq in loss.groupby(['length_h', 'alpha']):
        gq = gq.set_index('strategy')
        if {'rule_eens', 'rule_resource'} <= set(gq.index):
            e_r, r_r = gq.loc['rule_eens'], gq.loc['rule_resource']
            coin.append((e_r.control_sum_MWh + e_r.aligned_minus_control_sum_MWh) / (r_r.control_sum_MWh + r_r.aligned_minus_control_sum_MWh))
    seeds = rob[rob.group == 'gas_bootstrap'].ratio.dropna()
    sc_s = s.get('scenarios', {})
    gr = (s.get('no_foresight') or {}).get('greedy_ratio', np.nan)

    def sr(k):
        v_s = (sc_s.get(k) or {}).get('ratio') or {}
        return v_s.get('ratio', np.nan), v_s.get('bootstrap95', [np.nan, np.nan])

    rows_f = [
        ('Bootstrap (20 yr)', wu['point_ratio'], *wu['bootstrap_percentile_95'], C['navy']),
        ('Leave-one-out', np.nan, *wu['leave_one_out_range'], C['navy']),
        ('Gas −30%, imp. 0.75', sr('ext075')[0], *sr('ext075')[1], C['sand']),
        ('Gas −50%, imp. 0.75', sr('cut05ext075')[0], *sr('cut05ext075')[1], C['sand']),
        ('UK local resource', sr('uk')[0], *sr('uk')[1], C['blue']),
        ('H$_2$ 25% budget', float(rob[rob.test == 'Hydrogen 25% budget'].ratio.iloc[0]), np.nan, np.nan, C['blue']),
        ('Detailed DSR', float(rob[rob.test == 'DSR detailed'].ratio.iloc[0]), np.nan, np.nan, C['blue']),
        ('Resampled gas (7)', np.nan, seeds.min(), seeds.max(), C['purple']),
        ('Low gas in stress', np.nan, min(coin), max(coin), C['purple']),
        ('No foresight', gr, np.nan, np.nan, C['teal']),
    ]
    for yi, (_, pt, l_v, h_v, col_f) in enumerate(rows_f):
        if np.isfinite(l_v) and np.isfinite(h_v):
            f_ax.plot([l_v, h_v], [yi, yi], color=col_f, lw=1.8, solid_capstyle='round', alpha=0.65, zorder=2)
        if np.isfinite(pt):
            f_ax.scatter([pt], [yi], s=18, color=col_f, edgecolor='white', lw=0.45, zorder=3, marker='D')
        txt_v = f'{pt:.2f}' if np.isfinite(pt) else f'{l_v:.2f}–{h_v:.2f}'
        f_ax.text(3.38, yi, txt_v, fontsize=7.0, va='center', ha='right', color=INK)
    f_ax.axvline(2.0, color=C['red'], lw=0.75, ls=(0, (3, 2)), zorder=1)
    f_ax.set_yticks(range(len(rows_f)), [x[0] for x in rows_f]); f_ax.tick_params(axis='y', length=0, labelsize=7.0)
    f_ax.set(xlim=(1.45, 3.42), ylim=(len(rows_f) - 0.4, -0.6), xlabel='Placement ratio')
    f_ax.set_xticks([1.5, 2.0, 2.5, 3.0]); grid(f_ax, 'x'); f_ax.spines['left'].set_visible(False)

    lp = vsrc('layout_power.csv')
    lay = s.get('uk_layouts') or {}
    zones_g = ['DE00', 'UK00', 'CZ00', 'AT00', 'DK', 'FR00', 'IT', 'ES00', 'RO00', 'other']
    names_g = ['DE', 'UK', 'CZ', 'AT', 'DK', 'FR', 'IT', 'ES', 'RO', 'Oth.']

    def agg_g(zl, pw):
        zl, pw = np.asarray(zl), np.asarray(pw, float)
        out_g, used = [], np.zeros(len(zl), bool)
        for z in zones_g[:-1]:
            m_z = np.isin(zl, ['UK00', 'UKNI']) if z == 'UK00' else (np.char.startswith(zl.astype(str), z) if len(z) == 2 else zl == z)
            out_g.append(pw[m_z].sum()); used |= m_z
        out_g.append(pw[~used].sum())
        return out_g

    rows_g = []
    for rule_g, lab_g in [('rule_resource', 'Resource'), ('rule_eens', 'Shortage')]:
        gg = lp[lp.strategy == rule_g]
        rows_g.append((lab_g, agg_g(gg.zone.values, gg.power_MW.values)))
    for rule_g, lab_g in [('resource', 'Res. (UK)'), ('eens', 'Short. (UK)')]:
        if rule_g in lay:
            rows_g.append((lab_g, agg_g(lay[rule_g]['zones'], lay[rule_g]['power'])))
    for i_g, (lab_g, vals_g) in enumerate(rows_g):
        for j_g, vg in enumerate(vals_g):
            if vg > 0.02:
                g.scatter([j_g], [i_g], s=vg * 5.6, color=C['teal'] if 'Short' in lab_g else '#8D99A6', edgecolor='none', zorder=3, alpha=0.92)
            if vg >= 3.5:
                dy_g = 0.50 if vg > 18 else 0.44
                g.text(j_g, i_g + dy_g, f'{vg:.1f}', ha='center', va='center',
                       fontsize=7.0, color=INK, weight='bold' if vg > 18 else 'normal', zorder=4)
    g.set_xticks(range(len(names_g)), names_g); g.set_yticks(range(len(rows_g)), [r_[0] for r_ in rows_g])
    g.tick_params(length=0, labelsize=7.0); g.set(xlim=(-0.6, len(names_g) - 0.4), ylim=(len(rows_g) - 0.02, -0.74), xlabel='Boost power by zone (MW)')
    for sp in g.spines.values(): sp.set_visible(False)
    g.axhline(1.5, color=GRID, lw=0.6)

    df_nf = vsrc('v35_no_foresight_by_weather.csv')
    h.plot([16, 4800], [100, 100], color='#B9C2CB', lw=0.7, zorder=1)
    for rule_h, col_h, lab_h, mk_h in [('resource', '#8D99A6', 'Resource', 's'), ('eens', C['teal'], 'Shortage', 'o')]:
        gh = df_nf[(df_nf.rule == rule_h) & (df_nf.lp_net_MWh > 1e-3)]
        h.scatter(gh.lp_net_MWh, 100.0 * gh.greedy_net_MWh / gh.lp_net_MWh, s=14, color=col_h, edgecolor='white', lw=0.4, zorder=3, label=lab_h, marker=mk_h)
    nf = s.get('no_foresight') or {}
    if nf:
        h.text(0.03, 0.08, f"Retained: {nf['eens']['retained']*100:.1f}% / {nf['resource']['retained']*100:.1f}% (ratio {nf['greedy_ratio']:.2f}×)",
               transform=h.transAxes, fontsize=7.0, va='bottom')
    h.set(xscale='log', xlim=(15, 5000), ylim=(96.5, 100.6), xlabel='Optimized reduction (MWh)', ylabel='No-foresight (%)')
    plain_log(h, y=False); h.set_yticks([97, 98, 99, 100])
    h.legend(loc='center left', bbox_to_anchor=(0.02, 0.56), fontsize=7.0, handletextpad=0.2)

    finish(f, [a, b, c, d, e, f_ax, g, h], 'figS1_legacy_adequacy')


def s2_heat_methane_boundaries():
    """Supplementary Fig. S2: Digester parasitic heating boundaries, cumulative rollout gains, and K/methane-fate stress heatmaps."""
    hbw = read57('heat_by_weather')
    hsum = read57('heat_summary')
    rc_bw = read57('rollout_cumulative_by_weather')
    rc_sum = read57('rollout_cumulative_summary')
    msum = read57('methane_energy_balance_summary')

    f = fig(198)
    a = ax(f, 15.0, 9.0, 74.0, 41.0)
    b = ax(f, 104.5, 9.0, 74.0, 41.0)
    c = ax(f, 15.0, 71.0, 163.5, 41.0)
    d_ax = ax(f, 14.5, 134.0, 64.0, 48.0)
    e = ax(f, 92.5, 134.0, 64.0, 48.0)
    cb_ax = ax(f, 160.5, 134.0, 2.8, 48.0)

    rng_s2 = np.random.default_rng(57)
    modes_ab = [
        ('power', 'Power', C['power']),
        ('legacy', 'No added\nheat', C['blue']),
        ('self12', 'Fuel\n12%', '#4B7AA1'),
        ('self15', 'Fuel\n15%', '#2B5B84'),
        ('hp12', 'HP\n12%', '#4BA898'),
        ('hp15', 'HP\n15%', C['inject']),
    ]
    for ax_p, port in [(a, 'Fleet'), (b, 'Central_gross')]:
        sub_bw = hbw[(hbw.year == 2035) & (hbw.portfolio == port)]
        sub_sm = hsum[(hsum.year == 2035) & (hsum.portfolio == port)].set_index('heat_mode')
        ax_p.axhline(0.0, color=INK, lw=0.65, zorder=2)
        for i_m, (mk, mlab, mcol) in enumerate(modes_ab):
            if mk == 'power':
                vals = sub_bw[sub_bw.heat_mode == 'legacy']['site_A'].to_numpy()
                mu_v = float(sub_sm.loc['legacy', 'site_A'])
            else:
                vals = sub_bw[sub_bw.heat_mode == mk]['grid_A'].to_numpy()
                mu_v = float(sub_sm.loc[mk, 'grid_A'])
            ax_p.bar(i_m, mu_v, width=0.62, color=mcol, alpha=0.84, zorder=3)
            jit = rng_s2.uniform(-0.15, 0.15, len(vals))
            ax_p.scatter(i_m + jit, vals, s=11, facecolor='white', edgecolor=INK, lw=0.5, zorder=5)
            y_t = (vals.min() - 0.008) if mu_v < 0 else (vals.max() + 0.006)
            ax_p.text(i_m, y_t, f'{mu_v:+.3f}', fontsize=7.0, ha='center',
                      va='top' if mu_v < 0 else 'bottom', color=mcol, weight='bold')
        ax_p.set_xticks(range(len(modes_ab)), [x[1] for x in modes_ab])
        ax_p.set_ylim(-0.056, 0.218)
        ax_p.set_yticks([-0.04, 0.00, 0.05, 0.10, 0.15, 0.20])
        grid(ax_p)
    a.set_ylabel('2035 net abatement\n(t CO$_2$e MWh$^{-1}$ $S$)')
    b.set_ylabel('2035 net abatement\n(t CO$_2$e MWh$^{-1}$ $S$)')

    # c: 2028-2035 Cumulative extra abatement (n=8 paired) across Fleet, Ramp_gate, Ramp_gross
    h_ord = [('legacy', 'No added heat'), ('self12', 'Fuel 12%'), ('self15', 'Fuel 15%'), ('hp12', 'HP 12%'), ('hp15', 'HP 15%')]
    p_ord = [('Fleet', 'Existing fleet', C['fleet']), ('Ramp_gate', 'Ramp (gate raw)', C['inject']), ('Ramp_gross', 'Ramp (common gross)', C['sand'])]
    xc_s2 = np.arange(len(h_ord))
    for k_p, (pk, plab, pcol) in enumerate(p_ord):
        off = (k_p - 1) * 0.26
        for i_h, (hk, _) in enumerate(h_ord):
            mu_c = float(rc_sum[(rc_sum.portfolio == pk) & (rc_sum.heat_mode == hk)]['gain_Mt'].iloc[0])
            pts_c = rc_bw[(rc_bw.portfolio == pk) & (rc_bw.heat_mode == hk)]['gain_Mt'].to_numpy()
            c.bar(i_h + off, mu_c, width=0.23, color=pcol, alpha=0.86, label=plab if i_h == 0 else None, zorder=3)
            c.scatter(i_h + off + rng_s2.uniform(-0.055, 0.055, len(pts_c)), pts_c, s=9.5,
                      facecolor='white', edgecolor=INK, lw=0.45, zorder=5)
            c.text(i_h + off, pts_c.max() + 10.0, f'{mu_c:.0f}', fontsize=7.0, ha='center', va='bottom', color=pcol, weight='bold')
    c.set_xticks(xc_s2, [x[1] for x in h_ord])
    c.set_ylim(0, 560)
    c.set_ylabel('2028–2035 extra abatement\n(Mt CO$_2$e, n = 8)')
    c.legend(loc='lower center', bbox_to_anchor=(0.50, 1.02), ncol=3, fontsize=7.0, handlelength=0.95, columnspacing=1.0)
    grid(c)

    # d & e: K delivery-retention x unburned-CH4 share heatmaps (Central_gate, self15, additional_to_lambda)
    msub = msum[(msum['mode'] == 'self15') & (msum['lambda_interpretation'] == 'additional_to_lambda')].copy()
    rets = [0.96, 0.985, 0.99, 0.995, 1.0]
    shs = [0.0, 0.1, 0.25, 0.5, 1.0]
    m100 = msub.pivot(index='grid_retention', columns='unburned_share_of_shrinkage', values='gap').loc[rets, shs]
    m20 = msub.pivot(index='grid_retention', columns='unburned_share_of_shrinkage', values='gap20').loc[rets, shs]
    norm_m = colors.TwoSlopeNorm(vmin=-0.12, vcenter=0.0, vmax=0.20)
    im_m = None
    for ax_m, mat_m, tag_m in [(d_ax, m100, 'GWP$_{100}$'), (e, m20, 'GWP$_{20}$')]:
        im_m = ax_m.imshow(mat_m.to_numpy(), cmap=DIV, norm=norm_m, aspect='auto')
        for ri in range(len(rets)):
            for ci in range(len(shs)):
                val = float(mat_m.iloc[ri, ci])
                txt_col = 'white' if (val > 0.115 or val < -0.055) else INK
                ax_m.text(ci, ri, f'{val:+.3f}', ha='center', va='center', fontsize=7.0, color=txt_col,
                          weight='bold' if val < 0 else 'normal')
        ax_m.set_xticks(range(len(shs)), ['0%', '10%', '25%', '50%', '100%'])
        ax_m.set_yticks(range(len(rets)), ['96%', '98.5%', '99%', '99.5%', '100%'])
        ax_m.set_xlabel(f'Unburned CH$_4$ share of shrinkage ({tag_m})')
        ax_m.tick_params(length=0)
    d_ax.set_ylabel('Grid-delivery retention')
    cb_m = f.colorbar(im_m, cax=cb_ax)
    cb_m.set_label('Grid minus power (t CO$_2$e MWh$^{-1}$)', fontsize=7.0)
    cb_m.ax.tick_params(labelsize=7.0)

    finish(f, [a, b, c, d_ax, e], 'figS3_heat_methane_boundaries')


def s3_imports_economics():
    """Supplementary Fig. S3: 46-zone 36-weather gas-linked imports, multi-lens Route 1 valuation, and sunk-CHP incremental route choice."""
    imp_bw = read57('import_pricing_by_weather')
    pe = read57('power_economics_summary')
    inc = read57('incremental_route_choice_summary')

    f = fig(142)
    a = ax(f, 15.0, 9.0, 72.0, 52.0)
    b = ax(f, 106.5, 9.0, 72.0, 52.0)
    c = ax(f, 15.0, 82.0, 44.0, 46.0)
    d_ax = ax(f, 75.5, 82.0, 46.5, 46.0)
    e = ax(f, 138.0, 82.0, 41.0, 46.0)

    # a & b: 46-zone 36-weather flat vs gas-linked imports (D and A)
    rep8 = imp_bw[imp_bw.representative8 == True]
    oth28 = imp_bw[imp_bw.representative8 == False]
    a.plot([0.07, 0.24], [0.07, 0.24], color=GREY, ls='--', lw=0.8, zorder=1)
    a.scatter(oth28.flat_D, oth28.linked_D, s=16, color='#7D8B99', alpha=0.82, lw=0, label='Other 28 yr', zorder=3)
    a.scatter(rep8.flat_D, rep8.linked_D, s=22, marker='s', color=C['blue'], edgecolor='white', lw=0.45, label='Rep. 8 yr', zorder=4)
    a.text(0.96, 0.06, f"Mean D:\n{imp_bw.flat_D.mean():.3f} → {imp_bw.linked_D.mean():.3f}",
           transform=a.transAxes, fontsize=7.0, ha='right', va='bottom', weight='bold', color=INK,
           bbox=dict(facecolor='white', edgecolor=GRID, lw=0.5, pad=0.35))
    a.set_xlim(0.072, 0.236); a.set_ylim(0.072, 0.236)
    a.set_xlabel('Flat 100 EUR MWh$^{-1}$ imports: D (MWh MWh$^{-1}$)')
    a.set_ylabel('Gas-linked imports: D\n(MWh MWh$^{-1}$)')
    a.legend(loc='upper left', fontsize=7.0, handletextpad=0.2)
    grid(a)

    b.axhspan(-0.032, 0.0, facecolor='#FBEAE7', alpha=0.38, zorder=0)
    b.axhline(0.0, color=INK, lw=0.7, zorder=2)
    b.axvline(0.0, color=INK, lw=0.7, zorder=2)
    b.plot([-0.032, 0.010], [-0.032, 0.010], color=GREY, ls='--', lw=0.8, zorder=1)
    b.scatter(oth28.flat_A, oth28.linked_A, s=16, color='#7D8B99', alpha=0.82, lw=0, zorder=3)
    b.scatter(rep8.flat_A, rep8.linked_A, s=22, marker='s', color=C['blue'], edgecolor='white', lw=0.45, zorder=4)
    pos_w = imp_bw[imp_bw.linked_A >= 0.0]
    b.scatter(pos_w.flat_A, pos_w.linked_A, s=24, color=C['inject'], edgecolor=INK, lw=0.5, zorder=5)
    off_w = {32: (0.002, 0.0025), 25: (-0.0065, 0.003), 19: (0.0018, -0.0028)}
    for r_w in pos_w.itertuples():
        dx_w, dy_w = off_w.get(int(r_w.weather), (0.002, 0.002))
        b.annotate(f'WS{int(r_w.weather):02d}', xy=(r_w.flat_A, r_w.linked_A),
                   xytext=(r_w.flat_A + dx_w, r_w.linked_A + dy_w), fontsize=7.0, weight='bold', color='#125C55',
                   arrowprops=dict(arrowstyle='-', lw=0.5, color='#125C55'), zorder=6)
    n_neg_l = int((imp_bw.linked_A < 0).sum())
    b.text(0.96, 0.06, f"Mean A: {imp_bw.flat_A.mean():+.4f} → {imp_bw.linked_A.mean():+.4f}\nNet warming: {n_neg_l}/36 yr",
           transform=b.transAxes, fontsize=7.0, ha='right', va='bottom', weight='bold', color=C['power'],
           bbox=dict(facecolor='white', edgecolor=GRID, lw=0.5, pad=0.35))
    b.set_xlim(-0.032, 0.011); b.set_ylim(-0.032, 0.011)
    b.set_xlabel('Flat 100 EUR MWh$^{-1}$ imports: A (t CO$_2$e MWh$^{-1}$)')
    b.set_ylabel('Gas-linked imports: A\n(t CO$_2$e MWh$^{-1}$)')
    grid(b)

    # c: LP system value breakdown (ex-ETS, Central_gate, new_engine, n=8)
    pe_cg = pe[(pe.portfolio == 'Central_gate') & (pe.asset == 'new_engine')]
    pe_res = pe_cg[pe_cg.valuation == 'resource_cost_only_ex_ETS'].set_index('year').loc[YEARS]
    pe_sys = pe_cg[pe_cg.valuation == 'system_ex_ETS_ex_scarcity'].set_index('year').loc[YEARS]
    pe_sca = pe_cg[pe_cg.valuation == 'system_ex_ETS_with_scarcity'].set_index('year').loc[YEARS]
    pe_whs = pe_cg[pe_cg.valuation == 'wholesale_revenue_including_scarcity'].set_index('year').loc[YEARS]
    xc_e = np.arange(4)
    v_res = pe_res['value'].to_numpy()
    v_flx = pe_sys['flex_utility_gain'].to_numpy()
    v_ens = pe_sys['scarcity_value'].to_numpy()
    c.bar(xc_e, v_res, width=0.56, color=C['blue'], label='Resource costs')
    c.bar(xc_e, v_flx, bottom=v_res, width=0.56, color=C['teal'], label='Flex-load utility')
    c.bar(xc_e, v_ens, bottom=v_res + v_flx, width=0.56, color=C['sand'], label='Scarcity penalty')
    c.set_xticks(xc_e, ["'28", "'30", "'33", "'35"])
    c.set_ylim(0, 86)
    c.set_xlabel('Target year')
    c.set_ylabel('LP system value, ex-ETS\n(EUR$_{2024}$ MWh$^{-1}$ raw)')
    c.legend(loc='upper left', fontsize=7.0, handlelength=0.8, labelspacing=0.14)
    grid(c)

    # d: Power net cost under 4 valuation lenses
    d_ax.plot(YEARS, pe_sys['matched_fuel_only_net_cost'].to_numpy(), color=MUTED, ls='--', lw=1.1, label='Fuel-only (n=8)')
    d_ax.plot(YEARS, pe_sys['net_cost'].to_numpy(), color=C['blue'], marker='o', ms=3.2, lw=1.4, label='System, no scarcity')
    d_ax.plot(YEARS, pe_whs['net_cost'].to_numpy(), color=C['teal'], marker='^', ms=3.2, lw=1.25, label='Wholesale revenue')
    d_ax.plot(YEARS, pe_sca['net_cost'].to_numpy(), color=C['sand'], marker='s', ms=3.0, lw=1.25, label='System, incl. scarcity')
    d_ax.axhline(0, color=INK, lw=0.55)
    d_ax.set_ylim(-3, 120)
    yearaxis(d_ax, short=True)
    d_ax.set_ylabel('Power net cost\n(EUR$_{2024}$ MWh$^{-1}$ raw)')
    d_ax.legend(loc='upper right', fontsize=7.0, handlelength=0.95, labelspacing=0.14)
    grid(d_ax)

    # e: 2035 Fleet incremental route-choice abatement cost across engine capital boundaries
    inc_sub = inc[(inc.portfolio == 'Fleet') & (inc.year == 2035) & (inc.rural_fee_per_CH4 == 0)]
    ast_ord = [
        ('existing_sunk_engine', 'Sunk\nengine'),
        ('retrofit_10pct_10yr', '10%\nretrofit'),
        ('retrofit_25pct_10yr', '25%\nretrofit'),
        ('new_engine', 'New\nengine'),
    ]
    xe_i = np.arange(len(ast_ord))
    for k_h, (hm, hlab, hcol) in enumerate([('self15', 'Fuel 15%', '#2B5B84'), ('hp15', 'HP 15%', C['inject'])]):
        vals_i = [float(inc_sub[(inc_sub.asset == ak) & (inc_sub.heat_mode == hm)]['incremental_cost_per_t'].iloc[0]) for ak, _ in ast_ord]
        off_i = (k_h - 0.5) * 0.36
        e.bar(xe_i + off_i, vals_i, width=0.33, color=hcol, alpha=0.88, label=hlab, zorder=3)
        for xi_v, vv in zip(xe_i + off_i, vals_i):
            e.text(xi_v, vv + 3.0, f'{vv:.0f}', fontsize=7.0, ha='center', va='bottom', color=hcol, weight='bold')
    e.axhline(202.0, color=INK, ls='-.', lw=0.95, zorder=4)
    e.text(3.42, 194.0, '2035 ETS: 202', fontsize=7.0, ha='right', va='top', color=INK, weight='bold')
    e.set_xticks(xe_i, [x[1] for x in ast_ord])
    e.set_ylim(0, 224)
    e.set_ylabel('Incremental switch cost\n(EUR$_{2024}$ t$^{-1}$ CO$_2$e)')
    e.legend(loc='center right', bbox_to_anchor=(1.0, 0.62), fontsize=7.0, handlelength=0.85)
    grid(e)

    finish(f, [a, b, c, d_ax, e], 'figS2_imports_economics')


if __name__ == '__main__':
    jobs = {
        '1': ed1_system_resources, '2': ed2_weather_methane, '3': ed3_flexible_reserve,
        '4': ed4_temporal_prices, '5': ed5_factorial, '6': ed6_robustness,
        '7': ed7_country_spillover, '8': ed8_de_it_sites, '9': ed9_product_boundaries,
        '10': ed10_costs_pathways, '11': s1_legacy_adequacy,
        '12': s2_heat_methane_boundaries, '13': s3_imports_economics,
    }
    for k in sys.argv[1:] or jobs:
        jobs[k]()
