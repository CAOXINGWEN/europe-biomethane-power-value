"""Publication-grade 8-panel Nature Portfolio main figures for manuscript v20_en (Europe-30 / 46-zone reconstruction).
Strict compliance with AGENTS.md:
- ZERO lollipop charts
- Descriptive panel titles belong in captions ONLY; retain panel letters, axis labels, legends, and >= 7 pt annotations inside figures
- Varied evidence-tailored visual encodings across Figs. 1-4
"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from scipy.interpolate import PchipInterpolator
from matplotlib import colors
from matplotlib.patches import Rectangle, Patch, FancyBboxPatch, PathPatch, Wedge, Circle
from matplotlib.path import Path as MplPath
from style_v22_en import (
    plt, fig, ax, label, grid, yearaxis, band, laea, countrymap, export, read, read_json,
    C, YC, YC_WARM, SEQ, BLUE, WARM, DIV, INK, MUTED, GREY, GRID, MM, ribbon
)

YEARS = [2028, 2030, 2033, 2035]
RHO = 0.072
GWP100_BIO = 27.0
GWP20_BIO = 79.7
GAS_EF100 = 0.243023076
HEAT_COEF = 0.488 * GAS_EF100 / 0.90


def _bezier_band(ax_obj, x0, x1, y0_bot, y0_top, y1_bot, y1_top, color, alpha=0.82, z=2, ec='none', lw=0.0):
    xm = 0.5 * (x0 + x1)
    verts = [
        (x0, y0_top),
        (xm, y0_top), (xm, y1_top), (x1, y1_top),
        (x1, y1_bot),
        (xm, y1_bot), (xm, y0_bot), (x0, y0_bot),
        (x0, y0_top),
    ]
    codes = [
        MplPath.MOVETO,
        MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
        MplPath.LINETO,
        MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
        MplPath.CLOSEPOLY,
    ]
    ax_obj.add_patch(PathPatch(MplPath(verts, codes), facecolor=color, edgecolor=ec, lw=lw, alpha=alpha, zorder=z))


def _node_bar(ax_obj, x, y_bot, y_top, w, color, z=5, ec='white', lw=0.6):
    ax_obj.add_patch(FancyBboxPatch(
        (x, y_bot), w, y_top - y_bot,
        boxstyle='round,pad=0.0,rounding_size=0.045',
        facecolor=color, edgecolor=ec, lw=lw, zorder=z
    ))


def _interp_crossing(xs_arr, ys_arr, target):
    for i in range(len(xs_arr) - 1):
        y0, y1 = float(ys_arr[i]), float(ys_arr[i + 1])
        if (y0 - target) * (y1 - target) <= 0 and abs(y1 - y0) > 1e-12:
            t = (target - y0) / (y1 - y0)
            return float(xs_arr[i] + t * (xs_arr[i + 1] - xs_arr[i]))
    return None


def fig1_trajectory():
    pbw = read('portfolios_by_weather')
    ps = read('portfolio_trajectory_summary')
    ci_df = read('central_paired_intervals')
    lca = read_json('feedstock_lca_parameters_v39.json')

    dc = pbw[pbw.tag == 'Central'].copy()
    pc = ps[ps.tag == 'Central'].set_index('year').loc[YEARS]
    pfl = ps[ps.tag == 'Fleet'].set_index('year').loc[YEARS]
    pfw = ps[ps.tag == 'Legacy15_FoodWaste'].set_index('year').loc[YEARS]

    f = fig(184)
    # Row 1: a (System-boundary & conversion cascade), b (36-weather raincloud + Fleet/FW overlays), c (cascading waterfall)
    a = ax(f, 1.5, 6.0, 60.5, 45.5)
    b = ax(f, 72, 6.5, 58, 44.5)
    c = ax(f, 143, 6.5, 35, 44.5)
    # Row 2: d (carrier-resolved fossil stream + coal inset), e (pathway opportunity chasm), f (split-density ridgelines)
    d_ax = ax(f, 13, 68.5, 41, 43.5)
    e = ax(f, 67, 68.5, 60, 43.5)
    f_ax = ax(f, 139, 68.5, 39, 43.5)
    # Row 3: g (methane-tolerance regime cliffs + 2035 inset), h (continental 447 TWh supply vs displacement scissors)
    g = ax(f, 13, 129.5, 82, 43.5)
    h = ax(f, 109, 129.5, 69, 43.5)

    xs_yr = np.array(YEARS, float)
    xf_yr = np.linspace(2028, 2035, 160)

    # =========================================================================
    # --- a: Editorial System-Boundary & Quantitative Pathway Cascade ---
    # =========================================================================
    a.set_xlim(0.0, 106.5)
    a.set_ylim(-2.0, 82.5)
    a.axis('off')
    d28 = float(pc.loc[2028, 'D_mean'])
    d35 = float(pc.loc[2035, 'D_mean'])
    k_raw = 0.9408
    dsl = k_raw * (0.6603 / 0.8299)  # K=0.9408 * JEC v5 CNG-vs-diesel parity (~0.749 per MWh_raw)

    # Top column headers
    a.text(8.1, 81.8, 'Plant gate', fontsize=7.0, weight='bold', color=MUTED, ha='center', va='top')
    a.text(40.8, 81.8, 'Conversion & use', fontsize=7.0, weight='bold', color=MUTED, ha='center', va='top')
    a.text(83.5, 81.8, 'Fossil displaced', fontsize=7.0, weight='bold', color=MUTED, ha='center', va='top')

    # Dashed system-boundary container around conversion & substitution stages
    a.add_patch(FancyBboxPatch(
        (19.4, 11.2), 86.5, 64.5,
        boxstyle='round,pad=0.0,rounding_size=2.2',
        facecolor='#FAFBFD', edgecolor='#CBD5E1', lw=0.6, ls='--', zorder=0
    ))

    # Left unified 1.0 MWh Plant-Gate Raw Biogas origin hub
    a.add_patch(FancyBboxPatch(
        (0.5, 17.5), 15.2, 51.5,
        boxstyle='round,pad=0.0,rounding_size=2.3',
        facecolor='#F1F5F9', edgecolor='#94A3B8', lw=0.75, zorder=2
    ))
    a.add_patch(FancyBboxPatch(
        (0.5, 17.5), 15.2, 2.1,
        boxstyle='round,pad=0.0,rounding_size=0.8',
        facecolor='#64748B', edgecolor='none', zorder=3
    ))
    # Minimalist vector anaerobic digester dome icon inside hub
    a.add_patch(Rectangle((4.3, 55.0), 7.6, 5.0, facecolor='#CBD5E1', edgecolor='#475569', lw=0.65, zorder=3))
    a.add_patch(Wedge((8.1, 60.0), 3.8, 0, 180, facecolor='#99D5C9', edgecolor='#1F9E89', lw=0.7, zorder=4))
    a.plot([4.1, 12.1], [60.0, 60.0], color='#475569', lw=0.6, zorder=5)
    a.plot([8.1, 8.1, 10.6], [63.8, 65.4, 65.4], color='#1F9E89', lw=0.7, zorder=4)

    a.text(8.1, 47.0, '1.0', fontsize=8.4, weight='bold', color=INK, ha='center', va='center', zorder=5)
    a.text(8.1, 39.6, 'MWh', fontsize=7.2, weight='bold', color=INK, ha='center', va='center', zorder=5)
    a.text(8.1, 29.0, 'Raw\nbiogas', fontsize=7.0, color=MUTED, ha='center', va='center', linespacing=1.05, zorder=5)

    # Smooth cubic-Bezier branching flows from Plant Gate hub into the 3 pathway cards
    card_specs = [
        (65.0, 47.2, C['power'],  '#FDF5F4', '#EABFB9', '#992F24', 'On-site engine', '$\\eta_e$=40% · 0.4 MWh$_e$'),
        (43.4, 43.4, C['inject'], '#F1FAF8', '#A7DFD4', '#116A5B', 'Grid upgrading', '$K$=0.94 · 1:1 gas'),
        (21.8, 39.6, C['truck'],  '#F2F7FB', '#B3CDE0', '#24526B', 'CNG freight',    'vs road diesel'),
    ]
    for yc_card, y_hub_out, col_acc, bg_card, ec_card, txt_col, title_s, sub_s in card_specs:
        xm_b = 18.5
        p_bez = MplPath(
            [(15.7, y_hub_out), (xm_b, y_hub_out), (xm_b - 0.4, yc_card), (21.2, yc_card)],
            [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4]
        )
        a.add_patch(PathPatch(p_bez, facecolor='none', edgecolor=col_acc, lw=1.25, alpha=0.82, zorder=2))
        a.scatter([15.7], [y_hub_out], s=8, color=col_acc, edgecolor='white', lw=0.35, zorder=4)
        # Editorial rounded pathway card with crisp left accent bar
        ch = 16.0
        a.add_patch(FancyBboxPatch(
            (21.2, yc_card - ch / 2), 40.4, ch,
            boxstyle='round,pad=0.0,rounding_size=1.8',
            facecolor=bg_card, edgecolor=ec_card, lw=0.65, zorder=3
        ))
        a.add_patch(FancyBboxPatch(
            (21.2, yc_card - ch / 2), 2.0, ch,
            boxstyle='round,pad=0.0,rounding_size=0.8',
            facecolor=col_acc, edgecolor='none', zorder=4
        ))
        a.text(24.2, yc_card + 3.2, title_s, fontsize=7.0, weight='bold', color=txt_col, ha='left', va='center', zorder=5)
        a.text(24.2, yc_card - 3.4, sub_s, fontsize=7.0, color=MUTED, ha='left', va='center', zorder=5)
        # Connector from card to quantitative displacement gauge
        a.plot([61.6, 64.6], [yc_card, yc_card], color=col_acc, lw=0.85, alpha=0.75, zorder=2)

    # Right quantitative Fossil-Displacement Gauge (shared 0.0 -> 1.0 MWh horizontal scale)
    gx0 = 64.6
    gw_unit = 33.2  # 1.00 MWh width
    for frac_g in (0.5, 1.0):
        xg = gx0 + frac_g * gw_unit
        a.plot([xg, xg], [12.5, 73.8], color='#E2E8F0', lw=0.5, ls=':', zorder=1)
    a.plot([gx0, gx0], [12.5, 74.0], color='#64748B', lw=0.7, zorder=4)
    a.plot([gx0, gx0 + gw_unit], [12.5, 12.5], color='#64748B', lw=0.6, zorder=4)
    for frac_g, lab_g in [(0.0, '0'), (0.5, '0.5'), (1.0, '1.0')]:
        xg = gx0 + frac_g * gw_unit
        a.plot([xg, xg], [11.2, 12.5], color='#64748B', lw=0.55, zorder=4)
        a.text(xg, 10.3, lab_g, fontsize=7.0, color=MUTED, ha='center', va='top')
    a.text(gx0 + 0.5 * gw_unit, -1.2, 'MWh / MWh raw', fontsize=7.0, color=MUTED, ha='center', va='bottom')

    # Route 1 bars: 2028 (0.46) eroding to 2035 (0.13, -73%)
    yc1 = 65.0
    w28 = d28 * gw_unit
    w35 = d35 * gw_unit
    a.add_patch(Rectangle((gx0, yc1 + 1.0), w28, 5.4, facecolor='#F2B8AF', edgecolor=C['power'], lw=0.65, ls='--', zorder=3))
    a.add_patch(Rectangle((gx0, yc1 - 6.2), w35, 5.6, facecolor='#9E2F23', edgecolor='none', zorder=4))
    a.text(gx0 + w28 + 1.0, yc1 + 3.7, f"'28: {d28:.2f}", fontsize=7.0, color='#A84336', ha='left', va='center', zorder=5)
    a.text(gx0 + w35 + 1.0, yc1 - 3.5, f"'35: {d35:.2f} (−73%)", fontsize=7.0, weight='bold', color='#8F281E', ha='left', va='center', zorder=5)

    # Route 2 bar: Gas grid 0.94 MWh
    yc2 = 43.4
    wg = k_raw * gw_unit
    a.add_patch(FancyBboxPatch(
        (gx0, yc2 - 4.7), wg, 9.4,
        boxstyle='round,pad=0.0,rounding_size=1.0',
        facecolor=C['inject'], edgecolor='#126E5F', lw=0.55, zorder=3
    ))
    a.text(gx0 + 0.5 * wg, yc2, f'{k_raw:.2f} gas', fontsize=7.0, weight='bold', color='white', ha='center', va='center', zorder=5)

    # Route 3 bar: CNG freight 0.75 MWh diesel
    yc3 = 21.8
    wd = dsl * gw_unit
    a.add_patch(FancyBboxPatch(
        (gx0, yc3 - 4.7), wd, 9.4,
        boxstyle='round,pad=0.0,rounding_size=1.0',
        facecolor=C['truck'], edgecolor='#23536D', lw=0.55, zorder=3
    ))
    a.text(gx0 + 0.5 * wd, yc3, f'{dsl:.2f} diesel', fontsize=7.0, weight='bold', color='white', ha='center', va='center', zorder=5)

    # =========================================================================
    # --- b: 36-weather raincloud (Europe-30 Central AD) + Fleet & FoodWaste ---
    # =========================================================================
    wide = dc.pivot(index='weather', columns='year', values='D')
    order = wide[2028].rank(method='first').astype(int)
    off = {w: -0.58 + 0.40 * (rk - 1) / 35.0 for w, rk in order.items()}
    for w in wide.index:
        b.plot([y + off[w] for y in YEARS], [wide.loc[w, y] for y in YEARS], color=GREY, lw=0.38, alpha=0.52, zorder=1)
    for y in YEARS:
        v = wide[y].to_numpy()
        b.scatter([y + off[w] for w in wide.index], v, s=8.5, color=YC_WARM[y], edgecolor='white', lw=0.28, zorder=3)
        kde = gaussian_kde(v)
        gy = np.linspace(max(0.0, v.min() - 0.015), v.max() + 0.015, 120)
        dens = kde(gy)
        dens = dens / dens.max() * 0.58
        b.fill_betweenx(gy, y + 0.06, y + 0.06 + dens, color=YC_WARM[y], alpha=0.50, lw=0, zorder=2)
        b.plot([y + 0.06, y + 0.06], [gy.min(), gy.max()], color=YC_WARM[y], lw=0.6, zorder=2)
        mu = v.mean()
        b.plot([y + 0.06, y + 0.06 + 0.58], [mu, mu], color=INK, lw=1.1, zorder=4)
        b.text(y + 0.68, mu + (0.012 if y in (2028, 2030) else 0.0), f'{mu:.3f}', fontsize=7.0,
               va='center', ha='left', weight='bold', color=INK,
               bbox=dict(facecolor='white', edgecolor='none', alpha=0.88, pad=0.35), zorder=6)

    # Overlay Legacy Food Waste (7.8 TWh_raw) and Existing Biogas Fleet (162 TWh_raw) trajectories for scale contrast
    b.plot(YEARS, pfw['D_mean'].to_numpy(), color=C['foodwaste'], ls='--', lw=1.15, marker='^', ms=3.2,
           mfc='white', mec=C['foodwaste'], mew=0.9, label='Food waste (7.8 TWh)', zorder=5)
    b.plot(YEARS, pfl['D_mean'].to_numpy(), color=C['fleet'], ls=':', lw=1.25, marker='s', ms=3.0,
           mfc='white', mec=C['fleet'], mew=0.9, label='Biogas fleet (162 TWh)', zorder=5)

    rel_drop_pct = 100.0 * (d35 - d28) / d28
    b.axhline(k_raw, color=C['inject'], lw=1.0, ls='--', zorder=1)
    b.text(2027.1, k_raw + 0.025, f'Gas grid: {k_raw:.2f} MWh fossil gas', fontsize=7.0, color=C['inject'], va='bottom', ha='left')
    b.text(2027.1, 0.025, f'36/36 yr decline ({rel_drop_pct:.1f}%)', fontsize=7.0, color=MUTED, va='bottom', ha='left')
    b.legend(loc='upper right', bbox_to_anchor=(1.0, 0.85), fontsize=7.0, handlelength=1.2, labelspacing=0.16)
    b.set_xlim(2026.9, 2037.1)
    b.set_ylim(0.0, 1.10)
    b.set_xticks(YEARS)
    b.set_xlabel('Target year')
    b.set_ylabel('Fossil fuel displaced\n(MWh MWh$^{-1}$ raw biogas)')
    grid(b)

    # =========================================================================
    # --- c: Cascading cumulative erosion waterfall (Central AD, 36 weathers) ---
    # =========================================================================
    steps = [(2028, 2030), (2030, 2033), (2033, 2035), (2028, 2035)]
    step_vecs = [(wide[y1] - wide[y0]).to_numpy() for y0, y1 in steps]
    step_means = [float(v.mean()) for v in step_vecs]
    tot_mean = step_means[3]

    starts = [0.0, step_means[0], step_means[0] + step_means[1], 0.0]
    ends = [step_means[0], step_means[0] + step_means[1], tot_mean, tot_mean]
    bar_cols = [YC_WARM[2030], YC_WARM[2033], YC_WARM[2035], '#7F2E24']
    bw = 0.56
    rng_c = np.random.default_rng(18)

    for i in range(3):
        c.plot([i + bw / 2, i + 1 - bw / 2], [ends[i], ends[i]], color=MUTED, lw=0.65, ls='--', zorder=1)

    ymin_pts = min((starts[i] + step_vecs[i]).min() for i in range(4))
    for i in range(4):
        top_y, bot_y = starts[i], ends[i]
        h_bar = bot_y - top_y
        c.bar(i, h_bar, bottom=top_y, width=bw, color=bar_cols[i],
              alpha=0.90 if i == 3 else 0.78, edgecolor='white', lw=0.5, zorder=2)
        pts = starts[i] + step_vecs[i]
        jx = i + rng_c.uniform(-0.14, 0.14, len(pts))
        c.scatter(jx, pts, s=6.5, color=INK if i == 3 else bar_cols[i],
                  edgecolor='white', lw=0.22, alpha=0.82, zorder=4)
        c.plot([i, i], [pts.min(), pts.max()], color=INK, lw=0.8, zorder=3)
        c.plot([i - 0.10, i + 0.10], [pts.min(), pts.min()], color=INK, lw=0.7, zorder=3)
        c.plot([i - 0.10, i + 0.10], [pts.max(), pts.max()], color=INK, lw=0.7, zorder=3)
        if i < 3:
            pct = 100.0 * step_means[i] / tot_mean
            if abs(h_bar) > 0.055:
                c.text(i, 0.5 * (top_y + bot_y), f'{pct:.0f}%', fontsize=7.0, weight='bold',
                       color=INK if i == 2 else 'white', ha='center', va='center', zorder=5)
            else:
                c.text(i, top_y + 0.010, f'{pct:.0f}%', fontsize=7.0, weight='bold',
                       color=MUTED, ha='center', va='bottom', zorder=5)
            c.text(i, pts.min() - 0.012, f'{step_means[i]:.2f}'.replace('-', '−'), fontsize=7.0, weight='bold',
                   color=INK, ha='center', va='top', zorder=5)
        else:
            c.text(i, 0.5 * tot_mean, f'{rel_drop_pct:.1f}%'.replace('-', '−'), fontsize=7.0, weight='bold', color='white',
                   ha='center', va='center', rotation=90, zorder=5)
            c.text(i, pts.min() - 0.012, f'{tot_mean:.2f}'.replace('-', '−'), fontsize=7.0, weight='bold',
                   color='#7F2E24', ha='center', va='top', zorder=5)

    c.axhline(0, color=INK, lw=0.75, zorder=3)
    c.set_xticks(range(4), ["'28→\n'30", "'30→\n'33", "'33→\n'35", 'Total\n28–35'])
    c.set_xlabel('Horizon interval')
    c.set_ylabel('Cumulative ΔD (MWh MWh$^{-1}$)')
    c.set_xlim(-0.58, 3.58)
    c.set_ylim(ymin_pts - 0.085, 0.04)
    grid(c)

    # =========================================================================
    # --- d: Carrier-resolved displaced fossil fuel stream + coal exit inset ---
    # =========================================================================
    carriers = [
        ('Gas', pc['delta_gas_mean'].to_numpy(), '#C95443'),
        ('Lignite', pc['delta_lignite_mean'].to_numpy(), '#7A4935'),
        ('Hard coal', pc['delta_hard_coal_mean'].to_numpy(), '#2F3640'),
        ('Oil', pc['delta_oil_shale_mean'].to_numpy(), '#DF9F45'),
    ]
    tot_env = dc.groupby('year')['D'].agg(['min', 'max']).loc[YEARS]
    base_d = np.zeros_like(xf_yr)
    for cname, cvals, ccol in carriers:
        yy = np.clip(PchipInterpolator(xs_yr, cvals)(xf_yr), 0.0, None)
        d_ax.fill_between(xf_yr, base_d, base_d + yy, color=ccol, alpha=0.88, lw=0, zorder=2, label=cname)
        d_ax.plot(xf_yr, base_d + yy, color='white', lw=0.35, zorder=3)
        base_d = base_d + yy
    lo_f = PchipInterpolator(xs_yr, tot_env['min'].to_numpy())(xf_yr)
    hi_f = PchipInterpolator(xs_yr, tot_env['max'].to_numpy())(xf_yr)
    d_ax.plot(xf_yr, hi_f, color=INK, lw=0.55, ls=':', alpha=0.7, zorder=4)
    d_ax.plot(xf_yr, lo_f, color=INK, lw=0.55, ls=':', alpha=0.7, zorder=4)
    g28_c, g35_c = float(pc.loc[2028, 'delta_gas_mean']), float(pc.loc[2035, 'delta_gas_mean'])
    d_ax.text(2028.25, 0.50 * g28_c, f'Gas\n{g28_c:.2f} → {g35_c:.2f}', fontsize=7.0, color='white',
              weight='bold', va='center', ha='left', linespacing=1.08, zorder=5)
    d_ymax = max(0.58, float(hi_f.max()) * 1.18)
    d_ax.set_xlim(2028, 2035)
    d_ax.set_ylim(0.0, d_ymax)
    yearaxis(d_ax, short=True)
    d_ax.set_ylabel('Displaced fossil fuel\n(MWh MWh$^{-1}$)')
    d_ax.legend(loc='lower left', bbox_to_anchor=(-0.05, 1.005), ncol=2, fontsize=7.0, handlelength=0.85, columnspacing=0.75, labelspacing=0.14)
    grid(d_ax)

    ins = d_ax.inset_axes([0.48, 0.50, 0.49, 0.46])
    ins.set_facecolor('#FAFBFD')
    for sp_side in ('top', 'right'):
        ins.spines[sp_side].set_visible(False)
    ins.spines['left'].set_linewidth(0.45)
    ins.spines['bottom'].set_linewidth(0.45)
    xi_c = np.arange(4)
    bot_c = np.zeros(4)
    for _, cvals, ccol in carriers[1:]:
        ins.bar(xi_c, cvals * 1000.0, bottom=bot_c, width=0.56, color=ccol, alpha=0.92, edgecolor='white', lw=0.25)
        bot_c = bot_c + cvals * 1000.0
    ins.text(0, bot_c[0] + 2.5, f'{bot_c[0]:.0f}', fontsize=7.0, ha='center', va='bottom', weight='bold')
    ins.text(3, bot_c[3] + 2.5, f'{bot_c[3]:.0f}' if bot_c[3] >= 1.0 else '<1', fontsize=7.0, ha='center', va='bottom', color=MUTED)
    ins.set_xticks(xi_c, ["'28", "'30", "'33", "'35"])
    ins_top = max(80.0, float(bot_c.max()) * 1.32)
    ins.set_ylim(0, ins_top)
    ins.tick_params(labelsize=7.0, length=1.6, pad=1.2)
    ins.text(0.98, 0.94, 'Coal & oil\n(kWh MWh$^{-1}$)', transform=ins.transAxes, fontsize=7.0, ha='right', va='top', color=MUTED, linespacing=1.02)

    # =========================================================================
    # --- e: Pathway net abatement & widening continental opportunity chasm ---
    # =========================================================================
    e.axhspan(-0.048, 0.0, color='#FDF0EE', lw=0, zorder=0)
    e.text(2027.85, -0.041, 'Net warming (< 0)', fontsize=7.0, color='#B43B2E', va='bottom', ha='left')

    y_grid_f = PchipInterpolator(xs_yr, pc['net_grid_GWP100_mean'].to_numpy())(xf_yr)
    y_site_f = PchipInterpolator(xs_yr, pc['net_site_GWP100_mean'].to_numpy())(xf_yr)
    e.fill_between(xf_yr, y_site_f, y_grid_f, color='#E4F3EF', alpha=0.62, lw=0, zorder=1)

    g28_lo, g28_hi = float(pc.loc[2028, 'net_site_GWP100_mean']), float(pc.loc[2028, 'net_grid_GWP100_mean'])
    g35_lo, g35_hi = float(pc.loc[2035, 'net_site_GWP100_mean']), float(pc.loc[2035, 'net_grid_GWP100_mean'])
    gap28 = g28_hi - g28_lo
    gap35 = g35_hi - g35_lo
    e.annotate('', xy=(2028.25, g28_hi - 0.004), xytext=(2028.25, g28_lo + 0.004),
               arrowprops=dict(arrowstyle='<->', color='#1A7D6D', lw=0.85, mutation_scale=6.0), zorder=4)
    e.text(2028.48, 0.5 * (g28_lo + g28_hi), f'+{gap28:.3f}', fontsize=7.0, color='#146B5C', va='center', ha='left', weight='bold', zorder=5)

    e.annotate('', xy=(2034.72, g35_hi - 0.004), xytext=(2034.72, g35_lo + 0.004),
               arrowprops=dict(arrowstyle='<->', color='#1A7D6D', lw=1.05, mutation_scale=6.5), zorder=4)
    e.text(2034.34, 0.5 * (g35_lo + g35_hi) + 0.015, f'Opportunity\ncost {gap35/gap28:.1f}×\n(+{gap35:.3f})', fontsize=7.0,
           color='#146B5C', va='center', ha='right', weight='bold', linespacing=1.06, zorder=5)

    specs_e = [
        (pc['net_CNG_diesel_GWP100_mean'].to_numpy(), 'CNG / diesel', C['truck'], '-', 1.35, False, None, None),
        (pc['net_grid_GWP100_mean'].to_numpy(), 'Gas grid', C['inject'], '-', 1.85, True, None, None),
        (pfw['net_site_GWP100_mean'].to_numpy(), 'Food-waste power', C['foodwaste'], '--', 1.15, False, None, None),
        (pfl['net_site_GWP100_mean'].to_numpy(), 'Biogas fleet', C['fleet'], ':', 1.25, False, None, None),
        (pc['net_site_GWP100_mean'].to_numpy(), 'Central AD power', C['power'], '-', 1.85, True,
         pc['net_site_GWP100_min'].to_numpy(), pc['net_site_GWP100_max'].to_numpy()),
    ]
    # Repel right-side terminal labels dynamically so zero overlap occurs!
    raw_ends = [float(arr[-1]) for arr, *_ in specs_e]
    from style_v22_en import repel
    rep_ends = repel(raw_ends, 0.032)
    # Nudge Food-waste pwr clearly above the zero/curve cluster
    rep_ends[2] = max(rep_ends[2], 0.016)
    rep_ends[3] = min(rep_ends[3], -0.010)
    rep_ends[4] = min(rep_ends[4], rep_ends[3] - 0.028)
    for (arr, lab, col, ls, lw, is_hero, vlo, vhi), y_lbl in zip(specs_e, rep_ends):
        yv = PchipInterpolator(xs_yr, arr)(xf_yr)
        if vlo is not None and vhi is not None:
            e.fill_between(xf_yr, PchipInterpolator(xs_yr, vlo)(xf_yr), PchipInterpolator(xs_yr, vhi)(xf_yr),
                           color=col, alpha=0.16, lw=0, zorder=2)
        e.plot(xf_yr, yv, color=col, ls=ls, lw=lw, zorder=4 if is_hero else 3)
        e.scatter(YEARS[1:3], arr[1:3], s=9, color=col, edgecolor='white', lw=0.35, zorder=5)
        e.scatter([YEARS[0], YEARS[-1]], [arr[0], arr[-1]],
                  s=24 if is_hero else 15, facecolor='white', edgecolor=col, lw=1.25 if is_hero else 1.0, zorder=6)
        if abs(y_lbl - arr[-1]) > 0.004:
            e.plot([2035.14, 2035.48], [arr[-1], y_lbl], color=col, lw=0.55, alpha=0.75, zorder=4)
        e.text(2035.56, y_lbl, lab, fontsize=7.0, color=col, weight='bold' if is_hero else 'normal', va='center', ha='left')

    e.axhline(0, color=INK, lw=0.7, zorder=3)
    e.set_xlim(2027.5, 2041.5)
    e.set_ylim(-0.052, 0.265)
    e.set_xticks(YEARS)
    e.set_xticklabels(["'28", "'30", "'33", "'35"])
    e.set_xlabel('Target year')
    e.set_ylabel('Net abatement\n(t CO$_2$e MWh$^{-1}$ raw biogas)')
    grid(e)

    # =========================================================================
    # --- f: Horizontal split-density ridgelines crossing zero (36 weathers) ---
    # =========================================================================
    vmin_f = min(-0.025, float(dc['net_site_GWP100_25'].min()) - 0.008)
    vmax_f = max(0.095, float(dc['net_site_GWP100_25'].max()) + 0.015)
    f_ax.axvspan(vmin_f - 0.004, 0.0, color='#FDF0EE', lw=0, zorder=0)
    f_ax.axvline(0.0, color=C['red'], ls='--', lw=0.95, zorder=4)

    ridge_ys = [3.0, 2.0, 1.0, 0.0]
    ridge_h = 0.76
    for yr, y0_r in zip(YEARS, ridge_ys):
        v = dc[dc.year == yr]['net_site_GWP100_25'].to_numpy()
        kde = gaussian_kde(v, bw_method=0.45)
        gx = np.linspace(max(vmin_f, v.min() - 0.008), min(vmax_f, v.max() + 0.008), 200)
        dens = kde(gx)
        dens = dens / dens.max() * ridge_h
        col_pos = YC_WARM[yr]
        f_ax.plot([vmin_f, vmax_f], [y0_r, y0_r], color='#CBD5E1', lw=0.5, zorder=1)
        pos_m = gx >= 0.0
        neg_m = gx <= 0.0
        if pos_m.any():
            f_ax.fill_between(gx, y0_r, y0_r + np.where(pos_m, dens, 0.0),
                              where=pos_m, interpolate=True, color=col_pos, alpha=0.68, lw=0, zorder=2)
        if neg_m.any():
            f_ax.fill_between(gx, y0_r, y0_r + np.where(neg_m, dens, 0.0),
                              where=neg_m, interpolate=True, color='#B82E24', alpha=0.84, lw=0, zorder=3)
        f_ax.plot(gx, y0_r + dens, color=INK, lw=0.7, alpha=0.85, zorder=4)
        f_ax.scatter(v, np.full_like(v, y0_r - 0.07), s=4.5,
                     color=np.where(v < 0, '#B82E24', col_pos), alpha=0.78, lw=0, zorder=4)
        mu_r = float(v.mean())
        h_mu = float(kde([mu_r])[0]) / kde(gx).max() * ridge_h
        f_ax.plot([mu_r, mu_r], [y0_r, y0_r + h_mu], color='white', lw=1.6, zorder=5)
        f_ax.plot([mu_r, mu_r], [y0_r, y0_r + h_mu], color=INK, lw=0.85, zorder=6)

        n_neg = int((v < 0).sum())
        if yr == 2035:
            f_ax.text(vmax_f - 0.002, y0_r + 0.42, f'{mu_r:+.3f}\n({n_neg}/36 < 0)', fontsize=7.0, weight='bold',
                      color='#B82E24' if mu_r < 0 else INK, ha='right', va='center', linespacing=1.04)
        elif yr == 2028:
            f_ax.text(vmin_f + 0.003, y0_r + 0.42, f'{mu_r:+.3f}', fontsize=7.0, weight='bold',
                      color=col_pos, ha='left', va='center')
        else:
            f_ax.text(vmax_f - 0.002, y0_r + 0.42, f'{mu_r:+.3f}' + (f' ({n_neg}/36 < 0)' if n_neg > 0 else ''),
                      fontsize=7.0, weight='bold', color='#B82E24' if n_neg >= 18 else col_pos, ha='right', va='center')

    f_ax.set_yticks(ridge_ys, ["'28", "'30", "'33", "'35"])
    f_ax.set_xlim(vmin_f - 0.003, vmax_f + 0.003)
    f_ax.set_ylim(-0.26, 3.96)
    f_ax.set_xlabel('Site-power net abatement\n(t CO$_2$e MWh$^{-1}$)')
    f_ax.set_ylabel('Target year', labelpad=1.8)
    f_ax.spines['left'].set_visible(False)
    f_ax.tick_params(axis='y', length=0, pad=2.5)
    grid(f_ax, axis='x')

    # =========================================================================
    # --- g: Break-even methane tolerance cliffs + 2035 Grid-vs-Site inset ---
    # =========================================================================
    dc_lam = dc.assign(lam100=dc['lambda_zero_GWP100'] * 100.0, lam20=dc['lambda_zero_GWP20'] * 100.0)
    q100 = dc_lam.groupby('year')['lam100'].agg(['mean', 'min', 'max']).loc[YEARS]
    q20 = dc_lam.groupby('year')['lam20'].agg(['mean', 'min', 'max']).loc[YEARS]

    m100 = PchipInterpolator(xs_yr, q100['mean'].to_numpy())(xf_yr)
    lo100 = PchipInterpolator(xs_yr, q100['min'].to_numpy())(xf_yr)
    hi100 = PchipInterpolator(xs_yr, q100['max'].to_numpy())(xf_yr)
    m20 = PchipInterpolator(xs_yr, q20['mean'].to_numpy())(xf_yr)
    lo20 = PchipInterpolator(xs_yr, q20['min'].to_numpy())(xf_yr)
    hi20 = PchipInterpolator(xs_yr, q20['max'].to_numpy())(xf_yr)

    g.axhspan(1.0, 4.2, facecolor='#EDF2F7', edgecolor='#D6E0EA', hatch='////', lw=0.35, alpha=0.58, zorder=0)
    g.axhline(2.5, color=INK, ls='--', lw=0.85, zorder=2)
    g.fill_between(xf_yr, 0.0, m100, color='#F8DDD8', alpha=0.40, lw=0, zorder=1)
    g.fill_between(xf_yr, 0.0, m20, color='#D4E3F0', alpha=0.48, lw=0, zorder=1)
    g.fill_between(xf_yr, lo100, hi100, color=C['power'], alpha=0.18, lw=0, zorder=2)
    g.fill_between(xf_yr, lo20, hi20, color=C['navy'], alpha=0.18, lw=0, zorder=2)
    g.plot(xf_yr, m100, color=C['power'], lw=1.7, label='GWP$_{100}$', zorder=4)
    g.plot(xf_yr, m20, color=C['navy'], lw=1.45, ls='-.', label='GWP$_{20}$', zorder=4)
    g.scatter(YEARS, q100['mean'], s=20, facecolor='white', edgecolor=C['power'], lw=1.15, zorder=5)
    g.scatter(YEARS, q20['mean'], s=18, marker='s', facecolor='white', edgecolor=C['navy'], lw=1.05, zorder=5)

    x_breach = _interp_crossing(xf_yr, m100, 2.5)
    if x_breach is not None:
        g.scatter([x_breach], [2.5], s=32, color='#B82E24', edgecolor='white', lw=0.7, zorder=6)
        g.annotate(f'Crosses 2.5%\n(~{int(round(x_breach))} interp.)', xy=(x_breach - 0.04, 2.58), xytext=(2030.75, 5.15),
                   fontsize=7.0, color='#962E24', weight='bold', ha='center', va='bottom', linespacing=1.02,
                   arrowprops=dict(arrowstyle='-|>', color='#962E24', lw=0.78, connectionstyle='arc3,rad=0.18', mutation_scale=6.5), zorder=6)

    g.text(2028.15, float(q100.loc[2028, 'mean']) + 0.25, f"{q100.loc[2028, 'mean']:.1f}%", fontsize=7.0, weight='bold', color=C['power'], ha='left', va='bottom')
    g.text(2035.12, float(q100.loc[2035, 'mean']) + 0.08, f"{q100.loc[2035, 'mean']:.1f}%", fontsize=7.0, weight='bold', color=C['power'], ha='left', va='bottom')
    g.text(2028.15, float(q20.loc[2028, 'mean']) + 0.18, f"{q20.loc[2028, 'mean']:.1f}%", fontsize=7.0, weight='bold', color=C['navy'], ha='left', va='bottom')
    g.text(2035.12, float(q20.loc[2035, 'mean']), f"{q20.loc[2035, 'mean']:.1f}%", fontsize=7.0, weight='bold', color=C['navy'], ha='left', va='center')
    g.text(2035.72, 4.10, 'Observed: 1.0–4.2%', fontsize=7.0, color=MUTED, ha='right', va='top')
    g.text(2029.0, 2.34, 'Central 2.5%', fontsize=7.0, color=MUTED, ha='left', va='top')

    g_ymax = max(8.2, float(hi100.max()) * 1.18)
    g.set_xlim(2027.7, 2035.95)
    g.set_ylim(0.0, g_ymax)
    yearaxis(g)
    g.set_ylabel('Break-even methane\nintensity (%)')
    g.legend(loc='upper left', bbox_to_anchor=(0.0, 1.02), ncol=2, fontsize=7.0, handlelength=1.4, columnspacing=0.9)
    grid(g)

    # 2035 Grid vs Site tolerance margin inset
    grid_lam100 = float(pc.loc[2035, 'lambda_zero_grid_GWP100_mean']) * 100.0
    grid_lam20 = float((k_raw * (0.243023076 + 0.015) - k_raw * 0.03 * pc.loc[2035, 'MEF_mean']) / (RHO * GWP20_BIO) * 100.0)
    site_lam100 = float(q100.loc[2035, 'mean'])
    site_lam20 = float(q20.loc[2035, 'mean'])
    ratio_margin = grid_lam100 / max(site_lam100, 1e-6)

    g_ins = g.inset_axes([0.60, 0.57, 0.38, 0.40])
    g_ins.set_facecolor('#FAFBFD')
    for sp_side in ('top', 'right'):
        g_ins.spines[sp_side].set_visible(False)
    g_ins.spines['left'].set_linewidth(0.45)
    g_ins.spines['bottom'].set_linewidth(0.45)
    gi_y = np.array([1.12, 0.0])
    g_ins.barh(gi_y + 0.19, [grid_lam100, site_lam100], height=0.30, color=[C['inject'], C['power']], alpha=0.90, edgecolor='white', lw=0.3)
    g_ins.barh(gi_y - 0.19, [grid_lam20, site_lam20], height=0.30, color=[C['inject'], C['navy']], alpha=0.45, edgecolor='white', lw=0.3)
    g_ins.axvline(2.5, color=INK, ls='--', lw=0.65, zorder=3)
    g_ins.text(grid_lam100 + 0.4, 1.31, f'{grid_lam100:.1f}%', fontsize=7.0, weight='bold', color=C['inject'], va='center', ha='left')
    g_ins.text(grid_lam20 + 0.4, 0.93, f'{grid_lam20:.1f}%', fontsize=7.0, color='#146B5C', va='center', ha='left')
    g_ins.text(site_lam100 + 0.5, 0.19, f'{site_lam100:.1f}%', fontsize=7.0, weight='bold', color=C['power'], va='center', ha='left')
    g_ins.text(site_lam20 + 0.5, -0.19, f'{site_lam20:.1f}%', fontsize=7.0, color=C['navy'], va='center', ha='left',
               bbox=dict(facecolor='#FAFBFD', edgecolor='none', pad=0.35), zorder=5)
    g_ins.set_yticks(gi_y, ['Grid', 'Site'])
    g_ins.set_xticks([0, 6, 12])
    g_ins.set_xlim(0, max(19.0, grid_lam100 + 5.8))
    g_ins.set_ylim(-0.52, 1.62)
    g_ins.tick_params(labelsize=7.0, length=1.6, pad=1.2)
    g_ins.text(0.98, 1.03, f'2035 margin ({ratio_margin:.1f}×)', transform=g_ins.transAxes, fontsize=7.0,
               weight='bold', color='#146B5C', ha='right', va='bottom')

    # =========================================================================
    # --- h: Deliverable gas-grid displacement (443->447 TWh) vs site-power fossil displaced ---
    # =========================================================================
    qB = pc['deliverable_biomethane_TWh'].to_numpy()
    qF_m = pc['fossil_displaced_TWh_mean'].to_numpy()
    qF_lo = pc['fossil_displaced_TWh_min'].to_numpy()
    qF_hi = pc['fossil_displaced_TWh_max'].to_numpy()

    b_curve = PchipInterpolator(xs_yr, qB)(xf_yr)
    f_curve = PchipInterpolator(xs_yr, qF_m)(xf_yr)
    f_lo_c = PchipInterpolator(xs_yr, qF_lo)(xf_yr)
    f_hi_c = PchipInterpolator(xs_yr, qF_hi)(xf_yr)

    h.fill_between(xf_yr, 0.0, f_curve, color=C['power'], alpha=0.78, lw=0, zorder=2, label='Site-power fossil displaced')
    h.fill_between(xf_yr, f_lo_c, f_hi_c, color='#8F281E', alpha=0.22, lw=0, zorder=3)
    h.plot(xf_yr, f_lo_c, color='#8F281E', lw=0.55, ls=':', zorder=4)
    h.plot(xf_yr, f_hi_c, color='#8F281E', lw=0.55, ls=':', zorder=4)
    h.plot(xf_yr, f_curve, color='#8F281E', lw=1.65, zorder=5)

    h.fill_between(xf_yr, f_curve, b_curve, facecolor='#D6F0E9', edgecolor='#80C7B7', hatch='///', alpha=0.58, lw=0.35, zorder=1,
                   label='Unrealized gap vs gas grid')
    h.plot(xf_yr, b_curve, color=C['inject'], lw=1.85, zorder=5, label='Europe-30 AD (= gas grid)')

    # REPowerEU 35 bcm (349 TWh) benchmark line
    h.axhline(349.0, color=MUTED, ls=':', lw=0.75, zorder=3)
    h.text(2031.5, 344.0, 'REPowerEU 35 bcm (349 TWh)', fontsize=7.0, color=MUTED, ha='center', va='top')

    h.scatter(YEARS, qB, s=22, facecolor='white', edgecolor=C['inject'], lw=1.2, zorder=6)
    h.scatter(YEARS, qF_m, s=20, facecolor='white', edgecolor='#8F281E', lw=1.15, zorder=6)

    h.text(2028.05, qB[0] + 15.0, f'{qB[0]:.0f}', fontsize=7.0, weight='bold', color='#136B5D', ha='left', va='bottom')
    h.text(2035.02, qB[-1] + 15.0, f'{qB[-1]:.0f} TWh', fontsize=7.0, weight='bold', color='#136B5D', ha='right', va='bottom')
    h.text(2028.12, max(22.0, qF_m[0] * 0.48), f'{qF_m[0]:.0f}', fontsize=7.0, weight='bold', color='white', ha='left', va='center', zorder=6)
    pct_f_chg = 100.0 * (qF_m[-1] - qF_m[0]) / qF_m[0]
    h.text(2034.86, max(16.0, qF_m[-1] * 0.45), f'{qF_m[-1]:.0f} ({pct_f_chg:.0f}%)', fontsize=7.0, weight='bold', color='white', ha='right', va='center', zorder=6)

    lost28_pct = 100.0 * (1.0 - qF_m[0] / qB[0])
    lost35_twh = qB[-1] - qF_m[-1]
    lost35_pct = 100.0 * (1.0 - qF_m[-1] / qB[-1])
    h.annotate('', xy=(2028.35, qB[0] - 8.0), xytext=(2028.35, qF_m[0] + 8.0),
               arrowprops=dict(arrowstyle='<->', color='#146B5C', lw=0.85, mutation_scale=5.8), zorder=6)
    h.text(2028.60, 0.5 * (qB[0] + qF_m[0]) - 22.0, f'{lost28_pct:.0f}%\nlost', fontsize=7.0, color='#146B5C',
           va='center', ha='left', linespacing=1.02, zorder=6)

    h.annotate('', xy=(2034.68, qB[-1] - 8.0), xytext=(2034.68, qF_m[-1] + 8.0),
               arrowprops=dict(arrowstyle='<->', color='#146B5C', lw=1.05, mutation_scale=6.5), zorder=6)
    h.text(2034.34, 0.5 * (qB[-1] + qF_m[-1]) - 36.0, f'{lost35_twh:.0f} TWh\n({lost35_pct:.0f}% lost)', fontsize=7.0, weight='bold',
           color='#136B5D', va='center', ha='right', linespacing=1.06, zorder=6)

    h.set_xlim(2027.7, 2035.3)
    h.set_ylim(0.0, 615.0)
    yearaxis(h)
    h.set_ylabel('Annual energy (TWh yr$^{-1}$)')
    h.legend(loc='upper left', bbox_to_anchor=(0.0, 1.02), ncol=1, fontsize=7.0, handlelength=1.1, labelspacing=0.16)
    grid(h)

    for axis_obj, ltr in zip([a, b, c, d_ax, e, f_ax, g, h], 'abcdefgh'):
        label(f, axis_obj, ltr)
    export(f, 'fig1_trajectory')


def fig2_mechanism():
    pbw = read('portfolios_by_weather')
    ps = read('portfolio_trajectory_summary')
    pdc = read('nodal_pdc_summary').set_index('year')
    lmdi = read('kaya_lmdi_summary').iloc[0]
    m = read('mechanism_2x3_by_weather')
    sh = read('shapley_by_weather')
    it = read('mobius_by_weather')
    ctrl = read('controls_by_weather')

    dc = pbw[pbw.tag == 'Central'].copy()
    pc = ps[ps.tag == 'Central'].set_index('year').loc[YEARS]

    f = fig(191)
    a = ax(f, 12, 7, 48, 44)
    b = ax(f, 73, 7, 46, 44)
    c = ax(f, 134, 7, 44, 44)

    d_ax = ax(f, 12, 73, 46, 43)
    e = ax(f, 71, 73, 54, 43)
    f_ax = ax(f, 138, 73, 40, 43)

    g = ax(f, 14, 134, 73, 45)
    h = ax(f, 102, 134, 76, 45)

    xs = np.array(YEARS, float)
    xf = np.linspace(2028, 2035, 180)

    # --- a: 46-zone signed system response alluvial shares ---
    cat = [
        ('resp_gas', C['power'], 'Gas'),
        ('resp_coal_oil', C['brown'], 'Coal, oil'),
        ('resp_imports', C['grey'], 'Imports'),
        ('resp_nuclear', C['purple'], 'Nuclear'),
        ('resp_curtailment', C['green'], 'Curtailment'),
        ('resp_electrolysis', C['blue'], 'Electrolysis'),
        ('resp_p2h', '#8EC0D6', 'P2H'),
        ('resp_h2_power', C['sand'], 'H$_2$ power'),
        ('resp_other', C['light'], 'Other'),
    ]
    rmat = pc[['resp_gas', 'resp_coal_oil', 'resp_imports', 'resp_nuclear',
               'resp_curtailment', 'resp_electrolysis', 'resp_p2h', 'resp_h2_power']].copy()
    rmat['resp_other'] = (pc['resp_biofuel'] + pc['resp_storage_dsr'])
    rmat = rmat.clip(lower=0.0)
    rmat = rmat.div(rmat.sum(axis=1), axis=0) * 100.0

    base = np.zeros_like(xf)
    for k, col, _ in cat[::-1]:
        yy = np.clip(PchipInterpolator(xs, rmat[k].to_numpy())(xf), 0.0, None)
        a.fill_between(xf, base, base + yy, color=col, lw=0, alpha=0.95)
        a.plot(xf, base + yy, color='white', lw=0.35)
        if rmat.loc[2035, k] >= 8.5:
            a.text(2035.10, base[-1] + yy[-1] / 2.0, f'{rmat.loc[2035, k]:.0f}%', fontsize=7.0, va='center', ha='left')
        if rmat.loc[2028, k] >= 9.5:
            tc = 'white' if k in ('resp_gas', 'resp_coal_oil', 'resp_nuclear') else INK
            x_l = 2028.18 if k == 'resp_coal_oil' else 2028.14
            a.text(x_l, base[0] + yy[0] / 2.0, f'{rmat.loc[2028, k]:.0f}%', fontsize=7.0, va='center', ha='left', color=tc)
        base = base + yy
    for y in YEARS:
        a.axvline(y, color='white', lw=0.6, ls=':')
    a.set_xlim(2028, 2036.8)
    a.set_ylim(0, 100)
    a.set_xticks(YEARS)
    a.set_xticklabels(["'28", "'30", "'33", "'35"])
    a.set_xlabel('Target year')
    a.set_ylabel('Response / added electricity (%)')

    lg_ax = ax(f, 12, 58.5, 166, 7)
    lg_ax.axis('off')
    lg_ax.legend(
        handles=[Patch(facecolor=col, edgecolor='#CBD5E1' if k == 'resp_other' else 'none', lw=0.3, label=lab) for k, col, lab in cat],
        loc='center left', ncol=5, fontsize=7.0, handlelength=0.9, columnspacing=0.9, labelspacing=0.22
    )

    # --- b: 46-zone site-weighted counterfactual nodal price duration curves ---
    q_cols = [f'q_{i:03d}' for i in range(201)]
    x_pct = np.linspace(0.0, 100.0, 201)
    for y in YEARS:
        prices = pdc.loc[y, q_cols].to_numpy(dtype=float)[::-1]  # high to low
        b.plot(x_pct, np.clip(prices, 0.0, 240.0), color=YC_WARM[y], lw=1.18, label=str(y), zorder=3)
        gc = float(pdc.loc[y, 'gas_mc_EUR_per_MWh'])
        sh_gas = float(pdc.loc[y, 'share_priced_at_or_above_gas_pct'])
        b.plot([sh_gas], [gc], marker='o', ms=3.8, mfc='white', mec=YC_WARM[y], mew=1.0, zorder=5)
    b.axhspan(50.7, 79.4, color=C['blue'], alpha=0.10, lw=0, zorder=1)
    b.axhline(15.6, color=C['purple'], lw=0.7, ls='--', zorder=1)
    b.text(2.5, 65, 'Flex. load bids', fontsize=7.0, color=C['blue'], va='center', ha='left')
    b.text(2.5, 19, 'Nuclear', fontsize=7.0, color=C['purple'], va='bottom', ha='left')
    s28_g = float(pdc.loc[2028, 'share_priced_at_or_above_gas_pct'])
    s35_g = float(pdc.loc[2035, 'share_priced_at_or_above_gas_pct'])
    b.text(98, 228, f'Circles: gas cost\n({s28_g:.0f}% → {s35_g:.0f}%)', fontsize=7.0, color=MUTED, ha='right', va='top', linespacing=1.08)
    b.legend(loc='upper right', bbox_to_anchor=(1.0, 0.78), fontsize=7.0, handlelength=1.1, labelspacing=0.18)
    b.set_xlim(0, 100)
    b.set_ylim(0, 240)
    b.set_xlabel('Site electricity sorted by price (%)')
    b.set_ylabel('Counterfactual nodal price\n(EUR MWh$^{-1}$)')
    grid(b)

    # --- c: 2D Multiplicative Kaya iso-emission phase plane (s_f vs I_thermal) ---
    dc_k = dc.assign(sf_pct=dc['s_f'] * 100.0, it_eff=dc['avoided_GWP100'] / (0.40 * dc['s_f'].clip(lower=1e-6)))
    fg = dc_k.groupby('year')[['avoided_GWP100', 'sf_pct', 'it_eff']].mean().loc[YEARS]
    sf_lo = max(5.0, float(dc_k['sf_pct'].min()) - 6.0)
    sf_hi = min(90.0, float(dc_k['sf_pct'].max()) + 6.0)
    it_lo = max(0.38, float(dc_k['it_eff'].min()) - 0.03)
    it_hi = min(0.75, float(dc_k['it_eff'].max()) + 0.035)
    SF, IT = np.meshgrid(np.linspace(sf_lo, sf_hi, 140), np.linspace(it_lo, it_hi, 140))
    AV = 0.40 * (SF / 100.0) * IT
    levels_c = [0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16]
    c.contourf(SF, IT, AV, levels=[0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.22], cmap=WARM, alpha=0.22, zorder=0)
    c.contour(SF, IT, AV, levels=levels_c, colors='#A37E6B', linewidths=0.55, linestyles='--', zorder=1)
    for lv in [0.04, 0.08, 0.12, 0.16]:
        x_lv = lv / (0.40 * (it_hi - 0.008)) * 100.0
        if sf_lo + 4.0 <= x_lv <= sf_hi - 4.0:
            lbl_lv = f'a={lv:.2f}' if np.isclose(lv, 0.04) else f'{lv:.2f}'
            c.text(x_lv, it_hi - 0.006, lbl_lv, fontsize=7.0, color='#7D5C4C', ha='center', va='top',
                   bbox=dict(facecolor='white', edgecolor='none', alpha=0.78, pad=0.3), zorder=2)

    mx_pts = fg['sf_pct'].to_numpy()
    my_pts = fg['it_eff'].to_numpy()
    for yr in YEARS:
        sub_f = dc_k[dc_k.year == yr]
        c.scatter(sub_f['sf_pct'], sub_f['it_eff'], s=7.5, color=YC_WARM[yr], alpha=0.45, lw=0, zorder=3)
    for i_t in range(3):
        c.annotate('', xy=(mx_pts[i_t + 1], my_pts[i_t + 1]), xytext=(mx_pts[i_t], my_pts[i_t]),
                   arrowprops=dict(arrowstyle='-|>', color=INK, lw=1.15, shrinkA=3.5, shrinkB=4.0, mutation_scale=7.5), zorder=4)
    for i_t, yr in enumerate(YEARS):
        c.scatter([mx_pts[i_t]], [my_pts[i_t]], s=30, facecolor='white', edgecolor=YC_WARM[yr], lw=1.45, zorder=5)
        c.text(mx_pts[i_t], my_pts[i_t] + 0.012, f"'{str(yr)[2:]}", fontsize=7.0, weight='bold',
               color=YC_WARM[yr], ha='center', va='bottom', zorder=6)

    y_br = it_lo + 0.018
    c.annotate('', xy=(mx_pts[3], y_br), xytext=(mx_pts[0], y_br),
               arrowprops=dict(arrowstyle='-|>', color=C['power'], lw=1.1, mutation_scale=6.5), zorder=5)
    c.text(0.5 * (mx_pts[0] + mx_pts[3]), y_br - 0.004, f"Share $s_f$: {lmdi['sf_share_pct']:.0f}%", fontsize=7.0,
           weight='bold', color=C['power'], ha='center', va='top', zorder=6)
    c.text(sf_lo + 2.0, it_hi - 0.025, f"I: {lmdi['intensity_share_pct']:.0f}%", fontsize=7.0,
           weight='bold', color=C['brown'], ha='left', va='top', zorder=6)

    c.set_xlim(sf_lo, sf_hi)
    c.set_ylim(it_lo, it_hi)
    c.set_xlabel('Fossil response share $s_f$ (%)')
    c.set_ylabel('Thermal intensity $I$\n(t CO$_2$e MWh$_e^{-1}$)')

    # --- d: 36-weather ECDF exceedance curves for system response factor mu ---
    mu_be = (0.025 * RHO * GWP100_BIO) / 0.40  # 0.1215 t CO2e / MWhe
    dc_mu = dc.assign(mu=dc['avoided_GWP100'] / 0.40)
    mu_lo = max(0.03, float(dc_mu['mu'].min()) - 0.02)
    mu_hi = max(0.395, float(dc_mu['mu'].max()) + 0.035)
    d_ax.axvspan(mu_lo, mu_be, color='#FDF0EE', lw=0, zorder=0)
    d_ax.axvline(mu_be, color=C['red'], ls='--', lw=0.95, zorder=3)
    d_ax.axvline(0.37, color=MUTED, ls=':', lw=0.7, alpha=0.8, zorder=1)
    d_ax.text(0.374, 46.0, 'Gas CCGT (~0.37)', fontsize=7.0, color=MUTED, ha='left', va='center', rotation=90)

    for idx_y, yr in enumerate(YEARS):
        v_s = np.sort(dc_mu[dc_mu.year == yr]['mu'].to_numpy())
        cdf_y = np.arange(1, len(v_s) + 1) / len(v_s) * 100.0
        xs_st = np.r_[v_s[0], v_s]
        ys_st = np.r_[0.0, cdf_y]
        col_y = YC_WARM[yr]
        d_ax.step(xs_st, ys_st, where='post', color=col_y, lw=1.65, zorder=4)
        d_ax.fill_between(xs_st, 0.0, ys_st, step='post', color=col_y, alpha=0.12, lw=0, zorder=2)
        med_v = float(np.median(v_s))
        y_tag = [28.0, 44.0, 62.0, 38.0][idx_y]
        d_ax.text(med_v, y_tag, f"'{str(yr)[2:]}\n({v_s.mean():.2f})", fontsize=7.0, weight='bold',
                  color='#A65B1E' if yr == 2035 else col_y, ha='center', va='center', linespacing=1.0,
                  bbox=dict(facecolor='white', edgecolor='none', alpha=0.72, pad=0.25), zorder=5)

    v35_mu = dc_mu[dc_mu.year == 2035]['mu'].to_numpy()
    n_breach = int((v35_mu < mu_be).sum())
    pct_breach = 100.0 * n_breach / len(v35_mu)
    d_ax.plot([mu_lo, mu_be], [pct_breach, pct_breach], color=C['red'], ls=':', lw=0.75, zorder=3)
    d_ax.scatter([mu_be], [pct_breach], s=30, facecolor='white', edgecolor='#B82E24', lw=1.35, zorder=6)
    d_ax.annotate(f'{pct_breach:.0f}% ({n_breach}/36)\n< {mu_be:.4f}', xy=(mu_be + 0.005, pct_breach),
                  xytext=(mu_be + 0.11, min(95.0, max(78.0, pct_breach - 2.0))),
                  fontsize=7.0, weight='bold', color='#962E24', ha='left', va='center', linespacing=1.02,
                  bbox=dict(facecolor='white', edgecolor='none', alpha=0.82, pad=0.35),
                  arrowprops=dict(arrowstyle='-|>', color='#962E24', lw=0.75, mutation_scale=6.0), zorder=6)

    d_ax.set_xlim(mu_lo, mu_hi)
    d_ax.set_ylim(0, 108)
    d_ax.set_yticks([0, 25, 50, 75, 100])
    d_ax.set_xlabel('System response factor $\\mu$\n(t CO$_2$e MWh$_e^{-1}$)')
    d_ax.set_ylabel('Cumulative weather\nshare (%)')
    grid(d_ax)

    # --- e: Paired 2^3 mechanism factorial box & weather trajectories (46 zones) ---
    regimes = [(2028, 2028), (2028, 2035), (2035, 2028), (2035, 2035)]
    e.axvspan(1.5, 3.6, color='#F2F6FA', lw=0, zorder=0)
    e.axvline(1.5, color=GREY, ls=':', lw=0.65, zorder=1)
    col_v28, col_v35 = C['navy'], C['teal']
    y_e_lo, y_e_hi = float(m['D'].min()), float(m['D'].max())
    for idx_r, (bg_y, pr_y) in enumerate(regimes):
        sub_r = m[(m.background_year == bg_y) & (m.price_year == pr_y)]
        piv_r = sub_r.pivot(index='weather', columns='vre_year', values='D')
        x28, x35 = idx_r - 0.18, idx_r + 0.18
        for w_id in piv_r.index:
            e.plot([x28 + 0.05, x35 - 0.05], [piv_r.loc[w_id, 2028], piv_r.loc[w_id, 2035]],
                   color=GREY, lw=0.5, alpha=0.55, zorder=2)
        for xv, vy, cv in [(x28, 2028, col_v28), (x35, 2035, col_v35)]:
            arr_v = piv_r[vy].to_numpy()
            e.boxplot([arr_v], positions=[xv], widths=0.26, patch_artist=True, showfliers=False,
                      boxprops={'facecolor': cv, 'alpha': 0.30, 'edgecolor': cv, 'lw': 0.7},
                      medianprops={'color': INK, 'lw': 1.0}, whiskerprops={'color': cv, 'lw': 0.65},
                      capprops={'color': cv, 'lw': 0.65}, zorder=3)
            e.scatter(xv + np.linspace(-0.06, 0.06, len(arr_v)), arr_v, s=9, color=cv, edgecolor='white', lw=0.25, zorder=4)
            va_lbl = 'bottom' if vy == 2028 else 'top'
            dy_lbl = (arr_v.max() + 0.014) if vy == 2028 else (arr_v.min() - 0.014)
            e.text(xv, dy_lbl, f'{arr_v.mean():.3f}', ha='center', va=va_lbl, fontsize=7.0, color=cv, weight='bold')
    e.set_xticks(range(4), ['B28\nC28', 'B28\nC35', 'B35\nC28', 'B35\nC35'])
    e.set_xlim(-0.55, 3.55)
    e.set_ylim(max(0.0, y_e_lo - 0.075), y_e_hi + 0.085)
    e.set_xlabel('Background (B) and fossil-cost (C) year')
    e.set_ylabel('Fossil displaced $D$ (MWh MWh$^{-1}$)')
    e.legend(handles=[Patch(facecolor=col_v28, alpha=0.55, edgecolor=col_v28, label='2028 VRE (V28)'),
                      Patch(facecolor=col_v35, alpha=0.55, edgecolor=col_v35, label='2035 VRE (V35)')],
             loc='lower left', bbox_to_anchor=(-0.03, 1.01), ncol=2, fontsize=7.0, handlelength=0.85, columnspacing=0.65)
    grid(e)

    # --- f: Vertical full-violin + 8-weather connected Shapley profile ---
    t_sh = sh[(sh.kind == 'mechanism') & (sh.metric == 'D')]
    piv_sh = t_sh.pivot(index='weather', columns='factor', values='effect')
    piv_sh['net'] = piv_sh['vre_year'] + piv_sh['price_year'] + piv_sh['background_year']
    net_mu = float(piv_sh['net'].mean())

    y_f_lo = min(-0.38, float(piv_sh.min().min()) - 0.07)
    y_f_hi = max(0.14, float(piv_sh.max().max()) + 0.075)
    f_ax.axhspan(0.0, y_f_hi, color='#EEF6FB', lw=0, zorder=0)
    f_ax.axhspan(y_f_lo, 0.0, color='#FDF4F2', lw=0, zorder=0)
    f_ax.axhline(0.0, color=INK, lw=0.75, ls='--', zorder=2)

    cols_f = [
        ('vre_year', 'V\n(VRE)', C['green']),
        ('price_year', 'C\n(Cost)', C['sand']),
        ('background_year', 'B\n(System)', C['blue']),
        ('net', 'Net\nΔD', '#8F281E'),
    ]
    for w_id in piv_sh.index:
        f_ax.plot([0, 1, 2, 3], [piv_sh.loc[w_id, ck] for ck, _, _ in cols_f], color=GREY, lw=0.55, alpha=0.55, zorder=1)

    for xi_f, (ck, _, col_f) in enumerate(cols_f):
        arr = piv_sh[ck].to_numpy()
        mu_f = float(arr.mean())
        pct_f = 100.0 * mu_f / net_mu if abs(net_mu) > 1e-9 else 0.0
        if np.std(arr) > 1e-6:
            kde_f = gaussian_kde(arr, bw_method=0.65)
            gy_f = np.linspace(arr.min() - 0.015, arr.max() + 0.015, 120)
            dens_f = kde_f(gy_f)
            dens_f = dens_f / dens_f.max() * 0.28
            f_ax.fill_betweenx(gy_f, xi_f - dens_f, xi_f + dens_f, color=col_f, alpha=0.42, lw=0, zorder=2)
            f_ax.plot(xi_f - dens_f, gy_f, color=col_f, lw=0.7, zorder=3)
            f_ax.plot(xi_f + dens_f, gy_f, color=col_f, lw=0.7, zorder=3)
        f_ax.plot([xi_f, xi_f], [arr.min(), arr.max()], color=INK, lw=0.7, zorder=3)
        f_ax.scatter(xi_f + np.linspace(-0.08, 0.08, len(arr)), arr, s=8, color=col_f, edgecolor='white', lw=0.25, zorder=4)
        f_ax.scatter([xi_f], [mu_f], s=26, marker='D', facecolor='white', edgecolor=col_f, lw=1.25, zorder=5)

        txt_sh = f'{mu_f:+.3f}\n({pct_f:.0f}%)' if ck != 'net' else f'{mu_f:+.3f}'
        if ck == 'price_year':
            f_ax.text(xi_f, arr.min() - 0.022, txt_sh, fontsize=7.0, weight='bold', color='#9B6B1D', ha='center', va='top', linespacing=1.02)
        else:
            f_ax.text(xi_f, arr.max() + 0.022, txt_sh, fontsize=7.0, weight='bold',
                      color='#24526B' if ck == 'background_year' else ('#3B6E2D' if ck == 'vre_year' else '#8F281E'),
                      ha='center', va='bottom', linespacing=1.02)

    f_ax.set_xticks(range(4), [x[1] for x in cols_f])
    f_ax.set_xlim(-0.55, 3.55)
    f_ax.set_ylim(y_f_lo, y_f_hi)
    f_ax.set_xlabel('Shapley driver (8 weathers)')
    f_ax.set_ylabel('Shapley effect\n(MWh MWh$^{-1}$)')
    grid(f_ax)

    # --- g: Horizontal split-sign half-violin + box Mobius interactions ---
    it_d = it[(it.kind == 'mechanism') & (it.metric == 'D')]
    ifacs = [
        ('background_year+vre_year', 'B×V'),
        ('background_year+price_year', 'B×C'),
        ('vre_year+price_year', 'V×C'),
        ('background_year+vre_year+price_year', 'B×V×C'),
    ]
    g_lo = min(-0.095, float(it_d['effect'].min()) - 0.020)
    g_hi = max(0.115, float(it_d['effect'].max()) + 0.052)
    g.axvspan(g_lo, 0.0, color='#FDF2F0', lw=0, zorder=0)
    g.axvspan(0.0, g_hi, color='#EEF8F5', lw=0, zorder=0)
    g.axvline(0.0, color=INK, lw=0.75, ls='--', zorder=2)
    g.text(g_lo + 0.004, 3.68, 'Amplifies drop (< 0)', fontsize=7.0, color='#A8382B', ha='left', va='top')
    g.text(g_hi - 0.004, 3.68, 'Buffers (> 0)', fontsize=7.0, color='#146B5C', ha='right', va='top')

    row_ys = [2.85, 1.90, 0.95, 0.0]
    for (fk, _), y_r in zip(ifacs, row_ys):
        v = it_d[it_d.factors == fk]['effect'].to_numpy()
        mu_i = float(v.mean())
        if np.std(v) > 1e-6:
            kde_i = gaussian_kde(v, bw_method=0.65)
            gx_i = np.linspace(max(g_lo + 0.004, v.min() - 0.014), min(g_hi - 0.042, v.max() + 0.014), 160)
            dens_i = kde_i(gx_i)
            dens_i = dens_i / dens_i.max() * 0.44
            neg_m, pos_m = gx_i <= 0.0, gx_i >= 0.0
            if neg_m.any():
                g.fill_between(gx_i, y_r, y_r + np.where(neg_m, dens_i, 0.0), where=neg_m, interpolate=True, color=C['power'], alpha=0.50, lw=0, zorder=2)
            if pos_m.any():
                g.fill_between(gx_i, y_r, y_r + np.where(pos_m, dens_i, 0.0), where=pos_m, interpolate=True, color=C['teal'], alpha=0.52, lw=0, zorder=2)
            g.plot(gx_i, y_r + dens_i, color=INK, lw=0.6, alpha=0.80, zorder=3)
        g.plot([g_lo + 0.004, g_hi - 0.045], [y_r, y_r], color='#CBD5E1', lw=0.45, zorder=1)

        q25, q75 = np.percentile(v, [25, 75])
        col_m = C['teal'] if mu_i > 0 else C['power']
        g.plot([v.min(), v.max()], [y_r - 0.13, y_r - 0.13], color=MUTED, lw=0.75, zorder=3)
        g.add_patch(Rectangle((q25, y_r - 0.21), max(q75 - q25, 0.002), 0.16, facecolor=col_m, edgecolor=INK, lw=0.55, alpha=0.65, zorder=4))
        g.scatter(v, np.full_like(v, y_r - 0.13) + np.linspace(-0.04, 0.04, len(v)), s=9,
                  color=np.where(v > 0, C['teal'], C['power']), edgecolor='white', lw=0.25, zorder=5)
        g.scatter([mu_i], [y_r], s=26, marker='D', facecolor='white', edgecolor=col_m, lw=1.25, zorder=6)

        n_pos, n_neg = int((v > 0).sum()), int((v < 0).sum())
        sgn_txt = f'{n_pos}/8 > 0' if mu_i > 0 else f'{n_neg}/8 < 0'
        g.text(g_hi - 0.004, y_r + 0.04, f'{mu_i:+.3f}\n({sgn_txt})', fontsize=7.0,
               weight='bold' if abs(mu_i) > 0.01 else 'normal',
               color=col_m if abs(mu_i) > 0.01 else MUTED, ha='right', va='center', linespacing=1.02)

    g.set_yticks(row_ys, [x[1] for x in ifacs])
    g.set_xlim(g_lo, g_hi)
    g.set_ylim(-0.42, 3.76)
    g.set_xlabel('Möbius interaction on $D$ (MWh MWh$^{-1}$)')
    g.spines['left'].set_visible(False)
    g.tick_params(axis='y', length=0, pad=3.0)
    grid(g, axis='x')

    # --- h: Unified Control-vs-Baseline Collapse Curves + Magnified ΔD Inset ---
    base_h = dc.groupby('year')['D'].agg(['mean', 'min', 'max']).loc[YEARS]
    b_m = PchipInterpolator(xs, base_h['mean'].to_numpy())(xf)
    b_lo = PchipInterpolator(xs, base_h['min'].to_numpy())(xf)
    b_hi = PchipInterpolator(xs, base_h['max'].to_numpy())(xf)

    h.fill_between(xf, b_lo, b_hi, color='#CBD5E1', alpha=0.45, lw=0, zorder=1)
    h.plot(xf, b_m, color=INK, lw=2.0, label='Primary Central (36 yr)', zorder=2)

    ctrl_specs = [
        ('no_flex', 'No flex. load (32 runs)', C['blue'], '--', 'o'),
        ('no_gascut', 'No 72-h gas cut (32 runs)', C['sand'], '-.', '^'),
        ('fixed_nuclear', 'Fixed nuclear (32 runs)', C['purple'], ':', 'D'),
    ]
    for ck, clab, ccol, cls, cmk in ctrl_specs:
        sub_c = ctrl[ctrl.control_kind == ck].groupby('year')['D'].mean().reindex(YEARS).dropna()
        if len(sub_c) == 4:
            h.plot(xf, PchipInterpolator(xs, sub_c.to_numpy())(xf), color=ccol, lw=1.3, ls=cls, zorder=4, label=clab)
            h.scatter(sub_c.index, sub_c.to_numpy(), s=22, marker=cmk, facecolor='white', edgecolor=ccol, lw=1.05, zorder=5)

    rel_d = 100.0 * (base_h.loc[2035, 'mean'] - base_h.loc[2028, 'mean']) / base_h.loc[2028, 'mean']
    h.text(2028.0, float(base_h['max'].max()) + 0.04, f'Controls track\nbaseline ({rel_d:.0f}%)', fontsize=7.0,
           color=MUTED, ha='left', va='top', linespacing=1.04)

    h.set_xlim(2027.65, 2035.4)
    h.set_ylim(0.02, max(0.58, float(base_h['max'].max()) + 0.08))
    yearaxis(h)
    h.set_ylabel('Fossil displaced $D$\n(MWh MWh$^{-1}$)')
    h.legend(loc='lower left', bbox_to_anchor=(0.0, 0.01), fontsize=7.0, handlelength=1.15, labelspacing=0.14)
    grid(h)

    h_ins = h.inset_axes([0.50, 0.55, 0.48, 0.43])
    h_ins.set_facecolor('#FAFBFD')
    for sp_side in ('top', 'right'):
        h_ins.spines[sp_side].set_visible(False)
    h_ins.spines['left'].set_linewidth(0.45)
    h_ins.spines['bottom'].set_linewidth(0.45)
    h_ins.axhline(0.0, color=INK, ls='--', lw=0.6, zorder=1)

    ins_groups = [('fixed_nuclear', 'Fixed\nnuc.', C['purple']), ('no_flex', 'No\nflex.', C['blue']), ('no_gascut', 'No gas\ncut', C['sand'])]
    rng_hi = np.random.default_rng(19)
    all_vals_ins = []
    for idx_g, (ck, _, gcol) in enumerate(ins_groups):
        arr_g = ctrl[ctrl.control_kind == ck]['delta_D_kWh_per_MWh'].to_numpy()
        all_vals_ins.extend(arr_g.tolist())
        h_ins.boxplot([arr_g], positions=[idx_g], widths=0.42, patch_artist=True, showfliers=False,
                      boxprops={'facecolor': gcol, 'alpha': 0.35, 'edgecolor': gcol, 'lw': 0.65},
                      medianprops={'color': INK, 'lw': 0.9}, whiskerprops={'color': gcol, 'lw': 0.65},
                      capprops={'color': gcol, 'lw': 0.65}, zorder=2)
        h_ins.scatter(idx_g + rng_hi.uniform(-0.13, 0.13, len(arr_g)), arr_g, s=5.0, color=gcol, alpha=0.68, lw=0, zorder=3)
        mu_g = float(arr_g.mean())
        lbl_g = '0.0' if abs(mu_g) < 0.05 else f'{mu_g:+.1f}'.replace('-', '−')
        h_ins.text(idx_g, arr_g.max() + 2.0, lbl_g, fontsize=7.0, weight='bold', color=gcol, ha='center', va='bottom')
    ylo_i = min(-10.0, float(np.min(all_vals_ins)) - 6.0)
    yhi_i = max(25.0, float(np.max(all_vals_ins)) + 14.0)
    h_ins.set_xticks(range(3), [x[1] for x in ins_groups])
    h_ins.set_xlim(-0.55, 2.55)
    h_ins.set_ylim(ylo_i, yhi_i)
    h_ins.tick_params(labelsize=7.0, length=1.6, pad=1.2)
    h_ins.set_ylabel('ΔD (kWh MWh$^{-1}$)', fontsize=7.0, labelpad=1.0)
    h_ins.text(0.98, 1.03, 'Zoom: Control − Main (4-horizon mean)', transform=h_ins.transAxes, fontsize=7.0, weight='bold', color=MUTED, ha='right', va='bottom')

    for axis_obj, ltr in zip([a, b, c, d_ax, e, f_ax, g, h], 'abcdefgh'):
        label(f, axis_obj, ltr)
    export(f, 'fig2_mechanism')


def fig3_spatial_scale():
    c30 = read('country_30_summary')
    cr30 = read('country_30_crossing')
    sup = read('superposition_vs_saturation_30country')
    sc_sum = read('scale_curve_summary')
    sc_bw = read('scale_curve_by_weather')
    res = read('resource_v39_pan_europe')
    s22 = read('scale_2x2_by_weather')
    pbw = read('portfolios_by_weather')

    f = fig(186)
    # Row 1: a (Full Europe-30 2035 D choropleth), b (30-country 2028 vs 2035 bubble), c (Top-16 response shares)
    a = ax(f, 1.5, 10.5, 64.5, 48.5)
    b = ax(f, 79.5, 10.5, 46.5, 45.0)
    c = ax(f, 140.0, 10.5, 38.0, 45.0)

    # Row 2: d (Top-16 domestic share 2028 vs 2035), e (Dual-wing continental scale-saturation funnel, 10-1,000 TWh)
    d_ax = ax(f, 13.0, 74.5, 73.0, 40.5)
    e_left = ax(f, 94.0, 76.8, 34.5, 36.5)
    e_right = ax(f, 143.5, 76.8, 34.5, 36.5)

    # Row 3: f (National supply weight shift: FoodWaste vs Fleet vs Central AD), g (36-weather 2x2), h (2D Spatial vs Scale phase plane!)
    g_w = ax(f, 13.0, 131.5, 50.0, 43.0)
    g_2x2 = ax(f, 77.0, 131.5, 46.0, 43.0)
    h = ax(f, 138.0, 131.5, 40.0, 43.0)

    # --- a: Full Europe-30 LAEA choropleth of 2035 single-country D ---
    c35 = c30[c30.year == 2035].set_index('country')
    v35 = {('UK' if k == 'GB' else k): float(v) for k, v in c35['D'].to_dict().items()}
    vmax_a = max(0.45, float(np.percentile(list(v35.values()), 96)))
    sm = countrymap(a, v35, cmap=BLUE, vmin=0.0, vmax=vmax_a, extent='pan_europe', aspect=0.84, target_wh=64.5 / 48.5)
    cb = f.colorbar(sm, cax=ax(f, 6.0, 61.0, 55.0, 2.3), orientation='horizontal')
    cb.set_label('2035 fossil fuel displaced (MWh MWh$^{-1}$)', fontsize=7.0)
    cb.ax.tick_params(labelsize=7.0)
    # Crisp non-overlapping callouts across Europe-30 (DE offset to North Sea to avoid any collision with PL)
    callouts_a = [
        ('PL', 19.3, 52.1, None), ('DE', 10.4, 51.3, (4.0, 56.8)), ('FR', 2.4, 46.6, None),
        ('ES', -3.7, 40.0, None), ('SE', 15.8, 62.0, None),
        ('IT', 12.6, 42.6, (21.5, 43.2)), ('UK', -1.8, 53.0, (-8.8, 59.5)), ('CY', 33.2, 35.1, (28.5, 39.0)),
    ]
    for k, lon, lat, off_ll in callouts_a:
        if k not in v35:
            continue
        x, y = laea(lon, lat)
        if off_ll is not None:
            a.annotate(f'{k} {v35[k]:.2f}', xy=(x, y), xytext=laea(*off_ll), ha='center', va='center', fontsize=7.0,
                       weight='bold' if k in ('PL', 'IT', 'CY') else 'normal',
                       bbox=dict(facecolor='white', edgecolor='none', alpha=0.88, pad=0.5),
                       arrowprops=dict(arrowstyle='-', lw=0.55, color=INK), zorder=6)
        else:
            dark = v35[k] > 0.56 * vmax_a
            a.text(x, y, f'{k}\n{v35[k]:.2f}', ha='center', va='center', fontsize=7.0,
                   weight='bold' if k == 'PL' else 'normal',
                   color='white' if dark else INK,
                   bbox=None if dark else dict(facecolor='white', edgecolor='none', alpha=0.76, pad=0.35), zorder=6)

    # --- b: 30-country 2028 vs 2035 bubble scatter ---
    dw = c30.pivot(index='country', columns='year', values='D')
    ad35 = c35['sustainable_ad_TWh']
    BINS = [
        ('before 2028', '#7A2E22'), ('2028–2030', '#C4473A'),
        ('2030–2033', '#E38B5B'), ('2033–2035', '#E8C078'), ('after 2035', '#1F9E89')
    ]
    ccol = dict(BINS)
    cmap_cr = cr30.set_index('country').interval.to_dict()
    x_max_b = max(0.85, float(dw[2028].max()) + 0.05)
    y_max_b = max(0.58, float(dw[2035].max()) + 0.06)
    for fac, lab_f in [(1.0, '1:1'), (0.5, '−50%'), (0.25, '−75%')]:
        x1 = min(x_max_b - 0.02, y_max_b / fac)
        b.plot([0.0, x1], [0.0, fac * x1], color=GREY, lw=0.65, ls='--' if fac < 1 else '-', zorder=1)
        b.text(x1 - 0.01, fac * x1 + 0.008, lab_f, fontsize=7.0, color=MUTED, ha='right', va='bottom')
    for cnt in dw.index:
        b.scatter(dw.loc[cnt, 2028], dw.loc[cnt, 2035], s=10 + 2.6 * ad35[cnt],
                  color=ccol.get(cmap_cr.get(cnt, 'after 2035'), C['grey']), edgecolor=INK, lw=0.4, alpha=0.90, zorder=3)
    # Annotate key continental hubs cleanly with non-overlapping offsets/leaders
    for cnt, dx, dy, use_arr in [
        ('PL', -0.045, 0.025, False), ('IT', -0.055, 0.015, False), ('CY', -0.045, -0.022, False),
        ('FR', 0.11, -0.032, True), ('SE', 0.025, 0.145, True),
        ('DE', 0.145, 0.055, True), ('GB', -0.055, 0.055, True), ('ES', 0.04, 0.030, False),
    ]:
        if cnt in dw.index:
            xc, yc = float(dw.loc[cnt, 2028]), float(dw.loc[cnt, 2035])
            lbl_b = 'UK' if cnt == 'GB' else cnt
            if use_arr:
                b.annotate(lbl_b, xy=(xc, yc), xytext=(xc + dx, yc + dy), fontsize=7.0,
                           weight='bold' if cnt in ('PL', 'IT', 'FR', 'DE') else 'normal',
                           ha='left' if dx > 0 else 'right', va='center',
                           arrowprops=dict(arrowstyle='-', lw=0.5, color=MUTED), zorder=6)
            else:
                b.text(xc + dx, yc + dy, lbl_b, fontsize=7.0,
                       weight='bold' if cnt in ('PL', 'IT', 'FR', 'DE') else 'normal',
                       ha='left' if dx > 0 else 'right', va='center', zorder=5)
    b.set_xlim(0.0, x_max_b)
    b.set_ylim(-0.03, y_max_b)
    b.set_xlabel('2028 fossil displaced (MWh MWh$^{-1}$)')
    b.set_ylabel('2035 fossil displaced (MWh MWh$^{-1}$)')
    lg_bins = [('before 2028', '<28'), ('2028–2030', '28–30'), ('2030–2033', '30–33'),
               ('2033–2035', '33–35'), ('after 2035', '>35')]
    b.legend(
        handles=[Patch(facecolor=ccol[k_b], edgecolor=INK, lw=0.35, label=lb_b) for k_b, lb_b in lg_bins],
        title='Net < 0 yr:', title_fontsize=7.0, loc='upper left', bbox_to_anchor=(0.01, 0.99),
        ncol=2, fontsize=7.0, handlelength=0.70, columnspacing=0.42, labelspacing=0.12,
        frameon=True, facecolor='white', edgecolor='none', framealpha=0.88
    )
    grid(b)

    # --- c: Top-16 Europe-30 biomethane countries 2035 response shares ---
    top16 = ad35.sort_values(ascending=False).head(16).index.tolist()
    K = [
        ('resp_gas', 'Gas', C['power']), ('resp_coal_oil', 'Coal', C['brown']),
        ('resp_nuclear', 'Nuc.', C['purple']), ('resp_imports', 'Imp.', C['grey']),
        ('resp_curtailment', 'Curt.', C['green']), ('resp_flex', 'Flex.', C['blue']),
        ('resp_other', 'Oth.', C['light'])
    ]
    P = c35.loc[top16, [k for k, _, _ in K]].clip(lower=0.0)
    P = P.div(P.sum(axis=1), axis=0).loc[dw.loc[top16, 2035].sort_values().index]
    for i, cnt in enumerate(P.index):
        left = 0.0
        for k, lab_k, col_k in K:
            val = 100.0 * P.loc[cnt, k]
            c.barh(i, val, left=left, height=0.76, color=col_k, edgecolor='white', lw=0.25, label=lab_k if i == 0 else None)
            left += val
    c.set_yticks(range(len(P)), ['UK' if k == 'GB' else k for k in P.index])
    c.set_xlim(0, 100)
    c.set_xlabel('2035 response share (%)')
    c.tick_params(axis='y', length=0)
    c.legend(loc='lower right', bbox_to_anchor=(1.02, 1.02), ncol=4, fontsize=7.0, handlelength=0.75, columnspacing=0.55, labelspacing=0.18)

    # --- d: Signed domestic share of fossil displacement (Top-16, 2028 vs 2035) ---
    dom = c30[c30.country.isin(top16)].pivot(index='country', columns='year', values='domestic_share_pct')
    ord_dom = dom[2028].fillna(-5).sort_values(ascending=True).index.tolist()
    x_dom = np.arange(len(ord_dom))
    d_ax.axhline(0, color=INK, lw=0.55, zorder=2)
    d_ax.bar(x_dom - 0.18, dom.loc[ord_dom, 2028].fillna(0), width=0.34, color=C['navy'], alpha=0.85, label='2028', zorder=3)
    d_ax.bar(x_dom + 0.18, dom.loc[ord_dom, 2035].fillna(0), width=0.34, color=C['teal'], alpha=0.85, label='2035', zorder=3)
    d_ax.set_xticks(x_dom, ['UK' if k == 'GB' else k for k in ord_dom])
    d_ax.set_ylim(min(-10.0, float(dom.min().min()) - 5.0), 108)
    d_ax.set_xlabel('Top-16 producing countries (ordered by 2028 domestic share)')
    d_ax.set_ylabel('Domestic share of\nfossil displacement (%)')
    d_ax.legend(loc='upper left', ncol=2, fontsize=7.0, handlelength=1.0)
    grid(d_ax)

    # =========================================================================
    # --- e: Dual-Wing Continental Scale-Saturation Funnel (10-1,000 TWh) ---
    # =========================================================================
    sc28 = sc_sum[sc_sum.year == 2028].sort_values('target_TWh').reset_index(drop=True)
    sc35 = sc_sum[sc_sum.year == 2035].sort_values('target_TWh').reset_index(drop=True)
    tiers_twh = sc28['target_TWh'].to_numpy()
    y_sc = np.arange(len(tiers_twh))

    navy_ramp = [colors.to_hex(colors.LinearSegmentedColormap.from_list('nv_s', ['#1D3B5A', '#5E8AB4'])(t))
                 for t in np.linspace(0.0, 1.0, len(tiers_twh))]
    warm_ramp = [colors.to_hex(colors.LinearSegmentedColormap.from_list('wm_s', ['#DE7A5E', '#8F281E'])(t))
                 for t in np.linspace(0.0, 1.0, len(tiers_twh))]

    rng_e = np.random.default_rng(24)
    for idx_t, t_val in enumerate(tiers_twh):
        # Left wing: 2028
        m28_t = float(sc28.loc[idx_t, 'D_mean'])
        lo28_t, hi28_t = float(sc28.loc[idx_t, 'D_min']), float(sc28.loc[idx_t, 'D_max'])
        pts28 = sc_bw[(sc_bw.year == 2028) & np.isclose(sc_bw.target_TWh, t_val)]['D'].to_numpy()
        e_left.barh(idx_t, m28_t, height=0.64, color=navy_ramp[idx_t], alpha=0.88, edgecolor='white', lw=0.35, zorder=2)
        e_left.plot([lo28_t, hi28_t], [idx_t, idx_t], color=INK, lw=0.65, zorder=4)
        e_left.scatter(pts28, idx_t + rng_e.uniform(-0.14, 0.14, len(pts28)), s=4.8,
                       color='#162F48', edgecolor='white', lw=0.2, alpha=0.82, zorder=5)

        # Right wing: 2035
        m35_t = float(sc35.loc[idx_t, 'D_mean'])
        lo35_t, hi35_t = float(sc35.loc[idx_t, 'D_min']), float(sc35.loc[idx_t, 'D_max'])
        pts35 = sc_bw[(sc_bw.year == 2035) & np.isclose(sc_bw.target_TWh, t_val)]['D'].to_numpy()
        e_right.barh(idx_t, m35_t, height=0.64, color=warm_ramp[idx_t], alpha=0.88, edgecolor='white', lw=0.35, zorder=2)
        e_right.plot([lo35_t, hi35_t], [idx_t, idx_t], color=INK, lw=0.65, zorder=4)
        e_right.scatter(pts35, idx_t + rng_e.uniform(-0.14, 0.14, len(pts35)), s=4.8,
                        color='#6E1D15', edgecolor='white', lw=0.2, alpha=0.82, zorder=5)

    # Interpolated horizontal benchmark markers across both wings
    for y_bm, bm_lab, bm_col in [
        (2.62, 'Fleet 162', C['fleet']),
        (4.84, 'Central 475', '#116A5B'),
        (5.78, 'High 694', MUTED),
    ]:
        e_left.axhline(y_bm, color=bm_col, ls='--', lw=0.72, zorder=3)
        e_right.axhline(y_bm, color=bm_col, ls='--', lw=0.72, zorder=3)
        e_left.text(0.018, y_bm, bm_lab, fontsize=7.0,
                    weight='bold' if 'Central' in bm_lab else 'normal',
                    color=bm_col, ha='right', va='center',
                    bbox=dict(facecolor='white', edgecolor='none', alpha=0.92, pad=0.30), zorder=6)

    drop28_sc = 100.0 * (sc28.loc[7, 'D_mean'] - sc28.loc[0, 'D_mean']) / sc28.loc[0, 'D_mean']
    drop35_sc = 100.0 * (sc35.loc[7, 'D_mean'] - sc35.loc[0, 'D_mean']) / sc35.loc[0, 'D_mean']
    e_left.text(float(sc28.loc[0, 'D_max']) + 0.012, 0.0, f"{sc28.loc[0, 'D_mean']:.2f}",
                fontsize=7.0, weight='bold', color='#1D3B5A', ha='right', va='center')
    e_left.text(float(sc28.loc[7, 'D_max']) + 0.012, 7.0, f"{sc28.loc[7, 'D_mean']:.2f} ({drop28_sc:.0f}%)",
                fontsize=7.0, weight='bold', color='#1D3B5A', ha='right', va='center')

    e_right.text(float(sc35.loc[0, 'D_max']) + 0.015, 0.0, f"{sc35.loc[0, 'D_mean']:.3f}",
                 fontsize=7.0, weight='bold', color='#A63A2B', ha='left', va='center')
    e_right.text(float(sc35.loc[7, 'D_max']) + 0.015, 7.0, f"{sc35.loc[7, 'D_mean']:.3f} ({drop35_sc:.0f}%)",
                 fontsize=7.0, weight='bold', color='#8F281E', ha='left', va='center')

    sat35 = float(sup[sup.year == 2035]['saturation_pct'].mean())
    e_right.text(0.68, 4.65, f'Joint vs sum:\n{sat35:+.1f}%', fontsize=7.0, weight='bold',
                 color='#116A5B', ha='right', va='bottom', linespacing=1.02,
                 bbox=dict(facecolor='white', edgecolor='none', alpha=0.88, pad=0.25), zorder=6)

    # Identical 1:1 horizontal scale on both wings (0 to 0.70) to eliminate visual scale distortion
    e_left.set_xlim(0.70, 0.0)
    e_right.set_xlim(0.0, 0.70)
    for ax_e in (e_left, e_right):
        ax_e.set_ylim(7.58, -0.58)
        grid(ax_e, 'x')
    e_left.spines['left'].set_visible(False)
    e_left.spines['right'].set_visible(True)
    e_left.spines['right'].set_linewidth(0.55)
    e_left.spines['right'].set_color(INK)
    e_left.set_yticks([])
    e_left.set_xticks([0.0, 0.25, 0.50, 0.70], ['0', '0.25', '0.50', '0.70'])

    e_right.spines['left'].set_linewidth(0.55)
    e_right.set_yticks([])
    e_right.set_xticks([0.0, 0.25, 0.50, 0.70], ['0', '0.25', '0.50', '0.70'])

    e_left.text(0.50, 1.03, '2028 (8 weathers)', transform=e_left.transAxes, fontsize=7.0, weight='bold', color='#1D3B5A', ha='center', va='bottom')
    e_right.text(0.50, 1.03, '2035 (8 weathers)', transform=e_right.transAxes, fontsize=7.0, weight='bold', color='#8F281E', ha='center', va='bottom')

    # Center spine scale labels (10 to 1,000 TWh yr^-1)
    tier_labs = ['10', '50', '100', '200', '350', '500', '750', '1,000']
    for idx_t, t_lb in enumerate(tier_labs):
        e_left.text(-0.095, idx_t, t_lb, transform=e_left.get_yaxis_transform(),
                    fontsize=7.0, weight='bold' if t_lb in ('350', '500') else 'normal',
                    color=INK, ha='left' if False else 'center', va='center', clip_on=False)
    # Place exact center-spine labels via figure-aligned axes transform between e_left and e_right
    for txt_obj in list(e_left.texts):
        if txt_obj.get_text() in tier_labs:
            txt_obj.remove()
    x_spine_rel = 1.0 + 0.5 * (143.5 - 128.5) / 34.5
    e_left.text(x_spine_rel, 1.03, 'TWh/yr', transform=e_left.transAxes, fontsize=7.0, weight='bold', color=MUTED, ha='center', va='bottom', clip_on=False)
    for idx_t, t_lb in enumerate(tier_labs):
        e_left.text(x_spine_rel, idx_t, t_lb, transform=e_left.get_yaxis_transform(),
                    fontsize=7.0, color=INK, ha='center', va='center', clip_on=False)
    e_left.text(x_spine_rel, -0.19, 'Unit fossil fuel displaced $D$ (MWh MWh$^{-1}$ raw biogas)',
                transform=e_left.transAxes, fontsize=7.2, color=INK, ha='center', va='top', clip_on=False)

    # --- f (g_w): National supply weight shift across FoodWaste, Fleet & Central AD ---
    r35 = res[(res.scenario == 'Central') & (res.year == 2035)].set_index('country_code')
    fw_s = r35['foodwaste_v37_2035_TWh'].fillna(0.0)
    fl_s = r35['fleet_fuel_TWh'].fillna(0.0)
    ad_s = r35['sustainable_ad_TWh'].fillna(0.0)
    fw_pct = fw_s / fw_s.sum() * 100.0
    fl_pct = fl_s / fl_s.sum() * 100.0
    ad_pct = ad_s / ad_s.sum() * 100.0
    top6 = ['DE', 'FR', 'GB', 'ES', 'PL', 'IT']
    rows_w = [('UK' if k == 'GB' else k, fw_pct[k], fl_pct[k], ad_pct[k]) for k in top6]
    rows_w.append(('Other 24', fw_pct.drop(top6).sum(), fl_pct.drop(top6).sum(), ad_pct.drop(top6).sum()))
    y_w = np.arange(len(rows_w))
    g_w.barh(y_w - 0.25, [r_[1] for r_ in rows_w], height=0.23, color=C['foodwaste'], label='Food waste (7.8)')
    g_w.barh(y_w,        [r_[2] for r_ in rows_w], height=0.23, color=C['fleet'], label='Biogas fleet (162)')
    g_w.barh(y_w + 0.25, [r_[3] for r_ in rows_w], height=0.23, color=C['inject'], label='Central AD (475)')
    g_w.set_yticks(y_w, [r_[0] for r_ in rows_w])
    g_w.invert_yaxis()
    g_w.set_xlim(0, 62)
    g_w.set_xlabel('Country share of supply (%)')
    g_w.legend(loc='center right', bbox_to_anchor=(1.0, 0.56), fontsize=7.0, handlelength=0.85, labelspacing=0.18)
    grid(g_w, 'x')

    # --- g (g_2x2): 2035 36-weather orthogonal 2x2 (Food waste -> Central AD) ---
    sub_fc = s22[s22.pair == 'scale_FW_to_Central']
    cells_g = [
        (sub_fc['D_00'].to_numpy(), 'FW mix\n7.8', C['foodwaste']),
        (sub_fc['D_01_vol_only'].to_numpy(), 'FW mix\n475', C['blue']),
        (sub_fc['D_10_mix_only'].to_numpy(), 'AD mix\n7.8', C['sand']),
        (sub_fc['D_11_both'].to_numpy(), 'AD mix\n475', C['inject']),
    ]
    all_g2 = np.concatenate([x[0] for x in cells_g])
    for i, (arr_c, _, col_c) in enumerate(cells_g):
        g_2x2.boxplot([arr_c], positions=[i], widths=0.45, patch_artist=True, showfliers=False,
                      boxprops={'facecolor': col_c, 'alpha': 0.30, 'edgecolor': col_c, 'lw': 0.7},
                      medianprops={'color': INK, 'lw': 1.0})
        g_2x2.scatter(i + np.linspace(-0.13, 0.13, len(arr_c)), arr_c, s=7, color=col_c, edgecolor='white', lw=0.2, zorder=4)
        g_2x2.text(i, arr_c.max() + 0.007, f'{arr_c.mean():.3f}', ha='center', va='bottom', fontsize=7.0, weight='bold')
    g_2x2.set_xticks(range(4), [x[1] for x in cells_g])
    g_2x2.set_xlabel('Spatial mix / total (TWh raw)')
    g_2x2.set_ylim(max(0.05, all_g2.min() - 0.025), all_g2.max() + 0.038)
    g_2x2.set_ylabel('2035 fossil displaced\n(MWh MWh$^{-1}$ raw)')
    grid(g_2x2)

    # --- h: 2D Spatial-Lock-In vs Volume-Scale Phase Plane (ALL 36 Weather Years, Fleet & Central AD!) ---
    sub_fl = s22[s22.pair == 'scale_FW_to_Fleet']
    xm_fl, yt_fl = (-sub_fl['phi_mix']).to_numpy(), (-sub_fl['phi_total']).to_numpy()
    xm_ad, yt_ad = (-sub_fc['phi_mix']).to_numpy(), (-sub_fc['phi_total']).to_numpy()

    lim_x = max(0.068, float(max(xm_fl.max(), xm_ad.max())) * 1.18)
    lim_y = max(0.048, float(max(yt_fl.max(), yt_ad.max())) * 1.24)
    lim_d = min(lim_x, lim_y)
    h.fill([0.0, 0.0, lim_d], [0.0, lim_d, lim_d], facecolor='#FCF6E8', lw=0, zorder=0)
    h.fill([0.0, lim_x, lim_x, lim_d], [0.0, 0.0, lim_y, lim_d], facecolor='#F2EFFA', lw=0, zorder=0)
    h.plot([0.0, lim_d], [0.0, lim_d], color=INK, lw=0.85, ls='--', zorder=2)

    h.scatter(xm_fl, yt_fl, s=14, color=C['fleet'], edgecolor='white', lw=0.3, alpha=0.72, label='→ Fleet (162 TWh)', zorder=3)
    h.scatter(xm_ad, yt_ad, s=14, color=C['inject'], edgecolor='white', lw=0.3, alpha=0.72, label='→ Central AD (475)', zorder=3)
    h.scatter([xm_fl.mean()], [yt_fl.mean()], s=46, marker='D', facecolor='white', edgecolor='#4D3682', lw=1.45, zorder=5)
    h.scatter([xm_ad.mean()], [yt_ad.mean()], s=46, marker='D', facecolor='white', edgecolor='#125C55', lw=1.45, zorder=5)

    sh_fl = 100.0 * xm_fl.mean() / max(xm_fl.mean() + yt_fl.mean(), 1e-9)
    sh_ad = 100.0 * xm_ad.mean() / max(xm_ad.mean() + yt_ad.mean(), 1e-9)
    h.text(0.002, lim_y * 0.72, 'Scale\n> 50%', fontsize=7.0, color='#9B6B1D', ha='left', va='top', linespacing=1.02)
    h.text(lim_x * 0.97, 0.002, f'Fleet: {sh_fl:.0f}% mix\nAD: {sh_ad:.0f}% mix', fontsize=7.0, weight='bold',
           color=INK, ha='right', va='bottom', linespacing=1.06,
           bbox=dict(facecolor='white', edgecolor='none', alpha=0.82, pad=0.35), zorder=6)

    h.set_xlim(0.0, lim_x)
    h.set_ylim(0.0, lim_y)
    h.set_xlabel('Spatial drop $|\\phi_{\\rm mix}|$ (MWh MWh$^{-1}$)')
    h.set_ylabel('Scale drop $|\\phi_{\\rm vol}|$\n(MWh MWh$^{-1}$)')
    h.legend(loc='upper left', fontsize=7.0, handletextpad=0.2, labelspacing=0.14, frameon=True,
             facecolor='white', edgecolor='none', framealpha=0.86)

    for axis_obj, ltr in zip([a, b, d_ax, g_w, g_2x2, h], 'abdfgh'):
        label(f, axis_obj, ltr)
    label(f, e_left, 'e', x_abs=93.5, y_abs=72.8)
    label(f, c, 'c', x_abs=132.0, y_abs=4.2)
    export(f, 'fig3_spatial_scale')


def fig4_boundaries():
    pbw = read('portfolios_by_weather')
    ps = read('portfolio_trajectory_summary')
    c30 = read('country_30_summary')
    ht = read('chp_heat_counterfactuals_v39')
    jc = read('joint_cocredit_2035_by_weather')
    ra = read('rollout_annual_2028_2035')
    rc = read('rollout_cumulative_2028_2035')

    dc = pbw[pbw.tag == 'Central'].copy()
    pc = ps[ps.tag == 'Central'].set_index('year').loc[YEARS]

    f = fig(185)
    a = ax(f, 13.5, 6.0, 43.5, 29.0)
    c = ax(f, 13.5, 47.0, 43.5, 27.5)
    b_w, b_h = 56.8, 36.2
    b_maps = [ax(f, 62.0 + 59.2 * (k % 2), 6.0 + 38.2 * (k // 2), b_w, b_h) for k in range(4)]

    d_ax = ax(f, 13.5, 95.5, 41.5, 31.5)
    e = ax(f, 77, 95.5, 36, 31.5)
    f_ax = ax(f, 127, 95.5, 51, 31.5)

    g_yr = ax(f, 13.5, 142.0, 51.5, 31.5)
    g_tot = ax(f, 77, 142.0, 27, 31.5)
    h = ax(f, 125, 142.0, 53, 31.5)

    # --- a: Continental h0 vs h* thresholds (Europe-30 Central AD) ---
    a.axhspan(0, 100, color=C['teal'], alpha=0.08, lw=0)
    q = dc.assign(hmatch=dc['h_match_grid'] * 100.0, hzero=dc['h_zero'] * 100.0)
    band(a, q, 'hmatch', C['teal'], 'Match grid ($h_*$)')
    band(a, q, 'hzero', C['blue'], 'Net zero ($h_0$)', marker='s')
    a.axhline(100, color=GREY, ls='--', lw=0.75)
    a.axhline(0, color=GREY, lw=0.5)
    hm35 = float(q[q.year == 2035]['hmatch'].mean())
    hz35 = float(q[q.year == 2035]['hzero'].mean())
    a.text(2035.1, hm35 + 8.0, f'{hm35:.0f}%', fontsize=7.0, color=C['teal'], ha='right', va='bottom', weight='bold')
    a.text(2035.1, hz35 + 6.0, f'{hz35:.0f}%', fontsize=7.0, color=C['blue'], ha='right', va='bottom', weight='bold')
    a.set_ylim(-15, max(210.0, float(q['hmatch'].max()) + 28.0))
    yearaxis(a, short=True)
    a.set_ylabel('Heat threshold (%)')
    a.legend(loc='upper left', fontsize=7.0, handlelength=1.0, labelspacing=0.18)
    grid(a)

    # --- c: 2035 Net abatement surface (h x lambda) ---
    av35 = float(pc.loc[2035, 'avoided_GWP100_mean'])
    hx = np.linspace(0, 1.0, 101)
    ly = np.linspace(0, 0.05, 101)
    H_grid, L_grid = np.meshgrid(hx, ly)
    Z = av35 + H_grid * HEAT_COEF - L_grid * RHO * GWP100_BIO
    im_c = c.pcolormesh(H_grid * 100.0, L_grid * 100.0, Z, cmap=DIV,
                        norm=colors.TwoSlopeNorm(vmin=min(-0.02, float(Z.min())), vcenter=0.0, vmax=float(Z.max())),
                        shading='auto', rasterized=True)
    cs = c.contour(H_grid * 100.0, L_grid * 100.0, Z, levels=[0.0], colors=INK, linewidths=0.95)
    c.text(22.0, 3.22, 'Zero', fontsize=7.0, rotation=52, ha='center', va='center', color=INK,
           bbox=dict(facecolor='white', edgecolor='none', alpha=0.78, pad=0.25), zorder=4)
    c.plot(25.0, 2.5, 'o', color='white', mec=INK, ms=3.4)
    c.text(29.0, 2.45, '25%, 2.5%', fontsize=7.0, va='center', ha='left')
    c.set_xlabel('Effective heat use (%)')
    c.set_ylabel('Methane intensity (%)')
    cb_c = f.colorbar(im_c, cax=ax(f, 13.5, 83.8, 43.5, 2.0), orientation='horizontal')
    cb_c.set_ticks([-0.04, 0.0, 0.08, 0.16])
    cb_c.set_label('2035 net abatement (t CO$_2$e MWh$^{-1}$)', fontsize=7.0)
    cb_c.ax.tick_params(labelsize=7.0)

    # --- b: Elongated 2x2 Europe-30 Map Quartet of national h* (2028-2035), right-aligned with f & h ---
    hb = [
        ('≤50%', '#116A5B'), ('50–100%', '#76C7B7'), ('100–135%', '#F0C689'),
        ('135–160%', '#E08660'), ('>160%', '#B03A2E'),
    ]
    cm_b = colors.ListedColormap([x[1] for x in hb])
    nm_b = colors.BoundaryNorm([0.5, 1.5, 2.5, 3.5, 4.5, 5.5], 5)
    for ax_m, y in zip(b_maps, YEARS):
        t = c30[c30.year == y].set_index('country')['h_match_grid_pct'].to_dict()
        n_feas = sum(1 for v in t.values() if v <= 100.0)
        cls = {}
        for cnt, hv in t.items():
            k_c = 'UK' if cnt == 'GB' else cnt
            bin_v = 1 + (hv > 50.0) + (hv > 100.0) + (hv > 135.0) + (hv > 160.0)
            cls[k_c] = float(bin_v)
        countrymap(ax_m, cls, cmap=cm_b, norm=nm_b, extent='pan_europe', aspect=0.75, target_wh=b_w / b_h)
        (x0, x1), (y0, y1) = ax_m.get_xlim(), ax_m.get_ylim()
        ax_m.text(x0 + 0.018 * (x1 - x0), y1 - 0.025 * (y1 - y0), f'{y} · {n_feas}/30 ≤ 100%',
                  fontsize=7.0, weight='bold', va='top', ha='left', zorder=6,
                  bbox=dict(facecolor='white', edgecolor='none', alpha=0.90, pad=0.6))
        if y == 2035:
            for c_k, lon_k, lat_k, off_k in [
                ('FR', 2.4, 46.6, (-8.8, 45.2)),
                ('DE', 10.3, 51.1, (0.8, 58.8)),
                ('PL', 19.3, 52.1, (29.2, 56.5)),
                ('IT', 12.6, 42.6, (22.0, 40.0)),
            ]:
                if c_k in t:
                    ax_m.annotate(f'{c_k} {t[c_k]:.0f}%', xy=laea(lon_k, lat_k), xytext=laea(*off_k),
                                  fontsize=7.0, ha='center', va='center', color=INK, weight='bold',
                                  bbox=dict(facecolor='white', edgecolor='none', alpha=0.88, pad=0.35),
                                  arrowprops=dict(arrowstyle='-', lw=0.55, color=INK), zorder=6)

    lg_b = ax(f, 62.0, 81.2, 116.0, 6.2)
    lg_b.axis('off')
    lg_b.legend(
        handles=[Patch(facecolor=col, edgecolor='#64748B', lw=0.35, label=lab_h) for lab_h, col in hb],
        title='Weather-mean heat recovery $h_*$ needed to match gas-grid injection (Europe-30):',
        title_fontsize=7.0, loc='center', ncol=5, fontsize=7.0, handlelength=0.85, columnspacing=0.75
    )

    # --- d: 36-weather box-and-jitter heat counterfactuals in 2035 ---
    ht35 = ht[ht.year == 2035]
    zc_vals = ht35[(ht35.heat_counterfactual == 'zero_carbon_heat') & np.isclose(ht35.h, 0.0)]['site_net_t_per_MWh']
    d_ax.axhspan(zc_vals.min(), zc_vals.max(), color='#E2E8F0', alpha=0.85, lw=0, zorder=1)
    d_ax.axhline(0.0, color=INK, lw=0.55, zorder=2)
    inj_35_mean = float(pc.loc[2035, 'net_grid_GWP100_mean'])
    d_ax.axhline(inj_35_mean, color=C['inject'], ls='--', lw=0.85, zorder=2)
    d_ax.text(2.44, inj_35_mean + 0.005, f'Gas grid: {inj_35_mean:.3f}', fontsize=7.0, color=C['inject'], ha='right', va='bottom', weight='bold')

    tiers_h = [0.25, 0.50, 1.00]
    for idx_h, hv in enumerate(tiers_h):
        for dx_h, cf_key, cf_col in [(-0.17, 'gas_boiler_90pct', C['teal']), (0.17, 'electric_heat_pump_COP3', C['blue'])]:
            arr_cf = ht35[(ht35.heat_counterfactual == cf_key) & np.isclose(ht35.h, hv)]['site_net_t_per_MWh'].to_numpy()
            px = idx_h + dx_h
            d_ax.boxplot([arr_cf], positions=[px], widths=0.26, patch_artist=True, showfliers=False,
                         boxprops={'facecolor': cf_col, 'alpha': 0.32, 'edgecolor': cf_col, 'lw': 0.7},
                         medianprops={'color': INK, 'lw': 1.0}, whiskerprops={'color': cf_col, 'lw': 0.65},
                         capprops={'color': cf_col, 'lw': 0.65}, zorder=3)
            d_ax.scatter(px + np.linspace(-0.06, 0.06, len(arr_cf)), arr_cf, s=6, color=cf_col, alpha=0.65, lw=0, zorder=4)
    d_ax.set_xticks(range(3), ['25%', '50%', '100%'])
    d_ax.set_xlim(-0.48, 2.50)
    d_ax.set_ylim(-0.032, 0.235)
    d_ax.set_xlabel('Effective heat use (%)')
    d_ax.set_ylabel('2035 net abatement\n(t CO$_2$e MWh$^{-1}$)')
    d_ax.legend(handles=[
        Patch(facecolor=C['teal'], alpha=0.55, edgecolor=C['teal'], label='90% gas boiler'),
        Patch(facecolor=C['blue'], alpha=0.55, edgecolor=C['blue'], label='COP 3 heat pump'),
        Patch(facecolor='#CBD5E1', alpha=0.9, label='Zero-carbon / h=0'),
    ], loc='upper left', bbox_to_anchor=(-0.02, 0.84), fontsize=7.0, handlelength=0.85, labelspacing=0.16)
    grid(d_ax)

    # --- e: 2035 co-product credit packages at h=0 (36-weather mean & range) ---
    pkgs_e = [
        ('Primary (0 co-credit)', 'Primary (h=0)', C['power']),
        ('H2 credit only (11 kg/kg LHV)', 'H$_2$ (11 kg)', C['blue']),
        ('Import credit only (0.3 t/MWhe)', 'Imports (0.3)', C['grey']),
        ('Combined central (11 kg/kg + 0.3 t)', 'H$_2$+Imp. mid', C['teal']),
        ('Maximal credits (12 kg/kg + 0.5 t)', 'H$_2$+Imp. max', C['navy']),
    ]
    jc0 = jc[np.isclose(jc.h, 0.0)]
    for i, (pk, plab, col_e) in enumerate(pkgs_e):
        arr_e = jc0[jc0.package == pk]['site_net'].to_numpy()
        mu_e = float(arr_e.mean())
        e.barh(i, mu_e, height=0.56, color=col_e, alpha=0.76)
        e.errorbar(mu_e, i, xerr=[[mu_e - arr_e.min()], [arr_e.max() - mu_e]], fmt='none', ecolor=INK, elinewidth=0.68, capsize=1.6, zorder=4)
    e.axvline(0, color=INK, lw=0.6)
    e.set_yticks(range(len(pkgs_e)), [x[1] for x in pkgs_e])
    e.invert_yaxis()
    e.set_xlabel('2035 site net abatement\n(t CO$_2$e MWh$^{-1}$)')
    grid(e, 'x')

    # --- f: Grouped heat-tier x co-credit packages vs Gas grid parity ---
    combos_f = [
        ('Primary (0 co-credit)', 'No co-credit', '#8FA3B5'),
        ('Combined central (11 kg/kg + 0.3 t)', 'H$_2$ (11) + Imp (0.3)', C['blue']),
        ('Maximal credits (12 kg/kg + 0.5 t)', 'H$_2$ (12) + Imp (0.5)', C['navy']),
    ]
    hs_f = [0.0, 0.25, 0.50, 1.00]
    xf_pos = np.arange(len(hs_f))
    f_ax.axhline(0.0, color=INK, lw=0.55, zorder=2)
    f_ax.axhline(inj_35_mean, color=C['inject'], lw=1.1, ls='--', zorder=3)
    top_max_bar = 0.0
    for k_idx, (pk, clab_f, col_f) in enumerate(combos_f):
        means_f, lo_f, hi_f = [], [], []
        for hv in hs_f:
            arr_f = jc[(jc.package == pk) & np.isclose(jc.h, hv)]['site_net'].to_numpy()
            mu_f = float(arr_f.mean())
            means_f.append(mu_f)
            lo_f.append(mu_f - float(arr_f.min()))
            hi_f.append(float(arr_f.max()) - mu_f)
        px_f = xf_pos + (k_idx - 1) * 0.25
        f_ax.bar(px_f, means_f, width=0.22, color=col_f, alpha=0.86, label=clab_f, zorder=3)
        f_ax.errorbar(px_f, means_f, yerr=[lo_f, hi_f], fmt='none', ecolor=INK, elinewidth=0.6, capsize=1.5, zorder=4)
        if k_idx == 2:
            top_max_bar = means_f[-1]
    lead_max = inj_35_mean - top_max_bar
    f_ax.text(-0.42, inj_35_mean + 0.005, f'Gas grid: {inj_35_mean:.3f}', fontsize=7.0, color=C['inject'], weight='bold', va='bottom', ha='left')
    f_ax.annotate(f'{lead_max:+.3f}\nlead', xy=(3.25, 0.5 * (top_max_bar + inj_35_mean)), xytext=(2.05, 0.175),
                  fontsize=7.0, color='#0E5A4D', weight='bold', ha='center', va='top', linespacing=1.02,
                  arrowprops=dict(arrowstyle='->', lw=0.65, color='#0E5A4D'))
    f_ax.set_xticks(xf_pos, ['0%', '25%', '50%', '100%'])
    f_ax.set_xlim(-0.52, 3.52)
    f_ax.set_ylim(-0.032, 0.235)
    f_ax.set_xlabel('Effective heat use (%)')
    f_ax.set_ylabel('2035 net abatement (t CO$_2$e MWh$^{-1}$)')
    f_ax.legend(loc='upper left', bbox_to_anchor=(-0.02, 0.84), fontsize=7.0, handlelength=0.85, labelspacing=0.16)
    grid(f_ax)

    # --- g: 2028-2035 Gradual Transition Ramp (162 -> 447 TWh) Annual Abatement Cohorts (g_yr) + 8-yr Total (g_tot) ---
    ra_rmp = ra[ra.portfolio_basis == 'Gradual_Transition_Ramp']
    piv_ab = ra_rmp.pivot(index='year', columns='strategy', values='net_abatement_MtCO2e')
    piv_n = ra_rmp[ra_rmp.strategy == 'Zero_Crossing_Triage'].set_index('year')['active_power_countries']
    x_yr = np.arange(len(piv_ab))
    g_yr.axhline(0.0, color=INK, lw=0.55, zorder=2)
    g_yr.bar(x_yr - 0.25, piv_ab['Immediate_Grid_Injection'], width=0.24, color=C['inject'], alpha=0.88, label="Gas grid from '28", zorder=3)
    g_yr.bar(x_yr,        piv_ab['Zero_Crossing_Triage'],     width=0.24, color=C['switch'], alpha=0.88, label='Zero-cross triage', zorder=3)
    g_yr.bar(x_yr + 0.25, piv_ab['Lock_in_Power'],            width=0.24, color=C['power'],  alpha=0.88, label='Lock-in power', zorder=3)
    y_max_gyr = float(piv_ab['Immediate_Grid_Injection'].max())
    for idx_y, yr_val in enumerate(piv_ab.index):
        g_yr.text(idx_y, -0.22 * y_max_gyr, str(int(piv_n.loc[yr_val])), fontsize=7.0, ha='center', va='center', color=C['switch'], weight='bold')
    g_yr.text(-0.45, -0.10 * y_max_gyr, 'Countries in power:', fontsize=7.0, ha='left', va='center', color=C['switch'])
    g_yr.set_xticks(x_yr, [f"'{str(yr)[2:]}" for yr in piv_ab.index])
    g_yr.set_xlim(-0.58, 7.58)
    g_yr.set_ylim(-0.32 * y_max_gyr, y_max_gyr * 1.44)
    g_yr.set_xlabel('Year (illustrative ramp)')
    g_yr.set_ylabel('Annual net abatement\n(Mt CO$_2$e yr$^{-1}$)')
    g_yr.legend(loc='upper left', ncol=2, fontsize=7.0, handlelength=0.8, columnspacing=0.50, labelspacing=0.14)
    grid(g_yr)

    rc_rmp = rc[rc.portfolio_basis == 'Gradual_Transition_Ramp'].set_index('strategy')
    rc_ad = rc[rc.portfolio_basis == 'PanEurope_Central_AD'].set_index('strategy')
    strats_g = ['Lock_in_Power', 'Zero_Crossing_Triage', 'Immediate_Grid_Injection']
    tot_vals = [float(rc_rmp.loc[sk, 'net_abatement_MtCO2e']) for sk in strats_g]
    tot_cols = [C['power'], C['switch'], C['inject']]
    x_tot = np.arange(3)
    g_tot.bar(x_tot, tot_vals, width=0.54, color=tot_cols, alpha=0.88, zorder=3)
    ymax_gt = max(tot_vals) * 1.34
    for i_t, v_t in enumerate(tot_vals):
        g_tot.text(i_t, max(v_t, 0.0) + ymax_gt * 0.02, f'{v_t:.0f}', fontsize=7.0, ha='center', va='bottom', color=tot_cols[i_t], weight='bold')
    gain_keep = tot_vals[2] - tot_vals[0]
    gain_sw = tot_vals[2] - tot_vals[1]
    g_tot.plot([0, 0, 2, 2], [max(tot_vals[0], 0.0) + ymax_gt * 0.14, ymax_gt * 0.90, ymax_gt * 0.90, tot_vals[2] + ymax_gt * 0.10], color=INK, lw=0.65)
    g_tot.text(1.0, ymax_gt * 0.91, f'+{gain_keep:.0f} Mt', fontsize=7.0, ha='center', va='bottom', color=C['inject'], weight='bold')
    g_tot.plot([1, 1, 1.85], [tot_vals[1] + ymax_gt * 0.11, tot_vals[1] + ymax_gt * 0.19, tot_vals[1] + ymax_gt * 0.19], color=MUTED, lw=0.55)
    g_tot.text(1.38, tot_vals[1] + ymax_gt * 0.20, f'+{gain_sw:.0f}', fontsize=7.0, ha='center', va='bottom', color=MUTED)
    g_tot.set_xticks(x_tot, ['Power', 'Triage', 'Grid'])
    g_tot.set_ylim(0, ymax_gt)
    g_tot.set_xlabel('Ramp total')
    g_tot.set_ylabel('Cumulative (Mt)')
    grid(g_tot)

    # --- h: 2028-2035 Cumulative Net Abatement (Mt CO2e) across Existing Fleet, Illustrative Ramp & Full Potential Ceiling ---
    rc_fl = rc[rc.portfolio_basis == 'Existing_Biogas_Fleet'].set_index('strategy')
    strats_h = [
        ('Lock_in_Power', 'Lock-in power'),
        ('Switch_2033', 'Switch 2033'),
        ('Zero_Crossing_Triage', 'Zero-cross triage'),
        ('Immediate_Grid_Injection', 'Gas grid (2028)'),
    ]
    yh = np.arange(len(strats_h))
    fl_ab = [float(rc_fl.loc[sk, 'net_abatement_MtCO2e']) for sk, _ in strats_h]
    rm_ab = [float(rc_rmp.loc[sk, 'net_abatement_MtCO2e']) for sk, _ in strats_h]
    ad_ab = [float(rc_ad.loc[sk, 'net_abatement_MtCO2e']) for sk, _ in strats_h]
    fl_gain = fl_ab[3] - fl_ab[0]
    rm_gain = rm_ab[3] - rm_ab[0]
    ad_gain = ad_ab[3] - ad_ab[0]
    h.barh(yh - 0.28, fl_ab, height=0.22, color=C['fleet'], alpha=0.88, label=f'Existing fleet (+{fl_gain:.0f} Mt)')
    h.barh(yh,        rm_ab, height=0.22, color=C['inject'], alpha=0.90, label=f'Illustrative ramp (+{rm_gain:.0f} Mt)')
    h.barh(yh + 0.28, ad_ab, height=0.22, color='#9BBBC7', alpha=0.85, edgecolor='#527382', lw=0.35, label=f'Potential ceiling (+{ad_gain:.0f} Mt)')
    xmax_h = max(ad_ab) * 1.24
    for i_h in range(len(strats_h)):
        dy_top = -0.32 if i_h == 0 else -0.28
        dy_mid = 0.02 if i_h == 0 else 0.0
        dy_bot = 0.32 if i_h == 0 else 0.28
        h.text(fl_ab[i_h] + 9.0, i_h + dy_top, f'{fl_ab[i_h]:.0f}', fontsize=7.0, va='center', ha='left', color=C['fleet'])
        h.text(rm_ab[i_h] + 9.0, i_h + dy_mid, f'{rm_ab[i_h]:.0f}', fontsize=7.0, va='center', ha='left', weight='bold', color='#125C55')
        h.text(ad_ab[i_h] + 9.0, i_h + dy_bot, f'{ad_ab[i_h]:.0f}', fontsize=7.0, va='center', ha='left', color=MUTED)
    h.set_yticks(yh, [s_[1] for s_ in strats_h])
    h.set_ylim(3.55, -0.58)
    h.set_xlim(0, xmax_h)
    h.set_xlabel('2028–35 cumulative abatement (Mt CO$_2$e)')
    h.legend(loc='upper right', fontsize=7.0, handlelength=0.85, labelspacing=0.14)
    grid(h, 'x')

    for axis_obj, ltr in zip([a, b_maps[0], c, d_ax, e, f_ax, g_yr, h], 'abcdefgh'):
        label(f, axis_obj, ltr)
    export(f, 'fig4_boundaries')


if __name__ == '__main__':
    jobs = {'1': fig1_trajectory, '2': fig2_mechanism, '3': fig3_spatial_scale, '4': fig4_boundaries}
    for k in sys.argv[1:] or jobs:
        jobs[k]()
