"""Reproduce main figures (Figs. 1-4) directly from source_data/ (Europe-30 / 46-zone, v26)."""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from scipy.interpolate import PchipInterpolator
from matplotlib import colors
from matplotlib.patches import Rectangle, Patch, FancyBboxPatch, PathPatch, Wedge
from matplotlib.path import Path as MplPath
from style_v26_en import (
    plt, fig, ax, label, grid, yearaxis, band, laea, countrymap, export, read, read_json, repel,
    C, YC, YC_WARM, SEQ, BLUE, WARM, DIV, INK, MUTED, GREY, GRID, MM, ribbon
)

YEARS = [2028, 2030, 2033, 2035]
RHO = 0.072
GWP100_BIO = 27.0
GWP20_BIO = 79.7
GAS_EF100 = 0.243023076
HEAT_COEF = 0.488 * GAS_EF100 / 0.90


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

    dc = pbw[pbw.tag == 'Central'].copy()
    pc = ps[ps.tag == 'Central'].set_index('year').loc[YEARS]
    pfl = ps[ps.tag == 'Fleet'].set_index('year').loc[YEARS]
    pfw = ps[ps.tag == 'Legacy15_FoodWaste'].set_index('year').loc[YEARS]

    f = fig(182)
    # Row 1: a (Plant-gate energy cascade, full height-matched with b), b (36-weather raincloud + Fleet/FW overlays)
    a = ax(f, 1.5, 6.5, 94.0, 50.5)
    b = ax(f, 109.0, 6.5, 69.0, 43.5)
    # Row 2: c (Europe-30 avoided-emission erosion map + concentric radial fuel-mix gauge), d (Pathway net abatement)
    c = ax(f, 1.5, 67.5, 51.0, 41.5)
    c_rad = ax(f, 54.0, 67.5, 41.0, 46.5)
    d = ax(f, 109.0, 67.5, 69.0, 43.0)
    # Row 3: e (Unified horizontal methane-tolerance spectrum), f (Continental TWh fossil displacement vs REPowerEU)
    e = ax(f, 13.0, 130.5, 81.5, 42.5)
    f_ax = ax(f, 109.0, 130.5, 69.0, 42.5)

    xs_yr = np.array(YEARS, float)
    xf_yr = np.linspace(2028, 2035, 160)

    # --- a: Plant-Gate Energy Conversion & Quantitative Fossil-Displacement Cascade ---
    # y=0 aligns with Panel b's bottom spine (y=50.0 mm); y=84 aligns with Panel b's top (y=6.5 mm);
    # y=-14 aligns with Panel b's x-axis label ('Target year' at y~57 mm).
    a.set_xlim(0.0, 106.5)
    a.set_ylim(-14.0, 84.0)
    a.axis('off')
    d28 = float(pc.loc[2028, 'D_mean'])
    d35 = float(pc.loc[2035, 'D_mean'])
    k_raw = 0.9408
    dsl = k_raw * (0.6603 / 0.8299)

    a.text(8.1, 83.6, 'Plant gate', fontsize=7.0, weight='bold', color=MUTED, ha='center', va='top')
    a.text(40.8, 83.6, 'Conversion & use', fontsize=7.0, weight='bold', color=MUTED, ha='center', va='top')
    a.text(83.5, 83.6, 'Fossil displaced', fontsize=7.0, weight='bold', color=MUTED, ha='center', va='top')

    a.add_patch(FancyBboxPatch(
        (19.4, 0.2), 86.5, 76.8,
        boxstyle='round,pad=0.0,rounding_size=2.2',
        facecolor='#FAFBFD', edgecolor='#CBD5E1', lw=0.6, ls='--', zorder=0
    ))
    a.add_patch(FancyBboxPatch(
        (0.5, 6.0), 15.2, 65.5,
        boxstyle='round,pad=0.0,rounding_size=2.3',
        facecolor='#F1F5F9', edgecolor='#94A3B8', lw=0.75, zorder=2
    ))
    a.add_patch(FancyBboxPatch(
        (0.5, 6.0), 15.2, 2.5,
        boxstyle='round,pad=0.0,rounding_size=0.8',
        facecolor='#64748B', edgecolor='none', zorder=3
    ))
    a.add_patch(Rectangle((4.3, 55.5), 7.6, 6.0, facecolor='#CBD5E1', edgecolor='#475569', lw=0.65, zorder=3))
    a.add_patch(Wedge((8.1, 61.5), 3.8, 0, 180, facecolor='#99D5C9', edgecolor='#1F9E89', lw=0.7, zorder=4))
    a.plot([4.1, 12.1], [61.5, 61.5], color='#475569', lw=0.6, zorder=5)
    a.plot([8.1, 8.1, 10.6], [65.3, 67.2, 67.2], color='#1F9E89', lw=0.7, zorder=4)

    a.text(8.1, 45.8, '1.0', fontsize=8.6, weight='bold', color=INK, ha='center', va='center', zorder=5)
    a.text(8.1, 37.0, 'MWh', fontsize=7.4, weight='bold', color=INK, ha='center', va='center', zorder=5)
    a.text(8.1, 22.8, 'Raw\nbiogas', fontsize=7.0, color=MUTED, ha='center', va='center', linespacing=1.08, zorder=5)

    card_specs = [
        (63.4, 45.5, C['power'],  '#FDF5F4', '#EABFB9', '#992F24', 'On-site engine', '$\\eta_e$=40% · 0.4 MWh$_e$'),
        (38.6, 38.6, C['inject'], '#F1FAF8', '#A7DFD4', '#116A5B', 'Grid upgrading', '$K$=0.94 · 1:1 gas'),
        (13.8, 31.7, C['truck'],  '#F2F7FB', '#B3CDE0', '#24526B', 'CNG freight',    'vs road diesel'),
    ]
    for yc_card, y_hub_out, col_acc, bg_card, ec_card, txt_col, title_s, sub_s in card_specs:
        xm_b = 18.5
        p_bez = MplPath(
            [(15.7, y_hub_out), (xm_b, y_hub_out), (xm_b - 0.4, yc_card), (21.2, yc_card)],
            [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4]
        )
        a.add_patch(PathPatch(p_bez, facecolor='none', edgecolor=col_acc, lw=1.25, alpha=0.82, zorder=2))
        a.scatter([15.7], [y_hub_out], s=8, color=col_acc, edgecolor='white', lw=0.35, zorder=4)
        ch = 19.2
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
        a.text(24.2, yc_card + 3.8, title_s, fontsize=7.0, weight='bold', color=txt_col, ha='left', va='center', zorder=5)
        a.text(24.2, yc_card - 4.0, sub_s, fontsize=7.0, color=MUTED, ha='left', va='center', zorder=5)
        a.plot([61.6, 64.6], [yc_card, yc_card], color=col_acc, lw=0.85, alpha=0.75, zorder=2)

    gx0 = 64.6
    gw_unit = 33.2
    for frac_g in (0.5, 1.0):
        xg = gx0 + frac_g * gw_unit
        a.plot([xg, xg], [0.6, 74.8], color='#E2E8F0', lw=0.5, ls=':', zorder=1)
    a.plot([gx0, gx0], [0.6, 75.0], color='#64748B', lw=0.7, zorder=4)
    a.plot([gx0, gx0 + gw_unit], [0.6, 0.6], color='#64748B', lw=0.6, zorder=4)
    for frac_g, lab_g in [(0.0, '0'), (0.5, '0.5'), (1.0, '1.0')]:
        xg = gx0 + frac_g * gw_unit
        a.plot([xg, xg], [-1.0, 0.6], color='#64748B', lw=0.55, zorder=4)
        a.text(xg, -2.0, lab_g, fontsize=7.0, color=MUTED, ha='center', va='top')
    a.text(gx0 + 0.5 * gw_unit, -13.0, 'MWh MWh$^{-1}$ raw', fontsize=7.0, color=MUTED, ha='center', va='bottom')

    yc1 = 63.4
    w28, w35 = d28 * gw_unit, d35 * gw_unit
    a.add_patch(Rectangle((gx0, yc1 + 1.2), w28, 6.4, facecolor='#F2B8AF', edgecolor=C['power'], lw=0.65, ls='--', zorder=3))
    a.add_patch(Rectangle((gx0, yc1 - 7.4), w35, 6.6, facecolor='#9E2F23', edgecolor='none', zorder=4))
    a.text(gx0 + w28 + 1.0, yc1 + 4.4, f"'28: {d28:.2f}", fontsize=7.0, color='#A84336', ha='left', va='center', zorder=5)
    a.text(gx0 + w35 + 1.0, yc1 - 4.1, f"'35: {d35:.2f} (−73%)", fontsize=7.0, weight='bold', color='#8F281E', ha='left', va='center', zorder=5)

    yc2 = 38.6
    wg = k_raw * gw_unit
    a.add_patch(FancyBboxPatch((gx0, yc2 - 5.6), wg, 11.2, boxstyle='round,pad=0.0,rounding_size=1.0',
                               facecolor=C['inject'], edgecolor='#126E5F', lw=0.55, zorder=3))
    a.text(gx0 + 0.5 * wg, yc2, f'{k_raw:.2f} gas', fontsize=7.0, weight='bold', color='white', ha='center', va='center', zorder=5)

    yc3 = 13.8
    wd = dsl * gw_unit
    a.add_patch(FancyBboxPatch((gx0, yc3 - 5.6), wd, 11.2, boxstyle='round,pad=0.0,rounding_size=1.0',
                               facecolor=C['truck'], edgecolor='#23536D', lw=0.55, zorder=3))
    a.text(gx0 + 0.5 * wd, yc3, f'{dsl:.2f} diesel', fontsize=7.0, weight='bold', color='white', ha='center', va='center', zorder=5)

    # --- b: 36-weather raincloud trajectories (Central AD) + Fleet & Food-waste overlays ---
    wide = dc.pivot(index='weather', columns='year', values='D')
    order = wide[2028].rank(method='first').astype(int)
    off = {w: -0.52 + 0.38 * (rk - 1) / 35.0 for w, rk in order.items()}
    for w in wide.index:
        b.plot([y + off[w] for y in YEARS], [wide.loc[w, y] for y in YEARS], color=GREY, lw=0.38, alpha=0.52, zorder=1)
    for y in YEARS:
        v = wide[y].to_numpy()
        b.scatter([y + off[w] for w in wide.index], v, s=9.0, color=YC_WARM[y], edgecolor='white', lw=0.28, zorder=3)
        kde = gaussian_kde(v)
        gy = np.linspace(max(0.0, v.min() - 0.015), v.max() + 0.015, 120)
        dens = kde(gy)
        dens = dens / dens.max() * 0.54
        b.fill_betweenx(gy, y + 0.06, y + 0.06 + dens, color=YC_WARM[y], alpha=0.50, lw=0, zorder=2)
        b.plot([y + 0.06, y + 0.06], [gy.min(), gy.max()], color=YC_WARM[y], lw=0.6, zorder=2)
        mu = v.mean()
        b.plot([y + 0.06, y + 0.06 + 0.54], [mu, mu], color=INK, lw=1.15, zorder=4)
        y_lbl_off = {2028: 0.012, 2030: -0.052, 2033: -0.046, 2035: -0.004}[y]
        x_lbl_off = {2028: 0.66, 2030: 0.22, 2033: 0.22, 2035: 0.66}[y]
        b.text(y + x_lbl_off, mu + y_lbl_off, f'{mu:.3f}', fontsize=7.0,
               va='center', ha='left', weight='bold', color=INK,
               bbox=dict(facecolor='white', edgecolor='none', alpha=0.92, pad=0.35), zorder=6)

    b.plot(YEARS, pfw['D_mean'].to_numpy(), color=C['foodwaste'], ls='--', lw=1.25, marker='^', ms=3.4,
           mfc='white', mec=C['foodwaste'], mew=0.95, label='Food waste (7.8 TWh)', zorder=5)
    b.plot(YEARS, pfl['D_mean'].to_numpy(), color=C['fleet'], ls=':', lw=1.35, marker='s', ms=3.2,
           mfc='white', mec=C['fleet'], mew=0.95, label='Existing biogas fleet (162 TWh)', zorder=5)

    rel_drop_pct = 100.0 * (d35 - d28) / d28
    pct_28_30 = 100.0 * (float(pc.loc[2030, 'D_mean']) - d28) / (d35 - d28)
    b.axhline(k_raw, color=C['inject'], lw=1.0, ls='--', zorder=1)
    b.text(2027.15, k_raw + 0.025, f'Gas grid: {k_raw:.2f} MWh fossil gas', fontsize=7.0, color=C['inject'], weight='bold', va='bottom', ha='left')
    b.text(2027.15, 0.030, f"Central AD: 36/36 decline\n({rel_drop_pct:.1f}%; {pct_28_30:.0f}% in '28–'30)",
           fontsize=7.0, color=MUTED, va='bottom', ha='left', linespacing=1.05)
    b.legend(loc='upper right', bbox_to_anchor=(1.0, 0.84), fontsize=7.0, handlelength=1.4, labelspacing=0.18)
    b.set_xlim(2026.95, 2037.1)
    b.set_ylim(0.0, 1.10)
    b.set_xticks(YEARS)
    b.set_xlabel('Target year')
    b.set_ylabel('Fossil fuel displaced\n(MWh MWh$^{-1}$ raw biogas)')
    grid(b)

    # --- c: Europe-30 avoided-emission erosion map (left) + 270° concentric radial fuel-mix gauge (right) ---
    c30_c = read('country_30_summary')
    cap_tbl = read('eraa_capacities_46zones').set_index('technology')
    coal_gw28 = float(cap_tbl.loc['Coal and lignite', '2028'])
    coal_gw35 = float(cap_tbl.loc['Coal and lignite', '2035'])

    a28_c30 = c30_c[c30_c.year == 2028].set_index('country')['avoided_GWP100']
    a35_c30 = c30_c[c30_c.year == 2035].set_index('country')['avoided_GWP100']
    drop_map = {('UK' if k == 'GB' else k): float((a28_c30[k] - a35_c30[k]) * 1000.0) for k in a28_c30.index}
    sm_c = countrymap(c, drop_map, cmap=SEQ, vmin=0.0, vmax=230.0, extent='pan_europe', aspect=0.86, target_wh=51.0 / 41.5)
    cb_c = f.colorbar(sm_c, cax=ax(f, 3.0, 110.2, 48.0, 2.0), orientation='horizontal')
    cb_c.set_ticks([0, 75, 150, 225])
    cb_c.set_label('Avoided-emission drop, −Δa (kg CO$_2$e MWh$^{-1}$)', fontsize=7.0, labelpad=1.6)
    cb_c.ax.tick_params(labelsize=7.0, length=1.8, pad=1.2)

    a28_eu_kg = float(pc.loc[2028, 'avoided_GWP100_mean']) * 1000.0
    a35_eu_kg = float(pc.loc[2035, 'avoided_GWP100_mean']) * 1000.0
    c.text(0.03, 0.96, f'Central a:\n{a28_eu_kg:.0f} → {a35_eu_kg:.0f} kg', transform=c.transAxes,
           fontsize=7.0, weight='bold', color='#125C55', ha='left', va='top', linespacing=1.02,
           bbox=dict(facecolor='white', edgecolor='none', alpha=0.84, pad=0.3), zorder=6)

    map_callouts_c = [
        ('PL', 19.3, 52.1, (29.8, 56.2), True),
        ('DE', 10.2, 51.2, (-3.2, 62.4), True),
        ('FR', 2.3, 46.6, (-7.4, 46.4), False),
        ('IT', 12.6, 42.6, (18.6, 35.6), False),
    ]
    for kc, lon_c, lat_c, (lon_t, lat_t), is_b in map_callouts_c:
        xa_m, ya_m = laea(lon_c, lat_c)
        xt_m, yt_m = laea(lon_t, lat_t)
        v_drop = drop_map[kc]
        c.plot([xa_m, xt_m], [ya_m, yt_m], color='#334155', lw=0.48, zorder=5)
        c.text(xt_m, yt_m, f'{kc} −{v_drop:.0f}', fontsize=7.0, weight='bold' if is_b else 'normal',
               color=INK, ha='center', va='center',
               bbox=dict(facecolor='white', edgecolor='none', alpha=0.86, pad=0.25), zorder=6)

    # Right sub-panel: 270° 4-horizon concentric radial fuel-mix gauge
    carriers = [
        ('Gas', pc['delta_gas_mean'].to_numpy(), '#C95443'),
        ('Lignite', pc['delta_lignite_mean'].to_numpy(), '#7A4935'),
        ('Hard coal', pc['delta_hard_coal_mean'].to_numpy(), '#2F3640'),
        ('Oil', pc['delta_oil_shale_mean'].to_numpy(), '#DF9F45'),
    ]
    c_mat = np.vstack([vals for _, vals, _ in carriers])
    d_tot_c = c_mat.sum(axis=0)
    gas_vals = c_mat[0]
    coal_oil_kwh = (d_tot_c - gas_vals) * 1000.0
    coal_drop_pct = 100.0 * (1.0 - coal_oil_kwh[-1] / coal_oil_kwh[0])

    c_rad.set_xlim(-20.5, 20.5)
    c_rad.set_ylim(-23.8, 22.7)
    c_rad.set_aspect('equal')
    c_rad._is_countrymap = True
    c_rad.axis('off')

    cx_r, cy_r = 2.4, 2.0
    d_full_gauge = 0.50
    ring_radii = [16.2, 13.3, 10.4, 7.5]
    rw_c = 2.25

    for j, (yr_r, r_out) in enumerate(zip(YEARS, ring_radii)):
        c_rad.add_patch(Wedge((cx_r, cy_r), r_out, -180.0, 90.0, width=rw_c,
                              facecolor='#EAEFF5', edgecolor='none', zorder=1))
        ang_cur = 90.0
        for _, vals_f, ccol_f in carriers:
            d_ang = 270.0 * float(vals_f[j]) / d_full_gauge
            if d_ang > 0.12:
                c_rad.add_patch(Wedge((cx_r, cy_r), r_out, ang_cur - d_ang, ang_cur, width=rw_c,
                                      facecolor=ccol_f, edgecolor='white', lw=0.28, zorder=3))
            ang_cur -= d_ang
        r_mid = r_out - 0.5 * rw_c
        is_end_yr = yr_r in (2028, 2035)
        c_rad.text(cx_r - 0.85, cy_r + r_mid, f"'{str(yr_r)[2:]} · {d_tot_c[j]:.2f}",
                   fontsize=7.0, weight='bold' if is_end_yr else 'normal',
                   color='#8F281E' if yr_r == 2035 else INK, ha='right', va='center', zorder=5)

    # Outer radial gauge ticks at 0.25 and 0.50 MWh/MWh
    r_outer0 = ring_radii[0]
    for val_tk, ang_tk, ha_tk, va_tk, dr_tk in [(0.25, -45.0, 'left', 'top', 0.9), (0.50, 180.0, 'right', 'center', 0.8)]:
        rad_tk = np.deg2rad(ang_tk)
        c_rad.plot([cx_r + (r_outer0 - rw_c) * np.cos(rad_tk), cx_r + (r_outer0 + 0.55) * np.cos(rad_tk)],
                   [cy_r + (r_outer0 - rw_c) * np.sin(rad_tk), cy_r + (r_outer0 + 0.55) * np.sin(rad_tk)],
                   color='#94A3B8', lw=0.55, zorder=4)
        c_rad.text(cx_r + (r_outer0 + dr_tk) * np.cos(rad_tk), cy_r + (r_outer0 + dr_tk) * np.sin(rad_tk),
                   f'{val_tk:.2f}', fontsize=7.0, color=MUTED, ha=ha_tk, va=va_tk, zorder=5)

    c_rad.text(cx_r, cy_r + 1.0, '−73%', fontsize=7.2, weight='bold', color='#8F281E', ha='center', va='center', zorder=5)
    c_rad.text(cx_r, cy_r - 1.5, 'total D', fontsize=7.0, color=MUTED, ha='center', va='center', zorder=5)

    c_rad.text(0.0, -17.6, f'Gas: {gas_vals[0]:.2f} → {gas_vals[-1]:.2f} MWh',
               fontsize=7.0, weight='bold', color='#A8382B', ha='center', va='center', zorder=5)
    c_rad.text(0.0, -21.2, f'Coal/oil: {coal_oil_kwh[0]:.0f} → {coal_oil_kwh[-1]:.0f} kWh (−{coal_drop_pct:.0f}%)',
               fontsize=7.0, weight='bold', color='#2F3640', ha='center', va='center', zorder=5)
    c_rad.text(0.0, -24.4, f'({coal_gw28:.0f} → {coal_gw35:.0f} GW coal retired)',
               fontsize=7.0, color=MUTED, ha='center', va='center', zorder=5)

    c_handles = [Patch(facecolor=ccol, edgecolor='none', label=cname) for cname, _, ccol in carriers]
    c_rad.legend(handles=c_handles, loc='lower right', bbox_to_anchor=(1.02, 0.96), ncol=4,
                 fontsize=7.0, handlelength=0.85, columnspacing=0.75, labelspacing=0.14)

    # --- d: Nature-style pathway column cascade crossing zero + flow ribbons + right step-bracket ---
    from matplotlib.patches import Polygon as MplPolygon
    from matplotlib.lines import Line2D
    d.axhspan(-0.056, 0.0, color='#FDF0EE', lw=0, zorder=0)
    d.text(-0.46, -0.049, "Net warming (< 0): 36/36 in '35", fontsize=7.0, color='#B43B2E', va='bottom', ha='left')

    g28_lo, g28_hi = float(pc.loc[2028, 'net_site_GWP100_mean']), float(pc.loc[2028, 'net_grid_GWP100_mean'])
    g35_lo, g35_hi = float(pc.loc[2035, 'net_site_GWP100_mean']), float(pc.loc[2035, 'net_grid_GWP100_mean'])
    gap28, gap35 = g28_hi - g28_lo, g35_hi - g35_lo

    cng28, cng35 = float(pc.loc[2028, 'net_CNG_diesel_GWP100_mean']), float(pc.loc[2035, 'net_CNG_diesel_GWP100_mean'])
    bw_d = 0.58
    x_cng, x_grd = 0.00, 0.92
    x_pwr = np.array([2.18, 3.12, 4.06, 5.00])

    # Left benchmark columns (2035 solid bar + 2028 dashed inner reference tick)
    d.add_patch(Rectangle((x_cng - 0.5 * bw_d, 0.0), bw_d, cng35,
                          facecolor=C['truck'], edgecolor='#23536D', lw=0.55, alpha=0.90, zorder=3))
    d.plot([x_cng - 0.5 * bw_d, x_cng + 0.5 * bw_d], [cng28, cng28], color='white', lw=0.75, ls=':', zorder=4)
    d.text(x_cng, cng35 + 0.005, f'+{cng35:.3f}', fontsize=7.0, weight='bold', color='#23536D', ha='center', va='bottom', zorder=6)

    d.add_patch(Rectangle((x_grd - 0.5 * bw_d, 0.0), bw_d, g35_hi,
                          facecolor=C['inject'], edgecolor='#116A5B', lw=0.55, alpha=0.90, zorder=3))
    d.plot([x_grd - 0.5 * bw_d, x_grd + 0.5 * bw_d], [g28_hi, g28_hi], color='white', lw=0.75, ls=':', zorder=4)
    d.text(x_grd, g35_hi + 0.005, f'+{g35_hi:.3f}', fontsize=7.0, weight='bold', color='#116A5B', ha='center', va='bottom', zorder=6)

    d.axvline(1.55, color='#CBD5E1', lw=0.65, ls='--', zorder=1)

    # Ribbon-linked Central AD power columns ('28 -> '30 -> '33 -> '35)
    c_means = pc['net_site_GWP100_mean'].to_numpy()
    c_mins = pc['net_site_GWP100_min'].to_numpy()
    c_maxs = pc['net_site_GWP100_max'].to_numpy()
    for j in range(3):
        xr0, xr1 = x_pwr[j] + 0.5 * bw_d, x_pwr[j + 1] - 0.5 * bw_d
        d.add_patch(MplPolygon([(xr0, 0.0), (xr0, c_means[j]), (xr1, c_means[j + 1]), (xr1, 0.0)],
                               closed=True, facecolor=C['power'], edgecolor='none', alpha=0.18, zorder=2))

    for j, (xp, vm, vlo, vhi) in enumerate(zip(x_pwr, c_means, c_mins, c_maxs)):
        bcol = '#A62626' if vm < 0 else C['power']
        ec_b = '#7F1D1D' if vm < 0 else '#992F24'
        yb0, yh = (vm, -vm) if vm < 0 else (0.0, vm)
        d.add_patch(Rectangle((xp - 0.5 * bw_d, yb0), bw_d, max(yh, 0.0018),
                              facecolor=bcol, edgecolor=ec_b, lw=0.55, alpha=0.88, zorder=3))
        xw_p = xp - 0.11
        d.plot([xw_p, xw_p], [vlo, vhi], color='#6E1A14', lw=0.75, zorder=5)
        for y_cap in (vlo, vhi):
            d.plot([xw_p - 0.06, xw_p + 0.06], [y_cap, y_cap], color='#6E1A14', lw=0.70, zorder=5)

    d.text(x_pwr[0], 0.44 * c_means[0], f'{c_means[0]:.3f}', fontsize=7.0, weight='bold',
           color='white', ha='center', va='center', zorder=6)
    d.text(x_pwr[-1], c_mins[-1] - 0.003, f'{c_means[-1]:.3f}'.replace('-', '−'), fontsize=7.0, weight='bold',
           color='#9E2424', ha='center', va='top', zorder=6)

    # Overlaid Food-waste & Biogas-fleet portfolio markers across '28-'35
    fw_m = pfw['net_site_GWP100_mean'].to_numpy()
    fl_m = pfl['net_site_GWP100_mean'].to_numpy()
    d.plot(x_pwr + 0.10, fw_m, color=C['foodwaste'], ls='--', lw=1.15, marker='^', ms=3.3,
           mfc='white', mec=C['foodwaste'], mew=0.9, zorder=5)
    d.plot(x_pwr + 0.10, fl_m, color=C['fleet'], ls=':', lw=1.25, marker='s', ms=3.1,
           mfc='white', mec=C['fleet'], mew=0.9, zorder=6)

    # Right-side Nature-style opportunity-cost step-bracket (Grid '35 vs Central '35)
    x_brk = 5.72
    d.plot([x_grd + 0.5 * bw_d, x_brk], [g35_hi, g35_hi], color='#1F9E89', lw=0.65, ls=':', zorder=2)
    d.plot([x_pwr[-1] + 0.5 * bw_d, x_brk], [g35_lo, g35_lo], color='#A62626', lw=0.65, ls=':', zorder=2)
    d.plot([5.46, x_brk, x_brk, 5.46], [g35_hi, g35_hi, g35_lo, g35_lo], color='#116A5B', lw=1.15, zorder=5)
    d.text(5.40, 0.104, f'Opportunity cost\n+{gap35:.3f} (×{gap35/gap28:.1f})', fontsize=7.0,
           weight='bold', color='#116A5B', ha='right', va='center', linespacing=1.06, zorder=6)

    d_handles = [
        Patch(facecolor=C['power'], edgecolor='#992F24', lw=0.5, label='Central AD power'),
        Line2D([0], [0], color=C['foodwaste'], ls='--', lw=1.15, marker='^', ms=3.3, mfc='white', mec=C['foodwaste'], label='Food-waste power'),
        Line2D([0], [0], color=C['fleet'], ls=':', lw=1.25, marker='s', ms=3.1, mfc='white', mec=C['fleet'], label='Biogas fleet'),
    ]
    d.legend(handles=d_handles, loc='upper right', bbox_to_anchor=(1.01, 1.02), ncol=1,
             fontsize=7.0, handlelength=1.25, labelspacing=0.14, borderpad=0.1)

    d.axhline(0, color=INK, lw=0.7, zorder=4)
    d.set_xlim(-0.56, 6.02)
    d.set_ylim(-0.056, 0.258)
    d.set_xticks([x_cng, x_grd, *x_pwr])
    d.set_xticklabels(['CNG', 'Grid', "'28", "'30", "'33", "'35"])
    d.set_xlabel("2035 biomethane benchmark | On-site power year")
    d.set_ylabel('Net abatement (t CO$_2$e MWh$^{-1}$ raw)')
    grid(d)

    # --- e: Unified horizontal methane-tolerance regime chart (Grid vs Site 2028-2035, GWP20 & GWP100) ---
    dc_lam = dc.assign(lam100=dc['lambda_zero_GWP100'] * 100.0, lam20=dc['lambda_zero_GWP20'] * 100.0)
    q100 = dc_lam.groupby('year')['lam100'].agg(['mean', 'min', 'max']).loc[YEARS]
    q20 = dc_lam.groupby('year')['lam20'].agg(['mean', 'min', 'max']).loc[YEARS]

    grid_lam100 = float(pc.loc[2035, 'lambda_zero_grid_GWP100_mean']) * 100.0
    grid_lam20 = float((k_raw * (0.243023076 + 0.015) - k_raw * 0.03 * pc.loc[2035, 'MEF_mean']) / (RHO * GWP20_BIO) * 100.0)
    site_lam100 = float(q100.loc[2035, 'mean'])
    ratio_margin = grid_lam100 / max(site_lam100, 1e-6)

    e.axvspan(1.0, 4.2, facecolor='#E8EEF5', edgecolor='#CBD5E1', hatch='////', lw=0.35, alpha=0.65, zorder=0)
    e.axvline(2.5, color=INK, ls='--', lw=0.85, zorder=5)

    y_rows_e = [4.18, 3.00, 2.12, 1.24, 0.36]
    bh_e = 0.48
    e.axhline(3.59, color='#CBD5E1', lw=0.6, ls=':', zorder=1)
    e.text(4.36, 3.59, 'Observed: 1.0–4.2% (dashed: 2.5%)', fontsize=7.0, color=MUTED, va='center', ha='left',
           bbox=dict(facecolor='white', edgecolor='none', alpha=0.90, pad=0.3), zorder=4)

    # Top benchmark row: Gas grid ('35)
    yg_r = y_rows_e[0]
    e.add_patch(Rectangle((0.0, yg_r - 0.5 * bh_e), grid_lam20, bh_e,
                          facecolor='#116A5B', edgecolor='white', lw=0.35, zorder=3))
    e.add_patch(Rectangle((grid_lam20, yg_r - 0.5 * bh_e), grid_lam100 - grid_lam20, bh_e,
                          facecolor=C['inject'], edgecolor='white', lw=0.35, alpha=0.82, zorder=3))
    e.plot([grid_lam100, grid_lam100], [yg_r - 0.5 * bh_e, yg_r + 0.5 * bh_e], color='#0D5247', lw=1.2, zorder=4)
    e.text(0.5 * (2.5 + grid_lam20), yg_r, f'{grid_lam20:.1f}%', fontsize=7.0, weight='bold',
           color='white', ha='center', va='center', zorder=6)
    e.text(grid_lam100 + 0.22, yg_r, f'{grid_lam100:.1f}%', fontsize=7.0, weight='bold',
           color='#116A5B', ha='left', va='center', zorder=6)

    # Four Central on-site power horizon rows ('28, '30, '33, '35)
    for yr_e, yr_y in zip(YEARS, y_rows_e[1:]):
        m100_r = float(q100.loc[yr_e, 'mean'])
        lo100_r, hi100_r = float(q100.loc[yr_e, 'min']), float(q100.loc[yr_e, 'max'])
        m20_r = float(q20.loc[yr_e, 'mean'])
        e.add_patch(Rectangle((0.0, yr_y - 0.5 * bh_e), m20_r, bh_e,
                              facecolor=C['navy'], edgecolor='white', lw=0.35, zorder=3))
        e.add_patch(Rectangle((m20_r, yr_y - 0.5 * bh_e), max(0.0, m100_r - m20_r), bh_e,
                              facecolor=C['power'], edgecolor='white', lw=0.35, alpha=0.84, zorder=3))
        e.plot([m100_r, m100_r], [yr_y - 0.5 * bh_e, yr_y + 0.5 * bh_e], color='#7F1D1D', lw=1.15, zorder=4)
        # 36-weather min-max bracket on GWP100 break-even
        e.plot([lo100_r, hi100_r], [yr_y, yr_y], color='#7F1D1D', lw=0.80, zorder=5)
        for x_cap in (lo100_r, hi100_r):
            e.plot([x_cap, x_cap], [yr_y - 0.13, yr_y + 0.13], color='#7F1D1D', lw=0.75, zorder=5)

        if yr_e == 2028:
            e.text(0.5 * m20_r, yr_y, f'{m20_r:.1f}%', fontsize=7.0, weight='bold',
                   color='white', ha='center', va='center', zorder=6)
            e.text(hi100_r + 0.22, yr_y, f'{m100_r:.1f}%', fontsize=7.0, weight='bold',
                   color=C['power'], ha='left', va='center', zorder=6)
        elif yr_e == 2030:
            e.text(hi100_r + 0.22, yr_y, f'{m100_r:.1f}% ({m20_r:.1f}%)', fontsize=7.0,
                   weight='bold', color=C['power'], ha='left', va='center', zorder=6)
        elif yr_e == 2033:
            e.text(hi100_r + 0.22, yr_y, f'{m100_r:.1f}% ({m20_r:.1f}%) · ~2033 cross', fontsize=7.0,
                   color='#962E24', weight='bold', ha='left', va='center', zorder=6)
        else:
            e.text(2.65, yr_y, f'{m100_r:.1f}% ({m20_r:.1f}%) · 36/36 < 2.5%', fontsize=7.0,
                   weight='bold', color=C['power'], ha='left', va='center',
                   bbox=dict(facecolor='white', edgecolor='none', alpha=0.86, pad=0.25), zorder=6)

    # 2035 grid-vs-site 7.2x safety-margin dimension witness
    y_dim_e = -0.34
    e.plot([grid_lam100, grid_lam100], [yg_r - 0.5 * bh_e, y_dim_e - 0.08], color='#146B5C', lw=0.65, ls=':', zorder=2)
    e.plot([site_lam100, site_lam100], [y_rows_e[-1] - 0.5 * bh_e, y_dim_e - 0.08], color=C['power'], lw=0.65, ls=':', zorder=2)
    e.annotate('', xy=(grid_lam100, y_dim_e), xytext=(site_lam100, y_dim_e),
               arrowprops=dict(arrowstyle='<->', color='#146B5C', lw=0.95, mutation_scale=6.0), zorder=5)
    e.text(0.5 * (site_lam100 + grid_lam100) + 0.35, y_dim_e + 0.06, f'{ratio_margin:.1f}× grid margin',
           fontsize=7.0, weight='bold', color='#146B5C', ha='center', va='bottom', zorder=6)

    e.set_xlim(0.0, 13.7)
    e.set_ylim(-0.68, 4.68)
    e.set_xticks([0, 2.5, 5, 7.5, 10, 12.5])
    e.set_xticklabels(['0', '2.5', '5', '7.5', '10', '12.5'])
    e.set_yticks(y_rows_e, ["Grid '35", "Site '28", "Site '30", "Site '33", "Site '35"])
    e.set_xlabel('Break-even methane intensity, $\\lambda_0$ (%)')
    e_handles = [
        Patch(facecolor=C['navy'], edgecolor='none', label='GWP$_{20}$ safe'),
        Patch(facecolor=C['power'], edgecolor='none', alpha=0.84, label='GWP$_{100}$ buffer (36-yr span)'),
    ]
    e.legend(handles=e_handles, loc='lower left', bbox_to_anchor=(-0.02, 1.00), ncol=2,
             fontsize=7.0, handlelength=0.95, columnspacing=0.9)
    grid(e, axis='x')

    # --- f: Continental fossil displacement vs pipeline biomethane delivery ---
    qB = pc['deliverable_biomethane_TWh'].to_numpy()
    qF_m = pc['fossil_displaced_TWh_mean'].to_numpy()
    qF_lo = pc['fossil_displaced_TWh_min'].to_numpy()
    qF_hi = pc['fossil_displaced_TWh_max'].to_numpy()

    b_curve = PchipInterpolator(xs_yr, qB)(xf_yr)
    f_curve = PchipInterpolator(xs_yr, qF_m)(xf_yr)
    f_lo_c = PchipInterpolator(xs_yr, qF_lo)(xf_yr)
    f_hi_c = PchipInterpolator(xs_yr, qF_hi)(xf_yr)

    f_ax.fill_between(xf_yr, 0.0, f_curve, color=C['power'], alpha=0.78, lw=0, zorder=2, label='Site-power fossil displaced')
    f_ax.fill_between(xf_yr, f_lo_c, f_hi_c, color='#8F281E', alpha=0.22, lw=0, zorder=3)
    f_ax.plot(xf_yr, f_lo_c, color='#8F281E', lw=0.55, ls=':', zorder=4)
    f_ax.plot(xf_yr, f_hi_c, color='#8F281E', lw=0.55, ls=':', zorder=4)
    f_ax.plot(xf_yr, f_curve, color='#8F281E', lw=1.65, zorder=5)

    f_ax.fill_between(xf_yr, f_curve, b_curve, facecolor='#D6F0E9', edgecolor='#80C7B7', hatch='///', alpha=0.58, lw=0.35, zorder=1,
                      label='Unrealized gap vs gas grid')
    f_ax.plot(xf_yr, b_curve, color=C['inject'], lw=1.85, zorder=5, label='Europe-30 AD (= gas grid)')

    f_ax.axhline(349.0, color=MUTED, ls=':', lw=0.75, zorder=3)
    f_ax.text(2031.5, 344.0, 'REPowerEU 35 bcm (349 TWh)', fontsize=7.0, color=MUTED, ha='center', va='top')

    f_ax.scatter(YEARS, qB, s=22, facecolor='white', edgecolor=C['inject'], lw=1.2, zorder=6)
    f_ax.scatter(YEARS, qF_m, s=20, facecolor='white', edgecolor='#8F281E', lw=1.15, zorder=6)

    f_ax.text(2028.05, qB[0] + 15.0, f'{qB[0]:.0f}', fontsize=7.0, weight='bold', color='#136B5D', ha='left', va='bottom')
    f_ax.text(2035.02, qB[-1] + 15.0, f'{qB[-1]:.0f} TWh', fontsize=7.0, weight='bold', color='#136B5D', ha='right', va='bottom')
    f_ax.text(2028.12, max(22.0, qF_m[0] * 0.48), f'{qF_m[0]:.0f}', fontsize=7.0, weight='bold', color='white', ha='left', va='center', zorder=6)
    pct_f_chg = 100.0 * (qF_m[-1] - qF_m[0]) / qF_m[0]
    f_ax.text(2034.86, max(16.0, qF_m[-1] * 0.45), f'{qF_m[-1]:.0f} ({pct_f_chg:.1f}%)', fontsize=7.0, weight='bold', color='white', ha='right', va='center', zorder=6)

    lost28_pct = 100.0 * (1.0 - qF_m[0] / qB[0])
    lost35_twh = qB[-1] - qF_m[-1]
    lost35_pct = 100.0 * (1.0 - qF_m[-1] / qB[-1])
    f_ax.annotate('', xy=(2028.35, qB[0] - 8.0), xytext=(2028.35, qF_m[0] + 8.0),
                  arrowprops=dict(arrowstyle='<->', color='#146B5C', lw=0.85, mutation_scale=5.8), zorder=6)
    f_ax.text(2028.60, 0.5 * (qB[0] + qF_m[0]) - 22.0, f'{lost28_pct:.0f}%\nlost', fontsize=7.0, color='#146B5C',
              va='center', ha='left', linespacing=1.02, zorder=6)
    f_ax.annotate('', xy=(2034.68, qB[-1] - 8.0), xytext=(2034.68, qF_m[-1] + 8.0),
                  arrowprops=dict(arrowstyle='<->', color='#146B5C', lw=1.05, mutation_scale=6.5), zorder=6)
    f_ax.text(2034.34, 0.5 * (qB[-1] + qF_m[-1]) - 36.0, f'{lost35_twh:.0f} TWh\n({lost35_pct:.0f}% lost)', fontsize=7.0, weight='bold',
              color='#136B5D', va='center', ha='right', linespacing=1.06, zorder=6)

    f_ax.set_xlim(2027.7, 2035.3)
    f_ax.set_ylim(0.0, 615.0)
    yearaxis(f_ax)
    f_ax.set_ylabel('Annual energy (TWh yr$^{-1}$)')
    f_ax.legend(loc='upper left', bbox_to_anchor=(0.0, 1.02), ncol=1, fontsize=7.0, handlelength=1.1, labelspacing=0.16)
    grid(f_ax)

    for axis_obj, ltr in zip([a, b, c, d, e, f_ax], 'abcdef'):
        label(f, axis_obj, ltr, x_abs=1.2 if ltr in 'ace' else 97.0)
    export(f, 'fig1_trajectory')


def fig2_mechanism():
    pbw = read('portfolios_by_weather')
    ps = read('portfolio_trajectory_summary')
    pdc = read('nodal_pdc_summary').set_index('year')
    lmdi = read('kaya_lmdi_summary').iloc[0]
    sh = read('shapley_by_weather')
    it = read('mobius_by_weather')
    ctrl = read('controls_by_weather')

    dc = pbw[pbw.tag == 'Central'].copy()
    pc = ps[ps.tag == 'Central'].set_index('year').loc[YEARS]

    f = fig(184)
    # 3x2 spacious layout matching Fig. 1 visual breathing room
    # Row 1: a (Response shares), b (FIXED high-to-low nodal PDC)
    a = ax(f, 16.0, 6.5, 69.5, 42.5)
    b = ax(f, 102.0, 6.5, 76.0, 42.5)
    # Row 2: c (LMDI phase plane + break-even contour), d (Shapley main effects)
    c = ax(f, 16.0, 72.0, 69.5, 42.5)
    d = ax(f, 102.0, 72.0, 76.0, 42.5)
    # Row 3: e (Mobius interactions), f (Operational sink-locking controls + magnified ΔD inset)
    e = ax(f, 16.0, 130.5, 69.5, 42.5)
    f_ax = ax(f, 102.0, 130.5, 76.0, 42.5)

    xs = np.array(YEARS, float)
    xf = np.linspace(2028, 2035, 180)

    # --- a: 46-zone electricity system response shares ---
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
            a.text(2035.10, base[-1] + yy[-1] / 2.0, f'{rmat.loc[2035, k]:.1f}%', fontsize=7.0, va='center', ha='left')
        if rmat.loc[2028, k] >= 9.5:
            tc = 'white' if k in ('resp_gas', 'resp_coal_oil', 'resp_nuclear') else INK
            a.text(2028.14, base[0] + yy[0] / 2.0, f'{rmat.loc[2028, k]:.0f}%', fontsize=7.0, va='center', ha='left', color=tc)
        base = base + yy
    for y in YEARS:
        a.axvline(y, color='white', lw=0.6, ls=':')
    a.set_xlim(2028, 2036.75)
    a.set_ylim(0, 100)
    yearaxis(a)
    a.set_ylabel('Response / added electricity (%)')

    lg_ax = ax(f, 15.5, 58.6, 162.5, 6.2)
    lg_ax.axis('off')
    lg_ax.legend(
        handles=[Patch(facecolor=col, edgecolor='#CBD5E1' if k == 'resp_other' else 'none', lw=0.3, label=lab) for k, col, lab in cat],
        loc='center left', ncol=5, fontsize=7.0, handlelength=0.9, columnspacing=1.1, labelspacing=0.22
    )

    # --- b: FIXED high-to-low counterfactual nodal wholesale price duration curves ---
    # nodal_pdc_summary.csv q_000..q_200 is ALREADY sorted high-to-low (q_000=scarcity peak, q_200=0).
    q_cols = [f'q_{i:03d}' for i in range(201)]
    x_pct = np.linspace(0.0, 100.0, 201)
    for y in YEARS:
        prices = pdc.loc[y, q_cols].to_numpy(dtype=float)  # strictly high-to-low
        b.plot(x_pct, np.clip(prices, 0.0, 240.0), color=YC_WARM[y], lw=1.25, label=str(y), zorder=3)
        gc = float(pdc.loc[y, 'gas_mc_EUR_per_MWh'])
        sh_gas = float(pdc.loc[y, 'share_priced_at_or_above_gas_pct'])
        b.plot([sh_gas], [gc], marker='o', ms=4.2, mfc='white', mec=YC_WARM[y], mew=1.15, zorder=5)
    b.axhspan(50.7, 79.4, color=C['blue'], alpha=0.10, lw=0, zorder=1)
    b.axhline(15.6, color=C['purple'], lw=0.75, ls='--', zorder=1)
    b.text(98.0, 65.0, 'Flex. load bids', fontsize=7.0, color=C['blue'], va='center', ha='right')
    b.text(98.0, 19.0, 'Nuclear', fontsize=7.0, color=C['purple'], va='bottom', ha='right')
    s28_g = float(pdc.loc[2028, 'share_priced_at_or_above_gas_pct'])
    s35_g = float(pdc.loc[2035, 'share_priced_at_or_above_gas_pct'])
    b.text(98.0, 228.0, f'Circles: gas cost\n({s28_g:.0f}% → {s35_g:.0f}%)', fontsize=7.0, color=MUTED, ha='right', va='top', linespacing=1.08)
    b.legend(loc='upper right', bbox_to_anchor=(1.0, 0.77), fontsize=7.0, handlelength=1.15, labelspacing=0.16)
    b.set_xlim(0, 100)
    b.set_ylim(0, 240)
    b.set_xlabel('Biogas electricity, high to low price (%)')
    b.set_ylabel('Counterfactual nodal price\n(EUR MWh$^{-1}$)')
    grid(b)

    # --- c: 2D Multiplicative LMDI phase plane (s_f vs I_thermal) + energy-stage break-even contour ---
    dc_k = dc.assign(sf_pct=dc['s_f'] * 100.0, it_eff=dc['avoided_GWP100'] / (0.40 * dc['s_f'].clip(lower=1e-6)))
    fg = dc_k.groupby('year')[['avoided_GWP100', 'sf_pct', 'it_eff']].mean().loc[YEARS]
    sf_lo = max(5.0, float(dc_k['sf_pct'].min()) - 6.0)
    sf_hi = min(90.0, float(dc_k['sf_pct'].max()) + 6.0)
    it_lo = max(0.38, float(dc_k['it_eff'].min()) - 0.03)
    it_hi = min(0.75, float(dc_k['it_eff'].max()) + 0.035)
    SF, IT = np.meshgrid(np.linspace(sf_lo, sf_hi, 140), np.linspace(it_lo, it_hi, 140))
    AV = 0.40 * (SF / 100.0) * IT
    a_be = 0.025 * RHO * GWP100_BIO  # 0.0486 t CO2e / MWh_raw (mu = 0.1215)

    c.contourf(SF, IT, AV, levels=[0.0, a_be], colors=['#FDECEC'], alpha=0.65, zorder=0)
    c.contourf(SF, IT, AV, levels=[a_be, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.22], cmap=WARM, alpha=0.20, zorder=0)
    c.contour(SF, IT, AV, levels=[0.08, 0.12, 0.16], colors='#A37E6B', linewidths=0.55, linestyles='--', zorder=1)
    c.contour(SF, IT, AV, levels=[a_be], colors='#B82E24', linewidths=1.05, linestyles='--', zorder=2)

    for lv in [0.08, 0.12, 0.16]:
        x_lv = lv / (0.40 * (it_hi - 0.008)) * 100.0
        if sf_lo + 4.0 <= x_lv <= sf_hi - 4.0:
            lbl_lv = f'a={lv:.2f}' if np.isclose(lv, 0.08) else f'{lv:.2f}'
            c.text(x_lv, it_hi - 0.006, lbl_lv, fontsize=7.0, color='#7D5C4C', ha='center', va='top',
                   bbox=dict(facecolor='white', edgecolor='none', alpha=0.78, pad=0.25), zorder=2)

    mx_pts = fg['sf_pct'].to_numpy()
    my_pts = fg['it_eff'].to_numpy()
    for yr in YEARS:
        sub_f = dc_k[dc_k.year == yr]
        c.scatter(sub_f['sf_pct'], sub_f['it_eff'], s=7.5, color=YC_WARM[yr], alpha=0.48, lw=0, zorder=3)
    for i_t in range(3):
        c.annotate('', xy=(mx_pts[i_t + 1], my_pts[i_t + 1]), xytext=(mx_pts[i_t], my_pts[i_t]),
                   arrowprops=dict(arrowstyle='-|>', color=INK, lw=1.15, shrinkA=3.5, shrinkB=4.0, mutation_scale=7.5), zorder=4)
    yr_offsets_2c = {2028: (0.0, 0.012), 2030: (0.4, 0.013), 2033: (2.2, 0.014), 2035: (-0.5, 0.013)}
    for i_t, yr in enumerate(YEARS):
        c.scatter([mx_pts[i_t]], [my_pts[i_t]], s=30, facecolor='white', edgecolor=YC_WARM[yr], lw=1.45, zorder=5)
        dx_c, dy_c = yr_offsets_2c[yr]
        c.text(mx_pts[i_t] + dx_c, my_pts[i_t] + dy_c, f"'{str(yr)[2:]}", fontsize=7.0, weight='bold',
               color=YC_WARM[yr], ha='center', va='bottom',
               bbox=dict(facecolor='white', edgecolor='none', alpha=0.80, pad=0.15), zorder=6)

    y_br = it_lo + 0.017
    c.annotate('', xy=(mx_pts[3], y_br), xytext=(mx_pts[0], y_br),
               arrowprops=dict(arrowstyle='-|>', color=C['power'], lw=1.1, mutation_scale=6.5), zorder=5)
    c.text(0.5 * (mx_pts[0] + mx_pts[3]), y_br - 0.004, f"Share $s_f$: {lmdi['sf_share_pct']:.0f}%", fontsize=7.0,
           weight='bold', color=C['power'], ha='center', va='top', zorder=6)
    c.text(sf_lo + 0.8, 0.630, f"Net warming\n(36/36 in '35)", fontsize=7.0,
           weight='bold', color='#9E2F23', ha='left', va='center', linespacing=1.02,
           bbox=dict(facecolor='white', edgecolor='none', alpha=0.84, pad=0.18), zorder=6)
    c.text(sf_lo + 1.2, 0.562, f"I: {lmdi['intensity_share_pct']:.0f}%", fontsize=7.0,
           weight='bold', color=C['brown'], ha='left', va='center',
           bbox=dict(facecolor='white', edgecolor='none', alpha=0.86, pad=0.20), zorder=6)

    c.set_xlim(sf_lo, sf_hi)
    c.set_ylim(it_lo, it_hi)
    c.set_xlabel('Fossil response share $s_f$ (%)')
    c.set_ylabel('Thermal intensity $I$\n(t CO$_2$e MWh$_e^{-1}$)')

    # --- d: Carrier-resolved exact 2^3 Shapley waterfall bridge (2028 -> +V -> +C -> +B -> 2035) + Δa inset ---
    import itertools
    m23 = read('mechanism_2x3_by_weather').copy()
    m23['D_gas'] = m23['delta_gas_per_MWh']
    m23['D_coal'] = m23['delta_lignite_per_MWh'] + m23['delta_hard_coal_per_MWh'] + m23['delta_oil_shale_per_MWh']

    def _shap3_df(col_nm):
        rows_s = []
        for w_id, grp_w in m23.groupby('weather'):
            c_map = {(int(r.background_year == 2035), int(r.vre_year == 2035), int(r.price_year == 2035)): float(getattr(r, col_nm))
                     for r in grp_w.itertuples()}
            ef = np.zeros(3)
            for perm in itertools.permutations(range(3)):
                st = [0, 0, 0]
                for i_p in perm:
                    b0 = c_map[tuple(st)]
                    st[i_p] = 1
                    ef[i_p] += (c_map[tuple(st)] - b0) / 6.0
            rows_s.append({'weather': w_id, 'base28': c_map[(0, 0, 0)], 'V': ef[1], 'C': ef[2], 'B': ef[0], 'end35': c_map[(1, 1, 1)]})
        return pd.DataFrame(rows_s).set_index('weather')

    sh_tot = _shap3_df('D')
    sh_gas = _shap3_df('D_gas')
    sh_coa = _shap3_df('D_coal')
    sh_avd = _shap3_df('avoided_GWP100') * 1000.0  # kg CO2e MWh^-1

    b28_m = float(sh_tot['base28'].mean())
    v_m = float(sh_tot['V'].mean())
    c_m = float(sh_tot['C'].mean())
    b_s_m = float(sh_tot['B'].mean())
    e35_m = float(sh_tot['end35'].mean())
    net_mu = e35_m - b28_m

    lvl0 = b28_m
    lvl1 = lvl0 + v_m
    lvl2 = lvl1 + c_m
    lvl3 = lvl2 + b_s_m  # == e35_m

    # Paired 8-weather cumulative waterfall trajectories in soft slate
    for w_id in sh_tot.index:
        rw = sh_tot.loc[w_id]
        cum_w = [rw['base28'], rw['base28'] + rw['V'], rw['base28'] + rw['V'] + rw['C'], rw['end35'], rw['end35']]
        d.plot([0, 1, 2, 3, 4], cum_w, color='#CBD5E1', lw=0.45, alpha=0.55, zorder=1)

    d.axhline(0.0, color=INK, lw=0.55, zorder=2)
    bw_d = 0.50

    # Grounded 2028 baseline (x=0) and 2035 endpoint (x=4) stacked by Gas vs Coal/oil
    for x_ep, key_ep in [(0, 'base28'), (4, 'end35')]:
        g_ep = float(sh_gas[key_ep].mean())
        c_ep = float(sh_coa[key_ep].mean())
        arr_ep = sh_tot[key_ep].to_numpy()
        d.bar(x_ep, g_ep, width=bw_d, bottom=0.0, color=C['power'], alpha=0.90, edgecolor='white', lw=0.35, zorder=3)
        d.bar(x_ep, c_ep, width=bw_d, bottom=g_ep, color=C['brown'], alpha=0.90, edgecolor='white', lw=0.35, zorder=3)
        d.plot([x_ep, x_ep], [arr_ep.min(), arr_ep.max()], color=INK, lw=0.70, zorder=5)
        d.scatter(x_ep + np.linspace(-0.12, 0.12, len(arr_ep)), arr_ep, s=6.5,
                  color='white', edgecolor=INK, lw=0.45, zorder=6)

    # Step 1 (+V: -0.344, Gas -0.315 & Coal/oil -0.029) descending from lvl0 -> lvl1
    vg_m, vc_m = float(sh_gas['V'].mean()), float(sh_coa['V'].mean())
    d.bar(1, abs(vg_m), width=bw_d, bottom=lvl1 + abs(vc_m), color=C['power'], alpha=0.78, edgecolor=INK, lw=0.45, zorder=3)
    d.bar(1, abs(vc_m), width=bw_d, bottom=lvl1, color=C['brown'], alpha=0.85, edgecolor=INK, lw=0.45, zorder=3)

    # Step 2 (+C: -0.070, Coal/oil -0.055 & Gas -0.015) descending from lvl1 -> lvl2
    cg_m, cc_m = float(sh_gas['C'].mean()), float(sh_coa['C'].mean())
    d.bar(2, abs(cg_m), width=bw_d, bottom=lvl2 + abs(cc_m), color=C['power'], alpha=0.78, edgecolor=INK, lw=0.45, zorder=3)
    d.bar(2, abs(cc_m), width=bw_d, bottom=lvl2, color=C['brown'], alpha=0.85, edgecolor=INK, lw=0.45, zorder=3)

    # Step 3 (+B: +0.076 net buffer = +0.117 Gas offset by -0.040 Coal retirement) rising from lvl2 -> lvl3
    d.bar(3, b_s_m, width=bw_d, bottom=lvl2, color=C['blue'], alpha=0.84, edgecolor=INK, lw=0.45, zorder=3)

    # Step-to-step cumulative bridge connectors + 8-weather step endpoint dots/whiskers
    for x_l, x_r, y_conn in [(0, 1, lvl0), (1, 2, lvl1), (2, 3, lvl2), (3, 4, lvl3)]:
        d.plot([x_l + bw_d / 2.0, x_r - bw_d / 2.0], [y_conn, y_conn], color=INK, ls='--', lw=0.65, zorder=4)

    cum1_arr = (sh_tot['base28'] + sh_tot['V']).to_numpy()
    cum2_arr = (sh_tot['base28'] + sh_tot['V'] + sh_tot['C']).to_numpy()
    cum3_arr = sh_tot['end35'].to_numpy()
    for x_st, arr_st in [(1, cum1_arr), (2, cum2_arr), (3, cum3_arr)]:
        d.plot([x_st, x_st], [arr_st.min(), arr_st.max()], color=INK, lw=0.65, zorder=5)
        d.scatter(x_st + np.linspace(-0.11, 0.11, len(arr_st)), arr_st, s=5.5,
                  color='white', edgecolor=INK, lw=0.42, zorder=6)

    # Crisp numeric annotations on main waterfall (all >= 7.0 pt, strictly above max dots)
    d.text(0, float(sh_tot['base28'].max()) + 0.016, f'{b28_m:.3f}', fontsize=7.0, weight='bold', color=INK, ha='center', va='bottom')
    d.text(1, lvl0 + 0.016, f'{v_m:+.3f}\n(102%)', fontsize=7.0, weight='bold', color='#8F281E', ha='center', va='bottom', linespacing=0.98)
    d.text(2, max(lvl1, float(cum2_arr.max())) + 0.030, f'{c_m:+.3f}\n(21%)', fontsize=7.0, weight='bold', color='#5E3A2D', ha='center', va='bottom', linespacing=0.98)
    d.text(3, float(cum3_arr.max()) + 0.016, f'{b_s_m:+.3f}\n(−23%)', fontsize=7.0, weight='bold', color='#24526B', ha='center', va='bottom', linespacing=0.98)
    d.text(4, float(sh_tot['end35'].max()) + 0.016, f'{e35_m:.3f}\n(−73%)', fontsize=7.0, weight='bold', color=INK, ha='center', va='bottom', linespacing=0.98)

    # Carrier legend placed cleanly in the open mid-right band below the Δa inset (zero overlap)
    leg_d = [
        Patch(facecolor=C['power'], alpha=0.88, edgecolor=INK, lw=0.35, label='Gas'),
        Patch(facecolor=C['brown'], alpha=0.88, edgecolor=INK, lw=0.35, label='Coal/oil'),
        Patch(facecolor=C['blue'], alpha=0.84, edgecolor=INK, lw=0.35, label='System +B'),
    ]
    d.legend(handles=leg_d, loc='center right', bbox_to_anchor=(1.01, 0.44), ncol=3, fontsize=7.0,
             handlelength=0.75, handletextpad=0.28, columnspacing=0.55, frameon=False)

    d.set_xticks(range(5), ['2028\nbase', '+V\n(VRE)', '+C\n(Cost)', '+B\n(System)', '2035\nnet'])
    d.set_xlim(-0.52, 4.52)
    d.set_ylim(-0.025, 0.65)
    d.set_yticks([0.0, 0.2, 0.4, 0.6])
    d.set_ylabel('Fossil displaced $D$\n(MWh MWh$^{-1}$)')
    grid(d)

    # Upper-right inset: Avoided-emission Shapley main effects Δa (kg CO2e MWh^-1) across 8 weather years
    d_ins = d.inset_axes([0.46, 0.59, 0.52, 0.39])
    d_ins.set_facecolor('#FAFBFD')
    for sp_s in ('top', 'right'):
        d_ins.spines[sp_s].set_visible(False)
    d_ins.spines['left'].set_linewidth(0.45)
    d_ins.spines['bottom'].set_linewidth(0.45)
    d_ins.axvline(0.0, color=INK, ls='--', lw=0.55, zorder=1)
    av_specs = [('V', 'V', C['power']), ('C', 'C', C['brown']), ('B', 'B', C['blue'])]
    for idx_a, (ak, alab, acol) in enumerate(av_specs):
        arr_a = sh_avd[ak].to_numpy()
        mu_a = float(arr_a.mean())
        d_ins.barh(2 - idx_a, mu_a, height=0.56, color=acol, alpha=0.82, zorder=2)
        d_ins.plot([arr_a.min(), arr_a.max()], [2 - idx_a, 2 - idx_a], color=INK, lw=0.60, zorder=3)
        d_ins.scatter(arr_a, np.full_like(arr_a, 2 - idx_a), s=3.5, color='white', edgecolor=INK, lw=0.35, zorder=4)
        tx_a = arr_a.min() - 3.0 if mu_a < 0 else arr_a.max() + 3.0
        ha_a = 'right' if mu_a < 0 else 'left'
        d_ins.text(tx_a, 2 - idx_a, f'{mu_a:+.0f}', fontsize=7.0, weight='bold', color=acol, ha=ha_a, va='center')
    d_ins.set_yticks([2, 1, 0], ['V', 'C', 'B'])
    d_ins.set_xlim(-128, 52)
    d_ins.set_xticks([-100, -50, 0, 40])
    d_ins.tick_params(labelsize=7.0, length=1.5, pad=1.2)
    d_ins.text(0.98, 1.03, 'Emissions Δa (kg CO$_2$e MWh$^{-1}$)', transform=d_ins.transAxes,
               fontsize=7.0, weight='bold', color=MUTED, ha='right', va='bottom')

    # --- e: Horizontal split-sign half-violin + box Mobius interactions ---
    it_d = it[(it.kind == 'mechanism') & (it.metric == 'D')]
    ifacs = [
        ('background_year+vre_year', 'B×V'),
        ('background_year+price_year', 'B×C'),
        ('vre_year+price_year', 'V×C'),
        ('background_year+vre_year+price_year', 'B×V×C'),
    ]
    g_lo = min(-0.095, float(it_d['effect'].min()) - 0.018)
    g_hi = max(0.115, float(it_d['effect'].max()) + 0.068)
    e.axvspan(g_lo, 0.0, color='#FDF2F0', lw=0, zorder=0)
    e.axvspan(0.0, g_hi, color='#EEF8F5', lw=0, zorder=0)
    e.axvline(0.0, color=INK, lw=0.75, ls='--', zorder=2)
    e.text(g_lo + 0.004, 3.68, 'Amplifies (< 0)', fontsize=7.0, color='#A8382B', ha='left', va='top')
    e.text(g_hi - 0.004, 3.68, 'Buffers (> 0)', fontsize=7.0, color='#146B5C', ha='right', va='top')

    row_ys = [2.85, 1.90, 0.95, 0.0]
    for (fk, _), y_r in zip(ifacs, row_ys):
        v = it_d[it_d.factors == fk]['effect'].to_numpy()
        mu_i = float(v.mean())
        if np.std(v) > 1e-6:
            kde_i = gaussian_kde(v, bw_method=0.65)
            gx_i = np.linspace(max(g_lo + 0.004, v.min() - 0.012), min(g_hi - 0.052, v.max() + 0.012), 160)
            dens_i = kde_i(gx_i)
            dens_i = dens_i / dens_i.max() * 0.44
            neg_m, pos_m = gx_i <= 0.0, gx_i >= 0.0
            if neg_m.any():
                e.fill_between(gx_i, y_r, y_r + np.where(neg_m, dens_i, 0.0), where=neg_m, interpolate=True, color=C['power'], alpha=0.50, lw=0, zorder=2)
            if pos_m.any():
                e.fill_between(gx_i, y_r, y_r + np.where(pos_m, dens_i, 0.0), where=pos_m, interpolate=True, color=C['teal'], alpha=0.52, lw=0, zorder=2)
            e.plot(gx_i, y_r + dens_i, color=INK, lw=0.6, alpha=0.80, zorder=3)
        e.plot([g_lo + 0.004, g_hi - 0.055], [y_r, y_r], color='#CBD5E1', lw=0.45, zorder=1)

        q25, q75 = np.percentile(v, [25, 75])
        col_m = C['teal'] if mu_i > 0 else C['power']
        e.plot([v.min(), v.max()], [y_r - 0.13, y_r - 0.13], color=MUTED, lw=0.75, zorder=3)
        e.add_patch(Rectangle((q25, y_r - 0.21), max(q75 - q25, 0.002), 0.16, facecolor=col_m, edgecolor=INK, lw=0.55, alpha=0.65, zorder=4))
        e.scatter(v, np.full_like(v, y_r - 0.13) + np.linspace(-0.04, 0.04, len(v)), s=8.5,
                  color=np.where(v > 0, C['teal'], C['power']), edgecolor='white', lw=0.25, zorder=5)
        e.scatter([mu_i], [y_r], s=25, marker='D', facecolor='white', edgecolor=col_m, lw=1.25, zorder=6)

        n_pos, n_neg = int((v > 0).sum()), int((v < 0).sum())
        sgn_txt = f'{n_pos}/8 > 0' if mu_i > 0 else f'{n_neg}/8 < 0'
        e.text(g_hi - 0.004, y_r + 0.04, f'{mu_i:+.3f}\n({sgn_txt})', fontsize=7.0,
               weight='bold' if abs(mu_i) > 0.01 else 'normal',
               color=col_m if abs(mu_i) > 0.01 else MUTED, ha='right', va='center', linespacing=1.02)

    e.set_yticks(row_ys, [x[1] for x in ifacs])
    e.set_xlim(g_lo, g_hi)
    e.set_ylim(-0.42, 3.76)
    e.set_xlabel('Möbius interaction on $D$ (MWh MWh$^{-1}$)')
    e.spines['left'].set_visible(False)
    e.tick_params(axis='y', length=0, pad=2.5)
    grid(e, axis='x')

    # --- f: Operational sink-locking controls + magnified ΔD inset ---
    base_h = dc.groupby('year')['D'].agg(['mean', 'min', 'max']).loc[YEARS]
    b_m = PchipInterpolator(xs, base_h['mean'].to_numpy())(xf)
    b_lo = PchipInterpolator(xs, base_h['min'].to_numpy())(xf)
    b_hi = PchipInterpolator(xs, base_h['max'].to_numpy())(xf)

    f_ax.fill_between(xf, b_lo, b_hi, color='#CBD5E1', alpha=0.45, lw=0, zorder=1)
    f_ax.plot(xf, b_m, color=INK, lw=2.0, label='Primary Central (36 yr)', zorder=2)

    ctrl_specs = [
        ('no_flex', 'No flex. load', C['blue'], '--', 'o'),
        ('no_gascut', 'No 72-h gas cut', C['sand'], '-.', '^'),
        ('fixed_nuclear', 'Fixed nuclear', C['purple'], ':', 'D'),
    ]
    for ck, clab, ccol, cls, cmk in ctrl_specs:
        sub_c = ctrl[ctrl.control_kind == ck].groupby('year')['D'].mean().reindex(YEARS).dropna()
        if len(sub_c) == 4:
            f_ax.plot(xf, PchipInterpolator(xs, sub_c.to_numpy())(xf), color=ccol, lw=1.3, ls=cls, zorder=4, label=clab)
            f_ax.scatter(sub_c.index, sub_c.to_numpy(), s=22, marker=cmk, facecolor='white', edgecolor=ccol, lw=1.05, zorder=5)

    rel_d = 100.0 * (base_h.loc[2035, 'mean'] - base_h.loc[2028, 'mean']) / base_h.loc[2028, 'mean']
    f_ax.text(2027.95, 0.225, f'Controls track\nmain ({rel_d:.0f}%)', fontsize=7.0,
              color=MUTED, ha='left', va='bottom', linespacing=1.04)

    f_ax.set_xlim(2027.65, 2035.4)
    f_ax.set_ylim(0.02, max(0.58, float(base_h['max'].max()) + 0.08))
    yearaxis(f_ax)
    f_ax.set_ylabel('Fossil displaced $D$\n(MWh MWh$^{-1}$)')
    f_ax.legend(loc='lower left', bbox_to_anchor=(0.0, 0.01), fontsize=7.0, handlelength=1.25, labelspacing=0.16)
    grid(f_ax)

    h_ins = f_ax.inset_axes([0.55, 0.56, 0.43, 0.42])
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
    ylo_i = min(-12.0, float(np.min(all_vals_ins)) - 6.0)
    yhi_i = max(25.0, float(np.max(all_vals_ins)) + 14.0)
    h_ins.set_xticks(range(3), [x[1] for x in ins_groups])
    h_ins.set_yticks([-10, 0, 10, 20])
    h_ins.set_xlim(-0.55, 2.55)
    h_ins.set_ylim(ylo_i, yhi_i)
    h_ins.tick_params(labelsize=7.0, length=1.6, pad=1.2)
    h_ins.set_ylabel('ΔD (kWh MWh$^{-1}$)', fontsize=7.0, labelpad=1.0)
    h_ins.text(0.98, 1.03, 'Control − Main (4-yr mean)', transform=h_ins.transAxes, fontsize=7.0, weight='bold', color=MUTED, ha='right', va='bottom')

    for axis_obj, ltr in zip([a, b, c, d, e, f_ax], 'abcdef'):
        label(f, axis_obj, ltr)
    export(f, 'fig2_mechanism')


def fig3_spatial_scale():
    c30 = read('country_30_summary')
    cr30 = read('country_30_crossing')
    sup = read('superposition_vs_saturation_30country')
    sc_sum = read('scale_curve_summary')
    sc_bw = read('scale_curve_by_weather')
    s22 = read('scale_2x2_by_weather')

    f = fig(186)
    # Row 1: a (Large Europe-30 2035 D choropleth with FIXED 0-0.50 colorbar), b (30-country 2028 vs 2035 bubbles)
    a = ax(f, 1.5, 6.0, 83.5, 49.0)
    b = ax(f, 100.5, 6.5, 77.5, 47.5)
    # Row 2: c (Top-16 2035 response shares), d (Top-16 domestic share of displacement 2028 vs 2035)
    c = ax(f, 11.5, 81.5, 69.5, 40.0)
    d = ax(f, 96.5, 81.5, 81.5, 40.0)
    # Row 3: e (Dual-wing continental scale-saturation cascade 10-1,000 TWh), f (2D Spatial vs Scale phase plane)
    e_left = ax(f, 4.5, 138.5, 42.0, 36.5)
    e_right = ax(f, 61.5, 138.5, 42.0, 36.5)
    f_ax = ax(f, 121.0, 136.5, 57.0, 38.5)

    # --- a: Full Europe-30 LAEA choropleth of 2035 single-country D (FIXED 0.0-0.50 scale) ---
    c35 = c30[c30.year == 2035].set_index('country')
    v35 = {('UK' if k == 'GB' else k): float(v) for k, v in c35['D'].to_dict().items()}
    vmax_a = 0.50
    sm = countrymap(a, v35, cmap=BLUE, vmin=0.0, vmax=vmax_a, extent='pan_europe', aspect=0.84, target_wh=83.5 / 49.0)
    cb = f.colorbar(sm, cax=ax(f, 6.5, 57.0, 72.0, 2.2), orientation='horizontal')
    cb.set_ticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    cb.set_label('2035 fossil fuel displaced (MWh MWh$^{-1}$ raw biogas)', fontsize=7.0)
    cb.ax.tick_params(labelsize=7.0)
    callouts_a = [
        ('PL', 19.3, 52.1, None), ('DE', 10.4, 51.3, (3.2, 56.8)), ('FR', 2.4, 46.6, None),
        ('ES', -3.7, 40.0, None), ('SE', 15.8, 62.0, None),
        ('IT', 12.6, 42.6, (21.5, 43.2)), ('UK', -1.8, 53.0, (-8.8, 59.5)), ('CY', 33.2, 35.1, (28.0, 39.2)),
    ]
    for k, lon, lat, off_ll in callouts_a:
        if k not in v35:
            continue
        x, y = laea(lon, lat)
        if off_ll is not None:
            a.annotate(f'{k} {v35[k]:.2f}', xy=(x, y), xytext=laea(*off_ll), ha='center', va='center', fontsize=7.0,
                       weight='bold' if k in ('PL', 'IT', 'CY') else 'normal',
                       bbox=dict(facecolor='white', edgecolor='none', alpha=0.88, pad=0.45),
                       arrowprops=dict(arrowstyle='-', lw=0.55, color=INK), zorder=6)
        else:
            dark = v35[k] > 0.55 * vmax_a
            a.text(x, y, f'{k}\n{v35[k]:.2f}', ha='center', va='center', fontsize=7.0,
                   weight='bold' if k == 'PL' else 'normal',
                   color='white' if dark else INK,
                   bbox=None if dark else dict(facecolor='white', edgecolor='none', alpha=0.76, pad=0.30), zorder=6)

    # --- b: 30-country 2028 vs 2035 bubble scatter ---
    dw = c30.pivot(index='country', columns='year', values='D')
    ad35 = c35['sustainable_ad_TWh']
    BINS = [
        ('before 2028', '#7A2E22'), ('2028–2030', '#C4473A'),
        ('2030–2033', '#E38B5B'), ('2033–2035', '#E8C078'), ('after 2035', '#1F9E89')
    ]
    ccol = dict(BINS)
    cmap_cr = cr30.set_index('country').interval.to_dict()
    x_max_b = max(0.88, float(dw[2028].max()) + 0.05)
    y_max_b = max(0.58, float(dw[2035].max()) + 0.06)
    for fac, lab_f in [(1.0, '1:1'), (0.5, '−50%'), (0.25, '−75%')]:
        x1 = min(x_max_b - 0.02, y_max_b / fac)
        b.plot([0.0, x1], [0.0, fac * x1], color=GREY, lw=0.65, ls='--' if fac < 1 else '-', zorder=1)
        b.text(x1 - 0.01, fac * x1 + 0.008, lab_f, fontsize=7.0, color=MUTED, ha='right', va='bottom')
    for cnt in dw.index:
        b.scatter(dw.loc[cnt, 2028], dw.loc[cnt, 2035], s=12 + 3.0 * ad35[cnt],
                  color=ccol.get(cmap_cr.get(cnt, 'after 2035'), C['grey']), edgecolor=INK, lw=0.4, alpha=0.90, zorder=3)
    for cnt, dx, dy, use_arr in [
        ('PL', -0.050, 0.025, False), ('IT', -0.055, 0.015, False), ('CY', -0.055, -0.012, False),
        ('FR', 0.12, -0.025, True), ('SE', 0.025, 0.145, True),
        ('DE', 0.135, 0.045, True), ('GB', -0.065, 0.055, True), ('ES', 0.045, 0.030, False),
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
    leg_b1 = b.legend(
        handles=[Patch(facecolor=ccol[k_b], edgecolor=INK, lw=0.35, label=lb_b) for k_b, lb_b in lg_bins],
        title='Net < 0 yr:', title_fontsize=7.0, loc='upper left', bbox_to_anchor=(0.01, 0.99),
        ncol=2, fontsize=7.0, handlelength=0.75, columnspacing=0.45, labelspacing=0.14,
        frameon=True, facecolor='white', edgecolor='none', framealpha=0.88
    )
    b.add_artist(leg_b1)
    size_handles = [
        b.scatter([], [], s=12 + 3.0 * sv, facecolor='#CBD5E1', edgecolor=INK, lw=0.45, label=f'{sv}')
        for sv in (10, 40, 80)
    ]
    b.legend(
        handles=size_handles, title='2035 AD (TWh yr$^{-1}$):', title_fontsize=7.0,
        loc='lower right', bbox_to_anchor=(0.99, 0.01), ncol=3, fontsize=7.0,
        handletextpad=0.25, columnspacing=0.45, borderpad=0.25,
        frameon=True, facecolor='white', edgecolor='none', framealpha=0.88
    )
    grid(b)

    # --- c: Top-16 producing countries 2035 response-sink breakdown ---
    top16 = ad35.sort_values(ascending=False).head(16).index.tolist()
    K = [
        ('resp_gas', 'Gas', C['power']), ('resp_coal_oil', 'Coal', C['brown']),
        ('resp_nuclear', 'Nuc.', C['purple']), ('resp_imports', 'Imp.', C['grey']),
        ('resp_curtailment', 'Curt.', C['green']), ('resp_flex', 'Flex.', C['blue']),
        ('resp_other', 'Oth.', '#CBD5E1')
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
    c.legend(loc='lower left', bbox_to_anchor=(-0.03, 1.01), ncol=4, fontsize=7.0, handlelength=0.75, columnspacing=0.55, labelspacing=0.14)

    # --- d: Ranked 100% domestic-vs-foreign spillover destination continuum (2035) + 2028 retention shift ---
    from matplotlib.lines import Line2D
    sp30 = read('spillover_30x30_2035').set_index('injecting_country')
    cbw30 = read('country_30_by_weather')
    dom = c30[c30.country.isin(top16)].pivot(index='country', columns='year', values='domestic_share_pct')
    ord_dom = dom[2035].fillna(-5).sort_values(ascending=True).index.tolist()
    x_dom = np.arange(len(ord_dom), dtype=float)
    xf_dom = np.linspace(0.0, len(ord_dom) - 1.0, 240)

    # Exact 100% allocation of 2035 triggered fossil displacement into Domestic + 4 cross-border sink corridors
    nw_set = {'NL', 'BE', 'GB', 'DK', 'FR', 'NO', 'SE', 'FI', 'IE', 'CH', 'LU', 'EE', 'LV', 'LT'}
    med_set = {'IT', 'ES', 'PT', 'GR', 'CY', 'MT'}
    cee_set = {'PL', 'CZ', 'HU', 'RO', 'BG', 'SK', 'SI', 'HR', 'AT'}

    s_dom, s_de, s_med, s_nw, s_cee = [], [], [], [], []
    w_lo, w_hi = [], []
    for k_c in ord_dom:
        rw_sp = sp30.loc[k_c].clip(lower=0.0)
        tot_sp = float(rw_sp.sum())
        d_pct = float(rw_sp[k_c]) / tot_sp * 100.0
        de_pct = (float(rw_sp['DE']) if k_c != 'DE' else 0.0) / tot_sp * 100.0
        md_pct = sum(float(rw_sp[c_]) for c_ in med_set if c_ != k_c and c_ in rw_sp.index) / tot_sp * 100.0
        nw_pct = sum(float(rw_sp[c_]) for c_ in nw_set if c_ != k_c and c_ in rw_sp.index) / tot_sp * 100.0
        ce_pct = max(0.0, 100.0 - (d_pct + de_pct + md_pct + nw_pct))
        s_dom.append(d_pct); s_de.append(de_pct); s_med.append(md_pct); s_nw.append(nw_pct); s_cee.append(ce_pct)
        ws_k = cbw30[(cbw30.year == 2035) & (cbw30.country == k_c)]['domestic_share'].to_numpy() * 100.0
        w_lo.append(max(0.0, d_pct - float(ws_k.min())))
        w_hi.append(max(0.0, float(ws_k.max()) - d_pct))

    layers_d = [
        (np.array(s_dom), '#158472', '2035 domestic'),
        (np.array(s_de),  '#D49A3A', '→ DE'),
        (np.array(s_med), '#D97757', '→ IT / Med'),
        (np.array(s_nw),  '#4B83A8', '→ NW Europe'),
        (np.array(s_cee), '#9AA8B8', '→ CEE'),
    ]
    cum_nodes = np.zeros(len(ord_dom))
    base_fine = np.zeros_like(xf_dom)
    for idx_l, (arr_l, col_l, _) in enumerate(layers_d):
        top_nodes = np.clip(cum_nodes + arr_l, 0.0, 100.0)
        if idx_l == len(layers_d) - 1:
            top_fine = np.full_like(xf_dom, 100.0)
        else:
            top_fine = np.clip(PchipInterpolator(x_dom, top_nodes)(xf_dom), base_fine, 100.0)
        d.fill_between(xf_dom, base_fine, top_fine, color=col_l, alpha=0.86 if idx_l == 0 else 0.78, lw=0, zorder=1)
        if idx_l == 0:
            d.plot(xf_dom, top_fine, color='#0B4F43', lw=1.45, zorder=4)
        elif idx_l < len(layers_d) - 1:
            d.plot(xf_dom, top_fine, color='white', lw=0.45, zorder=2)
        cum_nodes = top_nodes
        base_fine = top_fine

    # Subtle vertical country station guides + 50% retention threshold
    for xi_d in x_dom:
        d.axvline(xi_d, color='white', lw=0.35, alpha=0.55, zorder=2)
    d.axhline(50.0, color=INK, ls='--', lw=0.65, alpha=0.75, zorder=3)

    # 2035 domestic nodes + 8-weather min-max whiskers
    dom35_arr = np.array(s_dom)
    dom28_arr = dom.loc[ord_dom, 2028].fillna(0.0).to_numpy()
    d.errorbar(x_dom, dom35_arr, yerr=[w_lo, w_hi], fmt='none', ecolor='#0B4F43', elinewidth=0.65, capsize=1.3, zorder=5)
    d.scatter(x_dom, dom35_arr, s=15, marker='o', facecolor='#158472', edgecolor='white', lw=0.55, clip_on=False, zorder=6)

    # 2028 domestic retention hollow diamonds + vertical shift links where |Δ| >= 12 pp
    for xi_d, v28_d, v35_d in zip(x_dom, dom28_arr, dom35_arr):
        if abs(v28_d - v35_d) >= 12.0:
            d.annotate('', xy=(xi_d, v35_d), xytext=(xi_d, v28_d),
                       arrowprops=dict(arrowstyle='->', color='#1D3B5A', lw=0.65, shrinkA=2.2, shrinkB=2.2), zorder=5)
    d.scatter(x_dom, dom28_arr, s=16, marker='D', facecolor='white', edgecolor='#1D3B5A', lw=0.95, clip_on=False, zorder=7)

    leg_3d = [
        Patch(facecolor='#158472', alpha=0.88, label="Domestic ('35)"),
        Line2D([0], [0], marker='D', color='none', mfc='white', mec='#1D3B5A', mew=0.95, ms=3.8, label="Domestic ('28)"),
        Patch(facecolor='#D49A3A', alpha=0.80, label='Export to DE'),
        Patch(facecolor='#D97757', alpha=0.80, label='to IT / Med'),
        Patch(facecolor='#4B83A8', alpha=0.80, label='to NW Eur.'),
        Patch(facecolor='#9AA8B8', alpha=0.80, label='to CEE'),
    ]
    d.legend(handles=leg_3d, loc='lower left', bbox_to_anchor=(-0.02, 1.01), ncol=3, fontsize=7.0,
             handlelength=0.80, handletextpad=0.30, columnspacing=0.60, labelspacing=0.14)

    d.set_xticks(x_dom, ['UK' if k == 'GB' else k for k in ord_dom])
    d.set_xlim(-0.35, len(ord_dom) - 0.65)
    d.set_ylim(0.0, 100.0)
    d.set_yticks([0, 25, 50, 75, 100])
    d.set_xlabel('Top-16 producing countries (ordered by 2035 domestic retention)')
    d.set_ylabel('Triggered fossil turndown\nallocation (%)')

    # --- e: Dual-wing continental scale-saturation cascade (10-1,000 TWh) with clean non-overlapping markers ---
    sc28 = sc_sum[sc_sum.year == 2028].sort_values('target_TWh').reset_index(drop=True)
    sc35 = sc_sum[sc_sum.year == 2035].sort_values('target_TWh').reset_index(drop=True)
    tiers_twh = sc28['target_TWh'].to_numpy()

    navy_ramp = [colors.to_hex(colors.LinearSegmentedColormap.from_list('nv_s', ['#1D3B5A', '#5E8AB4'])(t))
                 for t in np.linspace(0.0, 1.0, len(tiers_twh))]
    warm_ramp = [colors.to_hex(colors.LinearSegmentedColormap.from_list('wm_s', ['#DE7A5E', '#8F281E'])(t))
                 for t in np.linspace(0.0, 1.0, len(tiers_twh))]

    rng_e = np.random.default_rng(24)
    for idx_t, t_val in enumerate(tiers_twh):
        m28_t = float(sc28.loc[idx_t, 'D_mean'])
        lo28_t, hi28_t = float(sc28.loc[idx_t, 'D_min']), float(sc28.loc[idx_t, 'D_max'])
        pts28 = sc_bw[(sc_bw.year == 2028) & np.isclose(sc_bw.target_TWh, t_val)]['D'].to_numpy()
        e_left.barh(idx_t, m28_t, height=0.64, color=navy_ramp[idx_t], alpha=0.88, edgecolor='white', lw=0.35, zorder=2)
        e_left.plot([lo28_t, hi28_t], [idx_t, idx_t], color=INK, lw=0.65, zorder=4)
        e_left.scatter(pts28, idx_t + rng_e.uniform(-0.14, 0.14, len(pts28)), s=4.8,
                       color='#162F48', edgecolor='white', lw=0.2, alpha=0.82, zorder=5)

        m35_t = float(sc35.loc[idx_t, 'D_mean'])
        lo35_t, hi35_t = float(sc35.loc[idx_t, 'D_min']), float(sc35.loc[idx_t, 'D_max'])
        pts35 = sc_bw[(sc_bw.year == 2035) & np.isclose(sc_bw.target_TWh, t_val)]['D'].to_numpy()
        e_right.barh(idx_t, m35_t, height=0.64, color=warm_ramp[idx_t], alpha=0.88, edgecolor='white', lw=0.35, zorder=2)
        e_right.plot([lo35_t, hi35_t], [idx_t, idx_t], color=INK, lw=0.65, zorder=4)
        e_right.scatter(pts35, idx_t + rng_e.uniform(-0.14, 0.14, len(pts35)), s=4.8,
                        color='#6E1D15', edgecolor='white', lw=0.2, alpha=0.82, zorder=5)

    # Place benchmark labels cleanly in open whitespace of right wing (x = 0.74, far clear of 0.15 bars!)
    for y_bm, bm_lab, bm_col in [
        (2.62, 'Fleet 162', C['fleet']),
        (4.84, 'Central 475', '#116A5B'),
        (5.78, 'High 694', MUTED),
    ]:
        e_left.axhline(y_bm, color=bm_col, ls='--', lw=0.72, zorder=3)
        e_right.axhline(y_bm, color=bm_col, ls='--', lw=0.72, zorder=3)
        e_right.text(0.74, y_bm - 0.08, bm_lab, fontsize=7.0,
                     weight='bold' if 'Central' in bm_lab else 'normal',
                     color=bm_col, ha='right', va='bottom',
                     bbox=dict(facecolor='white', edgecolor='none', alpha=0.90, pad=0.20), zorder=6)

    drop28_sc = 100.0 * (sc28.loc[7, 'D_mean'] - sc28.loc[0, 'D_mean']) / sc28.loc[0, 'D_mean']
    drop35_sc = 100.0 * (sc35.loc[7, 'D_mean'] - sc35.loc[0, 'D_mean']) / sc35.loc[0, 'D_mean']
    e_left.text(float(sc28.loc[0, 'D_max']) + 0.024, 0.0, f"{sc28.loc[0, 'D_mean']:.2f}",
                fontsize=7.0, weight='bold', color='#1D3B5A', ha='right', va='center')
    e_left.text(float(sc28.loc[7, 'D_max']) + 0.024, 7.0, f"{sc28.loc[7, 'D_mean']:.2f} ({drop28_sc:.0f}%)",
                fontsize=7.0, weight='bold', color='#1D3B5A', ha='right', va='center')

    e_right.text(float(sc35.loc[0, 'D_max']) + 0.020, 0.0, f"{sc35.loc[0, 'D_mean']:.3f}",
                 fontsize=7.0, weight='bold', color='#A63A2B', ha='left', va='center')
    e_right.text(float(sc35.loc[7, 'D_max']) + 0.020, 7.0, f"{sc35.loc[7, 'D_mean']:.3f} ({drop35_sc:.0f}%)",
                 fontsize=7.0, weight='bold', color='#8F281E', ha='left', va='center')

    sat35 = float(sup[sup.year == 2035]['saturation_pct'].mean())
    e_right.text(0.74, 1.35, f'Joint vs sum:\n{sat35:+.1f}%', fontsize=7.0, weight='bold',
                 color='#116A5B', ha='right', va='center', linespacing=1.02,
                 bbox=dict(facecolor='white', edgecolor='none', alpha=0.88, pad=0.22), zorder=6)

    e_left.set_xlim(0.75, 0.0)
    e_right.set_xlim(0.0, 0.75)
    for ax_e in (e_left, e_right):
        ax_e.set_ylim(7.58, -0.58)
        grid(ax_e, 'x')
    e_left.spines['left'].set_visible(False)
    e_left.spines['right'].set_visible(True)
    e_left.spines['right'].set_linewidth(0.55)
    e_left.spines['right'].set_color(INK)
    e_left.set_yticks([])
    e_left.set_xticks([0.0, 0.25, 0.50, 0.75], ['0', '0.25', '0.50', '0.75'])

    e_right.spines['left'].set_linewidth(0.55)
    e_right.set_yticks([])
    e_right.set_xticks([0.0, 0.25, 0.50, 0.75], ['0', '0.25', '0.50', '0.75'])

    e_left.text(0.50, 1.03, '2028 (8 weathers)', transform=e_left.transAxes, fontsize=7.0, weight='bold', color='#1D3B5A', ha='center', va='bottom')
    e_right.text(0.50, 1.03, '2035 (8 weathers)', transform=e_right.transAxes, fontsize=7.0, weight='bold', color='#8F281E', ha='center', va='bottom')

    tier_labs = ['10', '50', '100', '200', '350', '500', '750', '1,000']
    x_spine_rel = 1.0 + 0.5 * (61.5 - 46.5) / 42.0
    e_left.text(x_spine_rel, 1.03, 'TWh yr$^{-1}$', transform=e_left.transAxes, fontsize=7.0, weight='bold', color=MUTED, ha='center', va='bottom', clip_on=False)
    for idx_t, t_lb in enumerate(tier_labs):
        e_left.text(x_spine_rel, idx_t, t_lb, transform=e_left.get_yaxis_transform(),
                    fontsize=7.0, color=INK, ha='center', va='center', clip_on=False)
    e_left.text(x_spine_rel, -0.19, 'Unit fossil fuel displaced $D$ (MWh MWh$^{-1}$ raw biogas)',
                transform=e_left.transAxes, fontsize=7.2, color=INK, ha='center', va='top', clip_on=False)

    # --- f: 2D Spatial-Lock-In vs Volume-Saturation Phase Plane (All 36 weathers, all 3 transitions!) ---
    sub_fl = s22[s22.pair == 'scale_FW_to_Fleet']
    sub_fc = s22[s22.pair == 'scale_FW_to_Central']
    sub_flc = s22[s22.pair == 'scale_Fleet_to_Central']
    xm_fl, yt_fl = (-sub_fl['phi_mix']).to_numpy(), (-sub_fl['phi_total']).to_numpy()
    xm_ad, yt_ad = (-sub_fc['phi_mix']).to_numpy(), (-sub_fc['phi_total']).to_numpy()
    xm_flc, yt_flc = (-sub_flc['phi_mix']).to_numpy(), (-sub_flc['phi_total']).to_numpy()

    lim_x = max(0.068, float(max(xm_fl.max(), xm_ad.max())) * 1.15)
    lim_y = max(0.052, float(max(yt_fl.max(), yt_ad.max())) * 1.24)
    lim_d = min(lim_x, lim_y)
    f_ax.fill([0.0, 0.0, lim_d], [0.0, lim_d, lim_d], facecolor='#FCF6E8', lw=0, zorder=0)
    f_ax.fill([0.0, lim_x, lim_x, lim_d], [0.0, 0.0, lim_y, lim_d], facecolor='#F2EFFA', lw=0, zorder=0)
    f_ax.plot([0.0, lim_d], [0.0, lim_d], color=INK, lw=0.85, ls='--', zorder=2)

    f_ax.scatter(xm_fl, yt_fl, s=13, color=C['fleet'], edgecolor='white', lw=0.28, alpha=0.72, label='FW → Fleet (71% mix)', zorder=3)
    f_ax.scatter(xm_ad, yt_ad, s=13, color=C['inject'], edgecolor='white', lw=0.28, alpha=0.72, label='FW → Central (60% scale)', zorder=3)
    f_ax.scatter(xm_flc, yt_flc, s=13, marker='^', color=C['sand'], edgecolor='white', lw=0.28, alpha=0.78, label='Fleet → Central (84% scale)', zorder=3)
    f_ax.scatter([xm_fl.mean()], [yt_fl.mean()], s=46, marker='D', facecolor='white', edgecolor='#4D3682', lw=1.45, zorder=5)
    f_ax.scatter([xm_ad.mean()], [yt_ad.mean()], s=46, marker='D', facecolor='white', edgecolor='#125C55', lw=1.45, zorder=5)
    f_ax.scatter([xm_flc.mean()], [yt_flc.mean()], s=46, marker='D', facecolor='white', edgecolor='#9B6B1D', lw=1.45, zorder=5)

    f_ax.text(lim_x * 0.98, 0.0015, 'Spatial mix > 50%', fontsize=7.0, color='#4D3682', ha='right', va='bottom', bbox=dict(facecolor='white', edgecolor='none', alpha=0.82, pad=0.18), zorder=6)
    f_ax.text(0.002, lim_y * 0.56, 'Scale\n> 50%', fontsize=7.0, color='#9B6B1D', ha='left', va='center', linespacing=1.02)

    f_ax.set_xlim(0.0, lim_x)
    f_ax.set_ylim(0.0, lim_y)
    f_ax.set_xlabel('Spatial drop $|\\phi_{\\rm mix}|$ (MWh MWh$^{-1}$)')
    f_ax.set_ylabel('Scale drop $|\\phi_{\\rm vol}|$\n(MWh MWh$^{-1}$)')
    f_ax.legend(loc='upper right', fontsize=7.0, handletextpad=0.2, labelspacing=0.14, frameon=True,
                facecolor='white', edgecolor='none', framealpha=0.88)

    for axis_obj, ltr in zip([a, b, d, f_ax], 'abdf'):
        label(f, axis_obj, ltr)
    label(f, c, 'c', x_abs=1.5, y_abs=74.0)
    label(f, e_left, 'e', x_abs=1.5, y_abs=132.5)
    export(f, 'fig3_spatial_scale')


def fig4_boundaries():
    pbw = read('portfolios_by_weather')
    ps = read('portfolio_trajectory_summary')
    c30 = read('country_30_summary')
    ht = read('chp_heat_counterfactuals_v39')
    jc = read('joint_cocredit_2035_by_weather')
    rc = read('rollout_cumulative_2028_2035')
    rh = read('rollout_chp_heat_sensitivity')

    dc = pbw[pbw.tag == 'Central'].copy()
    pc = ps[ps.tag == 'Central'].set_index('year').loc[YEARS]

    f = fig(156)
    # Top asymmetric block: left stacked a (h*/h0 thermodynamic rainclouds) & c (h x lambda surface); right 2x2 national h* maps (b)
    a = ax(f, 13.5, 5.5, 44.5, 31.0)
    c = ax(f, 13.5, 47.5, 44.5, 27.0)
    b_w, b_h = 56.8, 36.2
    b_maps = [ax(f, 62.0 + 59.2 * (k % 2), 6.0 + 38.2 * (k // 2), b_w, b_h) for k in range(4)]

    # Bottom row: d (Heat counterfactuals), e (Combined heat + co-credits), f (Cumulative 2028-35 + realistic CHP h=25/40% markers)
    d = ax(f, 13.5, 100.5, 42.0, 42.5)
    e = ax(f, 69.5, 100.5, 46.5, 42.5)
    f_ax = ax(f, 136.0, 100.5, 42.0, 42.5)

    # --- a: Thermodynamic feasibility regimes + 36-weather raincloud trajectories for h* and h0 ---
    from matplotlib.lines import Line2D
    q = dc.assign(hmatch=dc['h_match_grid'] * 100.0, hzero=dc['h_zero'] * 100.0)
    piv_hs = q.pivot(index='weather', columns='year', values='hmatch')[YEARS]
    piv_h0 = q.pivot(index='weather', columns='year', values='hzero')[YEARS]

    xa_pos = np.arange(len(YEARS), dtype=float)
    xa_fine = np.linspace(0.0, 3.0, 180)
    ylo_a, yhi_a = -8.0, 192.0

    # Two thermodynamic regimes harmonized with Fig. 4b map palette
    col_feas = '#158472'
    col_unatt = '#C4473A'
    a.axhspan(ylo_a, 100.0, color='#EAF6F3', lw=0, zorder=0)
    a.axhspan(100.0, yhi_a, color='#FCF0ED', lw=0, zorder=0)
    a.axhline(0.0, color=GREY, lw=0.55, zorder=1)
    a.axhline(100.0, color='#A93528', ls='--', lw=0.95, zorder=2)

    # Paired 36-weather-year grey links for h*
    for w_id in piv_hs.index:
        a.plot(xa_pos, piv_hs.loc[w_id].to_numpy(), color='#94A3B8', lw=0.36, alpha=0.28, zorder=1)

    rng_a = np.random.default_rng(42)
    hs_means, h0_means = [], []
    for idx_y, yr in enumerate(YEARS):
        arr_s = piv_hs[yr].to_numpy()
        mu_s = float(arr_s.mean())
        hs_means.append(mu_s)

        # Right-sided half-violin split at the 100% physical ceiling
        if np.std(arr_s) > 1e-6:
            kde_s = gaussian_kde(arr_s, bw_method=0.55)
            gy_s = np.linspace(arr_s.min() - 2.5, arr_s.max() + 2.5, 140)
            dens_s = kde_s(gy_s)
            dens_s = dens_s / dens_s.max() * 0.28
            x_base = idx_y + 0.04
            m_le = gy_s <= 100.0
            m_ge = gy_s >= 100.0
            if m_le.any():
                a.fill_betweenx(gy_s, x_base, x_base + np.where(m_le, dens_s, 0.0),
                                where=m_le, interpolate=True, color=col_feas, alpha=0.48, lw=0, zorder=2)
            if m_ge.any():
                a.fill_betweenx(gy_s, x_base, x_base + np.where(m_ge, dens_s, 0.0),
                                where=m_ge, interpolate=True, color=col_unatt, alpha=0.46, lw=0, zorder=2)
            a.plot(x_base + dens_s, gy_s, color=col_feas if mu_s <= 100.0 else col_unatt, lw=0.65, zorder=3)

        # Slim IQR box + min-max whisker + left jittered weather realizations
        q25_s, q75_s = np.percentile(arr_s, [25, 75])
        c_box = col_feas if mu_s <= 100.0 else col_unatt
        a.plot([idx_y, idx_y], [arr_s.min(), arr_s.max()], color=INK, lw=0.60, zorder=3)
        a.add_patch(Rectangle((idx_y - 0.045, q25_s), 0.09, max(q75_s - q25_s, 1.2),
                              facecolor=c_box, edgecolor=INK, lw=0.5, alpha=0.75, zorder=4))
        jit_x = idx_y - rng_a.uniform(0.08, 0.21, len(arr_s))
        a.scatter(jit_x, arr_s, s=3.6, color=np.where(arr_s <= 100.0, col_feas, col_unatt),
                  alpha=0.62, lw=0, zorder=3)

        # h0 distribution (compact half-violin where majority > 0; whisker + realizations where positive)
        arr_0 = piv_h0[yr].to_numpy()
        mu_0 = float(arr_0.mean())
        h0_means.append(mu_0)
        if np.max(arr_0) > 0.2:
            a.plot([idx_y, idx_y], [arr_0.min(), arr_0.max()], color=C['blue'], lw=0.65, zorder=3)
            if (arr_0 > 0.0).mean() > 0.5:
                kde_0 = gaussian_kde(arr_0, bw_method=0.60)
                gy_0 = np.linspace(max(0.0, arr_0.min() - 1.0), arr_0.max() + 1.5, 90)
                dens_0 = kde_0(gy_0)
                dens_0 = dens_0 / dens_0.max() * 0.22
                a.fill_betweenx(gy_0, idx_y + 0.04, idx_y + 0.04 + dens_0, color=C['blue'], alpha=0.40, lw=0, zorder=2)
                a.plot(idx_y + 0.04 + dens_0, gy_0, color=C['blue'], lw=0.55, zorder=3)

    # Smooth mean trajectories + crisp hollow markers
    a.plot(xa_fine, PchipInterpolator(xa_pos, hs_means)(xa_fine), color=INK, lw=1.25, zorder=5)
    a.plot(xa_fine, PchipInterpolator(xa_pos, h0_means)(xa_fine), color=C['blue'], lw=1.15, zorder=5)
    for idx_y, (mu_s, mu_0) in enumerate(zip(hs_means, h0_means)):
        a.scatter([idx_y], [mu_s], s=20, marker='D', facecolor='white',
                  edgecolor=col_feas if mu_s <= 100.0 else '#9E2F23', lw=1.15, zorder=6)
        a.scatter([idx_y], [mu_0], s=15, marker='s', facecolor='white',
                  edgecolor=C['blue'], lw=1.0, zorder=6)

    # Key numerical & thermodynamic regime annotations (all >= 7.0 pt, zero overlap)
    a.text(-0.42, 186.5, ">100%: unattainable", fontsize=7.0, weight='bold', color='#9E2F23', ha='left', va='top')
    a.text(3.48, 93.5, '100% limit', fontsize=7.0, weight='bold', color='#9E2F23', ha='right', va='top')
    a.text(0.0, float(piv_hs[2028].min()) - 4.5, f'{hs_means[0]:.0f}%', fontsize=7.0, weight='bold',
           color='#116A5B', ha='center', va='top')
    a.text(0.96, float(piv_hs[2030].max()) + 4.0, f'{hs_means[1]:.0f}%', fontsize=7.0, weight='bold',
           color='#9E2F23', ha='center', va='bottom')
    a.text(2.96, float(piv_hs[2035].max()) + 4.0, f'{hs_means[3]:.0f}%', fontsize=7.0, weight='bold',
           color='#9E2F23', ha='center', va='bottom')
    a.text(3.04, float(piv_h0[2035].max()) + 3.5, f'{h0_means[3]:.0f}%', fontsize=7.0, weight='bold',
           color='#24526B', ha='center', va='bottom')

    leg_a = [
        Line2D([0], [0], color=INK, lw=1.15, marker='D', mfc='white', mec=INK, mew=1.05, ms=4.0, label='Match grid ($h^*$)'),
        Line2D([0], [0], color=C['blue'], lw=1.1, marker='s', mfc='white', mec=C['blue'], mew=0.95, ms=3.8, label='Net zero ($h_0$)'),
    ]
    a.legend(handles=leg_a, loc='center', bbox_to_anchor=(0.54, 0.34), fontsize=7.0,
             handlelength=1.05, handletextpad=0.35, labelspacing=0.18, frameon=False)

    a.set_xticks(xa_pos, ["'28", "'30", "'33", "'35"])
    a.set_yticks([0, 50, 100, 150])
    a.set_xlim(-0.48, 3.54)
    a.set_ylim(ylo_a, yhi_a)
    a.set_xlabel('Target year')
    a.set_ylabel('Heat threshold (%)')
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
    c.contour(H_grid * 100.0, L_grid * 100.0, Z, levels=[0.0], colors=INK, linewidths=0.95)
    c.text(22.0, 3.22, 'Zero', fontsize=7.0, rotation=52, ha='center', va='center', color=INK,
           bbox=dict(facecolor='white', edgecolor='none', alpha=0.78, pad=0.25), zorder=4)
    c.plot(25.0, 2.5, 'o', color='white', mec=INK, ms=3.4)
    c.text(29.0, 2.45, '25%, 2.5%', fontsize=7.0, va='center', ha='left')
    c.set_xlabel('Effective heat use (%)')
    c.set_ylabel('Methane intensity (%)')
    cb_c = f.colorbar(im_c, cax=ax(f, 13.5, 84.0, 44.5, 2.0), orientation='horizontal')
    cb_c.set_ticks([-0.04, 0.0, 0.08, 0.16])
    cb_c.set_label('2035 net abatement (t CO$_2$e MWh$^{-1}$)', fontsize=7.0)
    cb_c.ax.tick_params(labelsize=7.0)

    # --- b: 2x2 Europe-30 choropleth quartet of national h* (unified superscript h*) ---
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

    lg_b = ax(f, 62.0, 81.5, 116.0, 6.2)
    lg_b.axis('off')
    lg_b.legend(
        handles=[Patch(facecolor=col, edgecolor='#64748B', lw=0.35, label=lab_h) for lab_h, col in hb],
        title='Weather-mean heat recovery $h^*$ needed to match gas-grid injection (Europe-30):',
        title_fontsize=7.0, loc='center', ncol=5, fontsize=7.0, handlelength=0.85, columnspacing=0.75
    )

    # --- d: 36-weather box-and-jitter heat counterfactuals in 2035 (clean dashed zero-carbon line) ---
    ht35 = ht[ht.year == 2035]
    zc_vals = ht35[(ht35.heat_counterfactual == 'zero_carbon_heat') & np.isclose(ht35.h, 0.0)]['site_net_t_per_MWh']
    zc_mean = float(zc_vals.mean())
    d.axhline(0.0, color=INK, lw=0.55, zorder=2)
    d.axhline(zc_mean, color=C['power'], ls=':', lw=0.95, zorder=2)
    d.text(1.48, -0.049, f'Zero-carbon / h = 0 ({zc_mean:.3f})', fontsize=7.0, color=C['power'], ha='center', va='bottom', bbox=dict(facecolor='white', edgecolor='none', alpha=0.86, pad=0.15), zorder=6)
    inj_35_mean = float(pc.loc[2035, 'net_grid_GWP100_mean'])
    d.axhline(inj_35_mean, color=C['inject'], ls='--', lw=0.95, zorder=2)
    d.text(2.46, inj_35_mean + 0.005, f'Gas grid: {inj_35_mean:.3f}', fontsize=7.0, color=C['inject'], ha='right', va='bottom', weight='bold')

    tiers_h = [0.25, 0.50, 1.00]
    for idx_h, hv in enumerate(tiers_h):
        for dx_h, cf_key, cf_col in [(-0.17, 'gas_boiler_90pct', C['teal']), (0.17, 'electric_heat_pump_COP3', C['blue'])]:
            arr_cf = ht35[(ht35.heat_counterfactual == cf_key) & np.isclose(ht35.h, hv)]['site_net_t_per_MWh'].to_numpy()
            px = idx_h + dx_h
            d.boxplot([arr_cf], positions=[px], widths=0.26, patch_artist=True, showfliers=False,
                      boxprops={'facecolor': cf_col, 'alpha': 0.32, 'edgecolor': cf_col, 'lw': 0.7},
                      medianprops={'color': INK, 'lw': 1.0}, whiskerprops={'color': cf_col, 'lw': 0.65},
                      capprops={'color': cf_col, 'lw': 0.65}, zorder=3)
            d.scatter(px + np.linspace(-0.06, 0.06, len(arr_cf)), arr_cf, s=6, color=cf_col, alpha=0.65, lw=0, zorder=4)
    d.set_xticks(range(3), ['25%', '50%', '100%'])
    d.set_xlim(-0.48, 2.50)
    d.set_ylim(-0.056, 0.225)
    d.set_yticks([-0.04, 0.00, 0.05, 0.10, 0.15, 0.20])
    d.set_xlabel('Effective heat use (%)')
    d.set_ylabel('2035 net abatement\n(t CO$_2$e MWh$^{-1}$)')
    d.legend(handles=[
        Patch(facecolor=C['teal'], alpha=0.55, edgecolor=C['teal'], label='90% gas boiler'),
        Patch(facecolor=C['blue'], alpha=0.55, edgecolor=C['blue'], label='COP-3 heat pump'),
    ], loc='upper left', bbox_to_anchor=(-0.02, 0.85), fontsize=7.0, handlelength=0.85, labelspacing=0.16)
    grid(d)

    # --- e: Combined boiler heat recovery (0-100%) and cross-sector H2 + import co-credit packages ---
    combos_e = [
        ('Primary (0 co-credit)', 'No co-credit', '#8FA3B5'),
        ('Combined central (11 kg/kg + 0.3 t)', 'H$_2$ (11) + Imp (0.3)', C['blue']),
        ('Maximal credits (12 kg/kg + 0.5 t)', 'H$_2$ (12) + Imp (0.5)', C['navy']),
    ]
    hs_e = [0.0, 0.25, 0.50, 1.00]
    xe_pos = np.arange(len(hs_e))
    e.axhline(0.0, color=INK, lw=0.55, zorder=2)
    e.axhline(inj_35_mean, color=C['inject'], lw=1.1, ls='--', zorder=3)
    top_max_bar = 0.0
    for k_idx, (pk, clab_e, col_e) in enumerate(combos_e):
        means_e, lo_e, hi_e = [], [], []
        for hv in hs_e:
            arr_e = jc[(jc.package == pk) & np.isclose(jc.h, hv)]['site_net'].to_numpy()
            mu_e = float(arr_e.mean())
            means_e.append(mu_e)
            lo_e.append(mu_e - float(arr_e.min()))
            hi_e.append(float(arr_e.max()) - mu_e)
        px_e = xe_pos + (k_idx - 1) * 0.25
        e.bar(px_e, means_e, width=0.22, color=col_e, alpha=0.86, label=clab_e, zorder=3)
        e.errorbar(px_e, means_e, yerr=[lo_e, hi_e], fmt='none', ecolor=INK, elinewidth=0.6, capsize=1.5, zorder=4)
        if k_idx == 2:
            top_max_bar = means_e[-1]
    lead_max = inj_35_mean - top_max_bar
    e.text(-0.42, inj_35_mean + 0.005, f'Gas grid: {inj_35_mean:.3f}', fontsize=7.0, color=C['inject'], weight='bold', va='bottom', ha='left')
    e.annotate(f'{lead_max:+.3f}\nlead', xy=(3.25, 0.5 * (top_max_bar + inj_35_mean)), xytext=(2.10, 0.165),
               fontsize=7.0, color='#0E5A4D', weight='bold', ha='center', va='top', linespacing=1.02,
               arrowprops=dict(arrowstyle='->', lw=0.65, color='#0E5A4D'))
    e.set_xticks(xe_pos, ['0%', '25%', '50%', '100%'])
    e.set_xlim(-0.52, 3.52)
    e.set_ylim(-0.048, 0.225)
    e.set_yticks([-0.04, 0.00, 0.05, 0.10, 0.15, 0.20])
    e.set_xlabel('Effective heat use (%)')
    e.set_ylabel('2035 net abatement\n(t CO$_2$e MWh$^{-1}$)')
    e.legend(loc='upper left', bbox_to_anchor=(-0.02, 0.85), fontsize=7.0, handlelength=0.85, labelspacing=0.14)
    grid(e)

    # --- f: 2028-2035 Cumulative Net Abatement + Realistic CHP Heat-Recovery (h=25%, 40%) Markers ---
    rc_fl = rc[rc.portfolio_basis == 'Existing_Biogas_Fleet'].set_index('strategy')
    rc_rmp = rc[rc.portfolio_basis == 'Gradual_Transition_Ramp'].set_index('strategy')
    rc_ad = rc[rc.portfolio_basis == 'PanEurope_Central_AD'].set_index('strategy')
    rh_b = rh[rh.heat_counterfactual == 'gas_boiler_90pct']

    strats_f = [
        ('Lock_in_Power', 'Lock-in\npower/CHP'),
        ('Switch_2033', 'Switch\n2033'),
        ('Zero_Crossing_Triage', 'Zero-cross\ntriage'),
        ('Immediate_Grid_Injection', 'Gas grid\n(2028)'),
    ]
    yh = np.arange(len(strats_f))
    fl_ab = [float(rc_fl.loc[sk, 'net_abatement_MtCO2e']) for sk, _ in strats_f]
    rm_ab = [float(rc_rmp.loc[sk, 'net_abatement_MtCO2e']) for sk, _ in strats_f]
    ad_ab = [float(rc_ad.loc[sk, 'net_abatement_MtCO2e']) for sk, _ in strats_f]

    from matplotlib.lines import Line2D
    f_ax.barh(yh - 0.26, fl_ab, height=0.22, color=C['fleet'], alpha=0.88)
    f_ax.barh(yh,        rm_ab, height=0.22, color=C['inject'], alpha=0.90)
    f_ax.barh(yh + 0.26, ad_ab, height=0.22, color='#9BBBC7', alpha=0.85, edgecolor='#527382', lw=0.35)

    # Overlay realistic CHP external boiler-heat markers (h=25% circle, h=40% diamond) on Lock-in row!
    for pb_k, y_off, col_m in [
        ('Existing_Biogas_Fleet', -0.26, '#4D3682'),
        ('Gradual_Transition_Ramp', 0.0, '#0E5A4D'),
        ('PanEurope_Central_AD', 0.26, '#3D5A69'),
    ]:
        v25 = float(rh_b[(rh_b.portfolio_basis == pb_k) & np.isclose(rh_b.h_external, 0.25)]['chp_net_MtCO2e'].iloc[0])
        v40 = float(rh_b[(rh_b.portfolio_basis == pb_k) & np.isclose(rh_b.h_external, 0.40)]['chp_net_MtCO2e'].iloc[0])
        base_v = fl_ab[0] if pb_k == 'Existing_Biogas_Fleet' else (rm_ab[0] if pb_k == 'Gradual_Transition_Ramp' else ad_ab[0])
        f_ax.plot([base_v, v40], [y_off, y_off], color=col_m, lw=1.0, zorder=4)
        f_ax.scatter([v25], [y_off], s=18, marker='o', facecolor='white', edgecolor=col_m, lw=0.95, zorder=5)
        f_ax.scatter([v40], [y_off], s=22, marker='D', facecolor=col_m, edgecolor='white', lw=0.45, zorder=6)

    xmax_f = 1090.0
    for i_h in range(1, len(strats_f)):
        f_ax.text(fl_ab[i_h] + 10.0, i_h - 0.26, f'{fl_ab[i_h]:.0f}', fontsize=7.0, va='center', ha='left', color=C['fleet'])
        f_ax.text(rm_ab[i_h] + 10.0, i_h,        f'{rm_ab[i_h]:.0f}', fontsize=7.0, va='center', ha='left', weight='bold', color='#125C55')
        f_ax.text(ad_ab[i_h] + 10.0, i_h + 0.26, f'{ad_ab[i_h]:.0f}', fontsize=7.0, va='center', ha='left', color=MUTED)
    v40_map = {}
    for pb_k in ('Existing_Biogas_Fleet', 'Gradual_Transition_Ramp', 'PanEurope_Central_AD'):
        v40_map[pb_k] = float(rh_b[(rh_b.portfolio_basis == pb_k) & np.isclose(rh_b.h_external, 0.40)]['chp_net_MtCO2e'].iloc[0])
    f_ax.text(v40_map['Existing_Biogas_Fleet'] + 16.0, -0.26, f'{fl_ab[0]:.0f}→{v40_map["Existing_Biogas_Fleet"]:.0f}', fontsize=7.0, va='center', ha='left', color=C['fleet'])
    f_ax.text(v40_map['Gradual_Transition_Ramp'] + 16.0, 0.0, f'{rm_ab[0]:.0f}→{v40_map["Gradual_Transition_Ramp"]:.0f}', fontsize=7.0, va='center', ha='left', weight='bold', color='#125C55')
    f_ax.text(v40_map['PanEurope_Central_AD'] + 16.0, 0.26, f'{ad_ab[0]:.0f}→{v40_map["PanEurope_Central_AD"]:.0f}', fontsize=7.0, va='center', ha='left', color=MUTED)

    leg_handles_f = [
        Patch(facecolor=C['fleet'], alpha=0.88, label='Fleet (+173)'),
        Patch(facecolor=C['inject'], alpha=0.90, label='Ramp (+393)'),
        Patch(facecolor='#9BBBC7', edgecolor='#527382', lw=0.35, alpha=0.85, label='Ceiling (+584)'),
        Line2D([0], [0], marker='o', color='none', markerfacecolor='white', markeredgecolor=INK, markeredgewidth=0.95, markersize=4.5, label='25% CHP'),
        Line2D([0], [0], marker='D', color='none', markerfacecolor=INK, markeredgecolor='white', markeredgewidth=0.45, markersize=4.5, label='40% CHP'),
    ]
    f_ax.set_yticks(yh, [s_[1] for s_ in strats_f])
    f_ax.set_ylim(3.55, -0.68)
    f_ax.set_xlim(0, xmax_f); f_ax.set_xticks([0, 250, 500, 750, 1000])
    f_ax.set_xlabel('2028–2035 abatement (Mt CO$_2$e)')
    f_ax.legend(handles=leg_handles_f, loc='upper right', bbox_to_anchor=(1.02, 0.98), fontsize=7.0, handlelength=0.85, labelspacing=0.14,
                frameon=True, facecolor='white', edgecolor='none', framealpha=0.92)
    grid(f_ax, 'x')

    for axis_obj, ltr in zip([a, b_maps[0], c, d, e, f_ax], 'abcdef'):
        label(f, axis_obj, ltr)
    export(f, 'fig4_boundaries')


if __name__ == '__main__':
    jobs = {'1': fig1_trajectory, '2': fig2_mechanism, '3': fig3_spatial_scale, '4': fig4_boundaries}
    for k in sys.argv[1:] or jobs:
        jobs[k]()
