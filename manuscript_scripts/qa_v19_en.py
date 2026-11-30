"""Clean-room portable numerical, editorial, visual/export, 24z+46z LP replay, and Word (.docx) QA for v19_en.

Operates cleanly in TWO modes with ZERO external author-directory dependencies:
  1. `full_manuscript` mode (inside `manuscript/revision_v19_en/`): executes all data, LP replay, ledger closure,
     TeX prose, figure geometry/TIFF, compiled PDF, and DOCX checks;
  2. `cleanroom_repo` mode (inside an isolated `/tmp` copy of `github_repo_v19/`): executes all 95+ source-data SHA-256
     checks, solver QA checks, 24-zone and 46-zone open-source HiGHS LP replay benchmarks, exact Shapley/Mobius
     recomputations, plant-gate raw-biogas functional-unit ledger closure, RED II Annex VI Part D hybrid LCA checks,
     coupled retirement/rollout verification, Table S12 unique-key run-count checks, and bundled figure PDF checks.
"""
from __future__ import annotations
from pathlib import Path
import hashlib
import itertools
import json
import re
import subprocess
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
V = HERE.parent
SD = V / 'source_data'
Q = V / 'qa'
Q.mkdir(parents=True, exist_ok=True)
IS_FULL_MANUSCRIPT = (V / 'sections').is_dir() and (V / 'main_v19_en.tex').is_file()
checks = []


def check(name, ok, detail=None):
    checks.append({'check': name, 'passed': bool(ok), 'detail': detail})


def close(name, a, b, tol=1e-9):
    e = float(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float))))
    check(name, np.isfinite(e) and e <= tol, {'max_abs_error': e, 'tolerance': tol})


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(n):
    return pd.read_csv(SD / f'{n}.csv')


# 1. Verify source_manifest SHA-256 integrity (100% self-contained inside source_data/)
manifest = json.loads((SD / 'source_manifest.json').read_text())
check('source_manifest_nonempty', len(manifest) >= 25, len(manifest))
for rel, r in manifest.items():
    p = SD / rel
    check('sha:' + rel, p.is_file() and sha(p) == r['sha256'])

# 2. In author workspace, verify ALL prior manuscript deliverables (v14..v18_en) remain strictly untouched
if IS_FULL_MANUSCRIPT:
    ROOT = V.parents[1]
    for ver in ('v14', 'v15', 'v16', 'v17', 'v17_en', 'v18_en'):
        vm_path = ROOT / f'manuscript/{ver}_delivery_manifest.json'
        if vm_path.is_file():
            vm = json.loads(vm_path.read_text())
            p_pdf = ROOT / f'manuscript/main_{ver}.pdf'
            if not p_pdf.is_file():
                p_pdf = ROOT / f'manuscript/revision_{ver}/main_{ver}.pdf'
            if p_pdf.is_file():
                check(f'{ver}_main_pdf_unchanged', sha(p_pdf) == vm['files'][f'main_{ver}.pdf']['sha256'])
            if f'main_{ver}.docx' in vm['files']:
                p_dx = ROOT / f'manuscript/main_{ver}.docx'
                if not p_dx.is_file():
                    p_dx = ROOT / f'manuscript/revision_{ver}/main_{ver}.docx'
                if p_dx.is_file():
                    check(f'{ver}_main_docx_unchanged', sha(p_dx) == vm['files'][f'main_{ver}.docx']['sha256'])

# 3. Verify BOTH open-source SciPy HiGHS LP replay benchmarks (24-zone AND 46-zone continental + fleet repurposing!)
replay24 = subprocess.run([sys.executable, str(V / 'example/replay.py')], capture_output=True, text=True)
check('open_lp_replay_24zone_passes', replay24.returncode == 0, replay24.stdout.strip()[:240])
replay46 = subprocess.run([sys.executable, str(V / 'example/replay_46zone.py')], capture_output=True, text=True)
check('open_lp_replay_46zone_passes', replay46.returncode == 0, replay46.stdout.strip()[:240])

# 4. Verify bundled solver QA summaries (V39 + V40 + V41) and 13-case monolithic 8,760-h accuracy
for qfn in ['analyze_v39_qa.json', 'v40_closure_run_qa.json', 'v41_closure_run_qa.json']:
    qp = SD / 'solver_qa' / qfn
    check(f'solver_qa_bundled:{qfn}', qp.is_file() and json.loads(qp.read_text()).get('passed', False))

mono_path = SD / 'monolithic_vs_monthly_anchor_qa.json'
check('monolithic_vs_monthly_qa_exists', mono_path.is_file())
if mono_path.is_file():
    mq = json.loads(mono_path.read_text())
    diffs = [abs(float(r['diff'])) for r in mq['cases']]
    check('monolithic_13_cases', len(diffs) == 13, len(diffs))
    check('monolithic_vs_monthly_accuracy', max(diffs) <= 0.012, {'max_abs_diff_D': max(diffs), 'n_cases': len(diffs)})
    fact_c = [r for r in mq['cases'] if str(r['case']) in ('Fact_B2035_V2028_C2035_WS03', 'Factorial_B35_V28_C35_WS03')]
    check('factorial_monolithic_exact_v39_input', len(fact_c) == 1 and abs(float(fact_c[0]['D_monthly_anchored_8760h']) - 0.495878264) < 1e-5, fact_c)

# 5. Verify 7-portfolio x 4-year x 36-weather core matrix, retirement counterfactual, & unified plant-gate raw ledger
pbw = read('portfolios_by_weather')
check('portfolios_1008_unique', len(pbw) == 1008 and not pbw.duplicated(['tag', 'year', 'weather']).any(), len(pbw))
check('fleet_uses_retirement_counterfactual', (pbw[pbw.tag == 'Fleet']['counterfactual_basis'] == 'ERAA_100pct_retirement_reanchored').all())
close('central_2035_raw_475_48_TWh', pbw[(pbw.tag == 'Central') & (pbw.year == 2035)]['biomethane_TWh'].mean(), 447.3297947505765 / 0.9408, 1e-2)
close('central_2035_site_el_190_19_TWhe', pbw[(pbw.tag == 'Central') & (pbw.year == 2035)]['site_generation_TWh'].mean(), 0.40 * 447.3297947505765 / 0.9408, 1e-2)
for tag_m in ['Central', 'EU27_Central', 'Fleet', 'Legacy15_FoodWaste']:
    sub_m = pbw[pbw.tag == tag_m].pivot(index='weather', columns='year', values='D')
    check(f'{tag_m}_36_weathers_monotone_decline', (np.diff(sub_m[[2028, 2030, 2033, 2035]].to_numpy(), axis=1) < 0).all())

fu_df = read('functional_unit_ledger_v40')
check('fu_ledger_route1_40pct_exact', np.allclose(fu_df['route1_onsite_electricity_TWh_e'], 0.40 * fu_df['plant_gate_raw_biogas_TWh'], atol=1e-3))
check('fu_ledger_route2_K09408_exact', np.allclose(fu_df['route2_deliverable_biomethane_TWh'], 0.9408 * fu_df['plant_gate_raw_biogas_TWh'], atol=1e-2))
check('fu_ledger_route2_upgload_exact', np.allclose(fu_df['route2_upgrading_electricity_load_TWh_e'], 0.03 * fu_df['route2_deliverable_biomethane_TWh'], atol=1e-3))

# Verify statutory RED II Part D vs engineering inventory separation & Table S12 unique-key run counts
red_df = read('red_ii_part_d_lca_v40').set_index('feedstock_key')
close('red_ii_manure_etd_0_9', red_df.loc['manure', 'e_td_statutory_g_MJ'], 0.9, 1e-9)
close('red_ii_biowaste_etd_0_5', red_df.loc['biowaste_sludge', 'e_td_statutory_g_MJ'], 0.5, 1e-9)
close('red_ii_manure_esca_111_9', red_df.loc['manure', 'e_sca_statutory_g_MJ'], -111.9, 1e-9)
close('red_ii_residue_statutory_etd_zero', [red_df.loc['agri_residues', 'e_td_statutory_g_MJ'], red_df.loc['woody_biosng', 'e_td_statutory_g_MJ']], [0.0, 0.0], 1e-9)
check('red_ii_upstream_formula_exact', np.allclose(
    red_df['e_ec_statutory_g_MJ'] + red_df['e_td_statutory_g_MJ'] + red_df['e_sca_statutory_g_MJ'] + red_df['e_eng_td_g_MJ'] + red_df['e_eng_proc_ex_elec_leak_g_MJ'],
    red_df['net_upstream_g_per_MJ_CH4'], atol=1e-9
))

cov_df = read('experiment_coverage_matrix').set_index('Experiment_module')
check('coverage_table_single_country_1008', '1,008 annual pairs (960 + 48)' in str(cov_df.loc['Single-country perturbations and Top-6 5x checks', 'Run_count']))
check('coverage_table_load_slowvre_96', '96 annual pairs (80 + 16)' in str(cov_df.loc['Forward upgrading/HP load and slower-VRE 2035', 'Run_count']) and
      len(read('exp5_explicit_load_vs_proxy')) + len(read('exp6_slow_vre_2035')) == 96)
check('coverage_table_sites_64_ann_64_mon', '64 annual (32 + 32) + 64 monthly pairs' in str(cov_df.loc['Operating-plant benchmarks (Pinerolo and Ruhleben)', 'Run_count']) and
      len(read('site52/site_year')) + len(read('exp_site_46z_by_weather')) == 64 and len(read('site52/matched_sites')) == 64)

# Verify Round-3 post-processing closures: Ramp fossil TWh, same-dose superposition, and common-R0 S22
rc_chk = read('rollout_cumulative_2028_2035')
rmp_grd_f = float(rc_chk[(rc_chk.portfolio_basis == 'Gradual_Transition_Ramp') & (rc_chk.strategy == 'Immediate_Grid_Injection')]['fossil_displaced_TWh'].iloc[0])
close('ramp_grid_fossil_displaced_2345_51_TWh', rmp_grd_f, 2345.508323, 0.05)
sup_chk = read('superposition_vs_saturation_30country')
close('superposition_2035_same_dose_447_33_TWh', sup_chk[sup_chk.year == 2035]['joint_continental_TWh'].mean(), 447.329795, 1e-2)
close('superposition_2035_same_dose_minus_5_55_pct', sup_chk[sup_chk.year == 2035]['saturation_pct'].mean(), -5.546176, 1e-2)

# 6. Verify 30-country coverage
c30 = read('country_30_summary')
check('country_30_120_rows', len(c30) == 120 and c30.country.nunique() == 30, {'rows': len(c30), 'n_ctry': int(c30.country.nunique())})

# 7. Independently recompute exact 2^3 mechanism Shapley & Mobius (n=8) and 2x2 scale-vs-mix Shapley & Mobius (n=36)
stored_sh = read('shapley_by_weather')
stored_mob = read('mobius_by_weather')
m23 = read('mechanism_2x3_by_weather')
check('mechanism_2x3_64_rows', len(m23) == 64 and m23.weather.nunique() == 8)
names3 = ['background_year', 'vre_year', 'price_year']
for w, g in m23.groupby('weather'):
    for metric in ['D', 'avoided_GWP100']:
        cells = {(int(r.background_year == 2035), int(r.vre_year == 2035), int(r.price_year == 2035)): float(getattr(r, metric)) for r in g.itertuples()}
        effs = np.zeros(3)
        perms = list(itertools.permutations(range(3)))
        for perm in perms:
            st = [0, 0, 0]
            for i in perm:
                b0 = cells[tuple(st)]
                st[i] = 1
                effs[i] += (cells[tuple(st)] - b0) / len(perms)
        tgt = stored_sh[(stored_sh.kind == 'mechanism') & (stored_sh.weather == w) & (stored_sh.metric == metric)].set_index('factor')
        close(f'mech_w{w}_{metric}_shapley', effs, tgt.loc[names3, 'effect'])
        close(f'mech_w{w}_{metric}_sum', effs.sum(), cells[(1, 1, 1)] - cells[(0, 0, 0)])
        its = stored_mob[(stored_mob.kind == 'mechanism') & (stored_mob.weather == w) & (stored_mob.metric == metric)]
        for row in its.itertuples():
            idxs = [names3.index(nm) for nm in row.factors.split('+')]
            val = 0.0
            for bits in itertools.product([0, 1], repeat=len(idxs)):
                st = [0, 0, 0]
                for i, b in zip(idxs, bits):
                    st[i] = b
                val += ((-1) ** (len(idxs) - sum(bits))) * cells[tuple(st)]
            close(f'mech_w{w}_{metric}_mob_{row.factors}', val, row.effect)

s22 = read('scale_2x2_by_weather')
check('scale_2x2_all_36_weathers', s22.groupby('pair').weather.nunique().min() == 36, s22.groupby('pair').weather.nunique().to_dict())
close('scale_2x2_common_R0_fleet_D11', s22[s22.pair == 'scale_FW_to_Fleet']['D_11_both'].mean(), 0.144306357, 1e-5)
sh_s22 = read('shapley_summary')
close('scale_FW_to_Fleet_70_7_mix', sh_s22[(sh_s22.kind == 'scale_FW_to_Fleet') & (sh_s22.metric == 'D') & (sh_s22.factor == 'mix')]['share_of_change_pct'].iloc[0], 70.66064, 1e-2)
close('scale_Fleet_to_Central_83_8_vol', sh_s22[(sh_s22.kind == 'scale_Fleet_to_Central') & (sh_s22.metric == 'D') & (sh_s22.factor == 'total')]['share_of_change_pct'].iloc[0], 83.84473, 1e-2)
for r in s22.itertuples():
    phi_mix_chk = 0.5 * ((r.D_10_mix_only - r.D_00) + (r.D_11_both - r.D_01_vol_only))
    phi_tot_chk = 0.5 * ((r.D_01_vol_only - r.D_00) + (r.D_11_both - r.D_10_mix_only))
    if abs(phi_mix_chk - r.phi_mix) > 1e-10 or abs(phi_tot_chk - r.phi_total) > 1e-10:
        check(f'scale2x2_{r.pair}_w{r.weather}', False)
check('scale_2x2_exact_shapley_identity', True)

# 8. Verify site52 operational benchmarks (Berlin Ruhleben & Pinerolo)
sy = read('site52/site_year')
close('Pinerolo_annual_D', [round(sy[(sy.site == 'Pinerolo') & (sy.year == 2028)].D.mean(), 3),
                            round(sy[(sy.site == 'Pinerolo') & (sy.year == 2035)].D.mean(), 3)], [0.660, 0.464], 1e-6)
close('Ruhleben_annual_D', [round(sy[(sy.site == 'Ruhleben') & (sy.year == 2028)].D.mean(), 3),
                            round(sy[(sy.site == 'Ruhleben') & (sy.year == 2035)].D.mean(), 3)], [0.557, 0.095], 1e-6)
ruh35 = read('site52/ruhleben_thresholds')
ruh35 = ruh35[ruh35.year == 2035]
check('Ruhleben_2035_738_of_768_positive', len(ruh35) == 768 and int((ruh35.grid_minus_chp_at_q1 > 0).sum()) == 738)

exports = []
word_counts = None

# 9-12. Full manuscript TeX / Figures / PDF / DOCX checks (when running inside manuscript/revision_v19_en)
if IS_FULL_MANUSCRIPT:
    from PIL import Image
    import fitz
    import docx

    def clean_words(s):
        s = re.sub(r'\\(?:sub)?section\*?\{[^}]*\}', '', s)
        s = re.sub(r'\\(?:cite\w*|ref|label|path)\{[^}]*\}', '', s)
        s = re.sub(r'\\Fig\w+', '', s)
        return s.strip().split()

    abs_en_raw = (V / 'sections/abstract.tex').read_text().strip()
    intro_raw = (V / 'sections/introduction.tex').read_text()
    abs_words = len(abs_en_raw.split())
    check('abstract_en_150word_limit', 115 <= abs_words <= 150, abs_words)
    check('abstract_no_parentheses', '(' not in abs_en_raw and ')' not in abs_en_raw)
    check('abstract_explicit_conditions_c_minor_1', all(tok in abs_en_raw for tok in ['without heat', '0.194', '0.161', '0.014', '173', '393']))
    check('introduction_no_parentheses', '(' not in intro_raw and ')' not in intro_raw)

    intro_paras = [b.strip() for b in re.split(r'\n\s*\n', re.sub(r'\\section\*\{[^}]*\}', '', intro_raw)) if b.strip()]
    check('introduction_four_paragraphs', len(intro_paras) == 4, len(intro_paras))
    check('introduction_p4_here_we', intro_paras[-1].startswith('Here we'), intro_paras[-1][:24])
    ni = len(clean_words(intro_raw))
    check('introduction_word_count', 750 <= ni <= 1250, ni)

    blocks = re.split(r'\\subsection\*\{([^}]*)\}', (V / 'sections/results.tex').read_text())
    counts = []
    for i in range(1, len(blocks), 2):
        nw = len(clean_words(blocks[i + 1]))
        counts.append(nw)
        check('results_word_count:' + blocks[i], 450 <= nw <= 1050, {'words': nw})
    check('results_four_sections', len(counts) == 4)

    main_flow_raw = '\n'.join((V / 'sections' / f_s).read_text() for f_s in ['introduction.tex', 'results.tex', 'discussion.tex', 'methods.tex'])
    flow_refs = []
    for r_lab in re.findall(r'\\ref\{([^}]+)\}', main_flow_raw):
        if r_lab not in flow_refs:
            flow_refs.append(r_lab)
    first_main_figs = [r for r in flow_refs if r in ('fig:trajectory', 'fig:mechanism', 'fig:spatial', 'fig:boundaries')]
    first_ed_figs = [r for r in flow_refs if r.startswith('fig:ed')]
    first_supp_tabs = [r for r in flow_refs if r.startswith('tab:')]
    expected_supp_tabs = [
        'tab:resource', 'tab:overlap', 'tab:factorial', 'tab:validation',
        'tab:sites', 'tab:scale', 'tab:lca_fu', 'tab:sens_v40',
        'tab:cost', 'tab:rollout_decomp', 'tab:literature', 'tab:coverage'
    ]
    check('main_figures_sequential_order', first_main_figs == ['fig:trajectory', 'fig:mechanism', 'fig:spatial', 'fig:boundaries'], first_main_figs)
    check('extended_data_sequential_order', first_ed_figs == [f'fig:ed{i}' for i in range(1, 11)], first_ed_figs)
    check('supp_tables_sequential_order', first_supp_tabs == expected_supp_tabs, first_supp_tabs)

    methods_txt = (V / 'sections/methods.tex').read_text()
    results_txt = (V / 'sections/results.tex').read_text()
    disc_txt = (V / 'sections/discussion.tex').read_text()
    check('methods_exact_capacities_verified', all(tok in methods_txt for tok in [
        '365.4 to 708.6', '519.8 to 890.7', '206.0 to 229.4', '62.7 to 125.9', '254.0 to 203.1', '55.1 to 15.3'
    ]))
    check('methods_exact_weathers_and_scales', 'WS03, 06, 09, 11, 20, 23, 28 and 33' in methods_txt and '10, 50, 100, 200, 350, 500, 750 and 1,000' in methods_txt)
    check('methods_voll_1e5_stated', '100,000 EUR per MWh' in methods_txt or '10^{5}' in methods_txt)
    check('methods_source_data_v19_cited', 'Source_Data_v19_en.xlsx' in methods_txt and 'Source_Data_v18_en.xlsx' not in methods_txt)
    check('cyprus_2035_not_isolated', 'isolated Cyprus' not in results_txt and 'isolated Cyprus' not in disc_txt)
    check('no_unconditional_or_fallacy_overclaim', 'unconditional' not in disc_txt.lower() and 'widespread policy fallacy' not in disc_txt.lower() and 'physical phase transition' not in results_txt.lower())
    check('bxv_interaction_not_overattributed', 'flexible loads and interconnectors amplify' not in results_txt.lower())
    check('statutory_red_ii_part_d_cited', 'Giuntoli2017JRC' in methods_txt and '111.9' in methods_txt)

    sections = '\n'.join(p.read_text() for p in (V / 'sections').glob('*.tex'))
    tex = sections + '\n' + '\n'.join(p.read_text() for p in (V / 'tables').glob('*.tex'))
    check('zero_chinese_chars_in_tex', not re.search(r'[\u4e00-\u9fff]', tex))
    banned_en = [
        'delve', 'pivotal', 'underscores', 'testament', 'tapestry', 'shed light on',
        'it is worth noting', 'it should be noted', 'it must be emphasized', 'comprehensive landscape',
        'in summary,', 'in conclusion,', 'to summarize,',
        'price scissors', 'practically vanishes', 'run harder', 'k-adjusted', 'unadjusted', 'closes eraa',
        'retired-counterfactual', 'array-matched', 'uncalibrated', 'without supply confounding',
        'never double-counted', 'fails to restore', 'clean-room verification', 'legacy food', 'legacy 15'
    ]
    for marker in banned_en:
        check('anti_ai_cliche_absent:' + marker, marker not in tex.lower())

    preamble_txt = (V / 'preamble_v19_en.tex').read_text()
    supp_tex_txt = (V / 'sections/supplement.tex').read_text()
    ov_tab_txt = (V / 'tables/overlap_table.tex').read_text()
    check('note5_access50_exact_error_a_minor_3', '<0.4\\%' not in supp_tex_txt and '4.02' in supp_tex_txt and '1.59\\%' in supp_tex_txt and '2.24\\%' in supp_tex_txt)
    check('table_s2_warmstart_36w_label', 'warm-start hydro (36w primary)' in ov_tab_txt and 're-solved hydro (36w primary)' not in ov_tab_txt)
    check('captions_full_justified_tex', 'justification=justified' in preamble_txt and 'justification=raggedright' not in preamble_txt and 'justification=raggedright' not in supp_tex_txt)
    bib_text = (V / 'references_v19_en.bib').read_text()
    bibkeys = set(re.findall(r'^@\w+\{([^,]+),', bib_text, re.M))
    cites = {k.strip() for g in re.findall(r'\\cite\w*\{([^}]+)\}', tex) for k in g.split(',')}
    check('all_citations_defined', cites <= bibkeys, {'cited': len(cites), 'defined': len(bibkeys), 'missing': sorted(cites - bibkeys)})
    check('bibliography_subjournal_depth', len(cites) >= 48, {'cited_count': len(cites)})
    labels = re.findall(r'\\label\{([^}]+)\}', tex)
    refs = re.findall(r'\\ref\{([^}]+)\}', tex)
    check('unique_labels', len(labels) == len(set(labels)))
    check('all_crossrefs_defined', set(refs) <= set(labels), sorted(set(refs) - set(labels)))
    check('no_nan_in_tables', not any(re.search(r'\bnan\b', p.read_text(), re.I) for p in (V / 'tables').glob('*.tex')))
    check('no_tabs_in_tables', not any('\t' in p.read_text() for p in (V / 'tables').glob('*.tex')))
    word_counts = {'abstract': abs_words, 'introduction': ni, 'results': counts, 'cited_references': len(cites)}

    figs = sorted((V / 'figures').glob('*.pdf'))
    check('15_figures', len(figs) == 15, len(figs))
    for p in figs:
        name = p.stem
        qa_f = json.loads((Q / f'{name}_qa.json').read_text())
        check('plot_geometry:' + name, qa_f['passed'] and not qa_f['outside_text'] and not qa_f['text_below_7pt'],
              {'outside': qa_f.get('outside_text'), 'small': qa_f.get('text_below_7pt')})
        for ext in ['pdf', 'svg', 'png', 'tiff']:
            check(f'export:{name}.{ext}', p.with_suffix('.' + ext).is_file())
        doc_f = fitz.open(p)
        width = doc_f[0].rect.width * 25.4 / 72.0
        fig_txt = doc_f[0].get_text()
        check('figure_width:' + name, abs(width - 180) < 0.2, width)
        check('vector_text:' + name, len(fig_txt.strip()) > 40)
        im = Image.open(p.with_suffix('.tiff'))
        dpi = tuple(float(x) for x in im.info.get('dpi', (0, 0)))
        check('TIFF600:' + name, min(dpi) >= 599, dpi)
        im_png = np.asarray(Image.open(p.with_suffix('.png')).convert('RGB'))
        ink_cols = np.where((im_png < 252).any(axis=2).any(axis=0))[0]
        ink_l_mm = float(ink_cols[0]) / im_png.shape[1] * 180.0
        ink_r_mm = float(ink_cols[-1] + 1) / im_png.shape[1] * 180.0
        check('fullwidth_ink:' + name, ink_l_mm <= 1.2 and ink_r_mm >= 178.8,
              {'left_mm': round(ink_l_mm, 3), 'right_mm': round(ink_r_mm, 3)})
        exports.append({'figure': name, 'width_mm': round(width, 2), 'tiff_dpi': dpi, 'pdf_sha256': sha(p)})

    if (V / 'main_v19_en.pdf').exists():
        doc = fitz.open(V / 'main_v19_en.pdf')
        texts = [p.get_text() for p in doc]
        check('PDF_no_unresolved_marks', all('??' not in t for t in texts))
        check('PDF_no_replacement_character', all('\ufffd' not in t for t in texts))
        check('PDF_zero_chinese_chars', not any(re.search(r'[\u4e00-\u9fff]', t) for t in texts))
        raw_joined = re.sub(r'([/-])\s*\n\s*', r'\1', '\n'.join(texts))
        full_pdf_txt = re.sub(r'\s+', ' ', raw_joined)
        pdf_uris = {l.get('uri', '') for p in doc for l in p.get_links() if l.get('uri')}
        check('PDF_uri_links:zenodo', 'https://doi.org/10.5281/zenodo.24361422' in pdf_uris)
        check('PDF_uri_links:github', 'https://github.com/CAOXINGWEN/europe-biomethane-power-value' in pdf_uris)
        check('PDF_aff2_no_pkusz', 'Governance, Peking University' not in full_pdf_txt)
        check('PDF_ieee_email_removed', 'zhengguangliu@ieee.org' not in full_pdf_txt)
        for req_tok in [
            'Xingwen Cao', 'Zhengguang Liu', 'Hailong Li', 'Haoran Zhang', 'Lingyue Wang',
            'School of Urban Planning and Design, Peking University Shenzhen Graduate School',
            'Guangdong Provincial Key Laboratory of Energy Transition Risk Perception and Sustainable Governance, Shenzhen, Guangdong 518055, China.',
            'Department of Chemical Engineering, University of Manchester',
            'Future Energy Center, Mälardalen University', 'Västerås, Sweden',
            'School of Information Management, Xinjiang University of Finance and Economics, Urumqi, 830012, China.',
            'h.zhang@pku.edu.cn', 'xingwen_cao@pku.edu.cn', 'zhengguang.liu@manchester.ac.uk', 'hailong.li@mdu.se', 'wlingyue@xjufe.edu.cn',
            'Acknowledgements', '52472316, 52341203, and 52461160297', '2026D01C342', 'High-performance Computing Platform of Peking University',
            '10.5281/zenodo.24361422', 'github.com/CAOXINGWEN/europe-biomethane-power-value',
            'M. Rexeis', '10.2760/541016'
        ]:
            check('PDF_author_meta:' + req_tok[:28], req_tok in full_pdf_txt)
        check('PDF_jec_author_fixed', 'R. Martin' not in full_pdf_txt)
        check('PDF_no_placeholder_deposit', 'will be deposited' not in full_pdf_txt and 'will be archived' not in full_pdf_txt)
        log = (V / 'main_v19_en.log').read_text(errors='replace')
        for token in ['undefined citations', 'undefined references', 'Missing character:', 'Overfull \\hbox', 'Overfull \\vbox', 'Float too large']:
            check('TeX_log_absent:' + token, token not in log)
        pages, out = [], []
        for i, p in enumerate(doc):
            spans = [s for b in p.get_text('dict')['blocks'] if 'lines' in b for l in b['lines'] for s in l['spans'] if s['text'].strip()]
            for s in spans:
                b = fitz.Rect(s['bbox'])
                if b.x0 < 0 or b.y0 < 0 or b.x1 > p.rect.width + 1 or b.y1 > p.rect.height + 1:
                    out.append([i + 1, s['text']])
            pages.append({'page': i + 1, 'text_characters': len(texts[i]), 'label': p.get_label()})
        check('PDF_text_within_page', not out, out)
        check('PDF_no_blank_pages', all(pg['text_characters'] >= 300 for pg in pages), [pg for pg in pages if pg['text_characters'] < 300])
        (Q / 'pdf_pages.json').write_text(json.dumps(pages, ensure_ascii=False, indent=2))

    for dname, exp_imgs, exp_tabs in [('main_v19_en.docx', 15, 12), ('supplement_v19_en.docx', 11, 12)]:
        dp = V / dname
        check(f'DOCX_exists:{dname}', dp.is_file())
        if dp.is_file():
            dd = docx.Document(dp)
            all_p = '\n'.join(p.text for p in dd.paragraphs)
            all_t = '\n'.join(c.text for t in dd.tables for r in t.rows for c in r.cells)
            combined = all_p + '\n' + all_t
            check(f'DOCX_images:{dname}', len(dd.inline_shapes) == exp_imgs, len(dd.inline_shapes))
            check(f'DOCX_tables:{dname}', len(dd.tables) == exp_tabs, len(dd.tables))
            leaked = [tok for tok in [r'\cite', r'\ref', r'\textbf', r'\mathrm', '$$', '@@'] if tok in combined]
            check(f'DOCX_no_raw_latex:{dname}', not leaked and '$' not in combined and '\\' not in combined, leaked)
            check(f'DOCX_zero_chinese_chars:{dname}', not re.search(r'[\u4e00-\u9fff]', combined))
            check(f'DOCX_title:{dname}', 'Non-fossil sinks and spatial lock-in erode the climate value of European biomethane power' in all_p)
            check(f'DOCX_authors:{dname}', all(nm in all_p for nm in ['Xingwen Cao', 'Zhengguang Liu', 'Hailong Li', 'Haoran Zhang', 'Lingyue Wang', 'h.zhang@pku.edu.cn']) and 'zhengguangliu@ieee.org' not in all_p)
            if dname == 'main_v19_en.docx':
                check('DOCX_coauthor_emails', all(em in all_p for em in ['xingwen_cao@pku.edu.cn', 'zhengguang.liu@manchester.ac.uk', 'hailong.li@mdu.se', 'wlingyue@xjufe.edu.cn']))
                check('DOCX_acknowledgements_grants', all(g in all_p for g in ['Acknowledgements', '52472316, 52341203, and 52461160297', '2026D01C342', 'High-performance Computing Platform of Peking University']))
                check('DOCX_github_zenodo_links', 'https://doi.org/10.5281/zenodo.24361422' in all_p and 'https://github.com/CAOXINGWEN/europe-biomethane-power-value' in all_p)
                check('DOCX_jec_author_fixed', 'M. Rexeis' in all_p and '10.2760/541016' in all_p and 'R. Martin' not in all_p)
else:
    # Clean-room repository mode: also verify bundled publication PDFs in figures/ if present
    if (V / 'figures').is_dir():
        figs_cr = sorted((V / 'figures').glob('*.pdf'))
        check('cleanroom_15_figures_bundled', len(figs_cr) == 15, len(figs_cr))

result = {
    'mode': 'full_manuscript' if IS_FULL_MANUSCRIPT else 'cleanroom_repo',
    'passed': all(c['passed'] for c in checks),
    'checks': len(checks),
    'failed': [c for c in checks if not c['passed']],
    'word_counts': word_counts,
    'figure_exports': exports,
    'details': checks
}
(Q / 'v19_en_integrity_checks.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
print(json.dumps({k: v for k, v in result.items() if k not in ['details', 'figure_exports']}, ensure_ascii=False, indent=2))
sys.exit(0 if result['passed'] else 1)
