# Renewable surpluses and spatial lock-in erode the climate value of European biogas power

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24361422.svg)](https://doi.org/10.5281/zenodo.24361422)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Official source data, open-source linear-programming replay benchmarks, pan-European 30-country / 46-zone hourly dispatch code, thermodynamic and economic boundary suites, and figure-reproduction scripts accompanying the submitted manuscript.

- **Authors**: Xingwen Cao, Zhengguang Liu, Hailong Li, Tie Liu, Lingyue Wang, and Haoran Zhang\*
- **Correspondence**: Haoran Zhang (`h.zhang@pku.edu.cn`)
- **Zenodo Archive**: https://doi.org/10.5281/zenodo.24361422
- **GitHub Repository**: https://github.com/CAOXINGWEN/europe-biomethane-power-value

> **Note during peer review**: This repository contains strictly reproducible code and harmonized source datasets (`Source_Data.xlsx` and `source_data/`). Manuscript files and pre-rendered figure binaries are intentionally excluded from version control; all figures can be regenerated locally via `python scripts/reproduce_all_figures.py`.

## Repository Structure

| Path | Description |
| :--- | :--- |
| `Source_Data.xlsx` & `source_data/` | Complete harmonized source data tables (129 CSV/JSON files across 114 Excel sheets, including `red_ii_part_d_lca.csv`, `tea_parameters_v20.csv`, `flex_chp_by_weather.csv`, `flat_vs_profile_46z.csv`, `rollout_chp_heat_sensitivity.csv`, and `review57/` coupled heat/methane/LP-economics outputs) with SHA-256 provenance manifest. |
| `example/` | Standalone open-source SciPy HiGHS 24-zone (`replay.py`) and 46-zone (`replay_46zone.py`) 168-hour LP replay benchmarks. |
| `dispatch/` | Core 30-country, 46-bidding-zone two-level 8,760-hour LP dispatch and consequential LCA accounting engine. |
| `sensitivity_analysis/` | Monolithic 8,760-hour solver validation, lexicographic VOLL equivalence, forward electricity-load runs, 50% slower-VRE buildout, and 50%-access LP benchmarks. |
| `flexible_chp/` | Endogenous wholesale price-responsive flexible biogas power dispatch (`2x/24 h`, `3x/48 h`, `4x/168 h` gas storage) and 2033 triage updates. |
| `thermodynamic_economic_analysis/` | Coupled 46-zone digester parasitic heating (12/15% biogas boilers & COP-3 heat pumps), 1,200-cell K/methane-fate scan, 46-zone 36-weather gas-linked external border imports, and multi-lens LP system economic valuation & sunk-CHP incremental switching costs. |
| `manuscript_scripts/` | Pure data-to-figure plotting scripts (`style_v26_en.py`, `main_figures_v26_en.py`, `supp_figures_v26_en.py`), flat-profile check (`run_flat_profile_check_v26.py`), and automated clean-room verification (`qa_v26_en.py`). |
| `scripts/` | Top-level entrypoints: `verify_results.py` and `reproduce_all_figures.py`. |

## Quick Verification & Figure Reproduction (Open-Source SciPy HiGHS)

Requires Python >= 3.10 with `numpy`, `scipy`, `pandas`, `matplotlib`, `openpyxl`, and `Pillow` (no commercial solver required for clean-room verification or figure regeneration; full 4,000+ pan-European annual dispatches in `dispatch/` optionally use Cardinal Optimizer / COPT).

```bash
pip install -r requirements.txt
python scripts/verify_results.py          # Runs 24-zone & 46-zone HiGHS LP replays + full numerical QA (~20 s)
python scripts/reproduce_all_figures.py   # Regenerates all 17 figures locally into figures/ from source_data/
```

## External Public Input Datasets

- **ENTSO-E ERAA 2025 National Trends** (46 bidding zones, 36 weather years): https://www.entsoe.eu/outlooks/eraa/2025/
- **JRC ENSPRESO** residual biomass potentials: https://data.jrc.ec.europa.eu/collection/id-00138
- **Eurostat Energy Balances** (`nrg_bal_peh`, `nrg_bal_c`), **UK DUKES Table 6.4**, **SFOE**, and **RED II Annex VI Part D** (`CELEX:02018L2001-20240606`).

## Citation

Please cite using `CITATION.cff` or the Zenodo archive DOI `10.5281/zenodo.24361422`.
