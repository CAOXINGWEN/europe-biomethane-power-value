# Non-fossil sinks and spatial lock-in erode the climate value of European biogas power

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24361422.svg)](https://doi.org/10.5281/zenodo.24361422)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Official source data, open-source linear-programming replay benchmarks, full pan-European 30-country / 46-zone hourly dispatch code, thermodynamic/economic boundary suites, and manuscript figure-reproduction scripts.

- **Authors**: Xingwen Cao, Zhengguang Liu, Hailong Li, Haoran Zhang\*, and Lingyue Wang
- **Correspondence**: Haoran Zhang (`h.zhang@pku.edu.cn`)
- **Zenodo Archive**: https://doi.org/10.5281/zenodo.24361422
- **GitHub Repository**: https://github.com/CAOXINGWEN/europe-biomethane-power-value

## Repository Structure

| Path | Description |
| :--- | :--- |
| `Source_Data.xlsx` & `source_data/` | Complete harmonized source data tables (including `red_ii_part_d_lca.csv`, `tea_parameters_v20.csv`, `flex_chp_by_weather.csv`, `flat_vs_profile_46z.csv`, and `review57/` coupled heat/methane/LP-economics outputs) with SHA-256 provenance manifest. |
| `example/` | Standalone open-source SciPy HiGHS 24-zone (`replay.py`) and 46-zone (`replay_46zone.py`) hourly LP replay benchmarks. |
| `dispatch/` | Core 30-country, 46-bidding-zone two-level 8,760-hour LP dispatch and consequential LCA accounting engine. |
| `sensitivity_analysis/` | Monolithic 8,760-hour solver validation, lexicographic VOLL checks, forward electricity-load runs, 50% slower-VRE buildout, and 50%-access LP benchmarks. |
| `flexible_chp/` | Endogenous wholesale price-responsive flexible biogas CHP dispatch (`2x/24 h`, `3x/48 h`, `4x/168 h` gas storage) and 2033 triage updates. |
| `thermodynamic_economic_analysis/` | Coupled 46-zone digester parasitic heating (12/15% biogas boilers & COP-3 heat pumps), 1,200-cell $K$/methane-fate scan, 46-zone 36-weather gas-linked external border imports, and multi-lens LP system economic valuation & sunk-CHP incremental switching costs. |
| `manuscript_scripts/` | Publication figure, table, and automated numerical verification scripts (`main_figures_v22_en.py`, `supp_figures_v22_en.py`, `qa_v22_en.py`). |
| `figures/` | All 17 publication-ready figures (Figures 1–4, Extended Data Figures 1–10, and Supplementary Figures S1–S3) in PDF and PNG formats. |

## Quick Verification & Figure Reproduction (Open-Source SciPy HiGHS)

Requires Python >= 3.10 with `numpy`, `scipy`, `pandas`, `matplotlib`, `openpyxl`, and `Pillow` (no commercial solver required for clean-room verification or figure regeneration; full 4,000+ pan-European annual dispatches in `dispatch/` optionally use Cardinal Optimizer / COPT).

```bash
pip install -r requirements.txt
python scripts/verify_results.py          # Runs 24-zone & 46-zone HiGHS LP replays + 281 numerical checks (~20 s)
python scripts/reproduce_all_figures.py   # Regenerates all 17 manuscript figures from source_data/
```

## External Public Input Datasets

- **ENTSO-E ERAA 2025 National Trends** (46 bidding zones, 36 weather years): https://www.entsoe.eu/outlooks/eraa/2025/
- **JRC ENSPRESO** residual biomass potentials: https://data.jrc.ec.europa.eu/collection/id-00138
- **Eurostat Energy Balances** (`nrg_bal_peh`, `nrg_bal_c`), **UK DUKES Table 6.4**, **SFOE**, and **RED II Annex VI Part D** (`CELEX:02018L2001-20240606`).

## Citation

Please cite using `CITATION.cff` or the Zenodo archive DOI `10.5281/zenodo.24361422`.
