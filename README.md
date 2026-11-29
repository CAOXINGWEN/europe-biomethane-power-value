# Non-fossil sinks and spatial lock-in erode the climate value of European biomethane power

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24361422.svg)](https://doi.org/10.5281/zenodo.24361422)

Official data, open-source 24-zone and 46-zone paired linear-programming replay benchmarks, full pan-European 30-country / 46-zone dispatch engine, hybrid EU RED II Annex VI Part D life-cycle accounting, and figure-reproduction code for **`v19_en`**.

- **Authors**: Xingwen Cao, Zhengguang Liu, Hailong Li, Haoran Zhang\*, and Lingyue Wang
- **Correspondence**: Haoran Zhang (`h.zhang@pku.edu.cn`)
- **Permanent Zenodo Archive**: https://doi.org/10.5281/zenodo.24361422
- **GitHub Repository**: https://github.com/CAOXINGWEN/europe-biomethane-power-value

---

## 1. Clean-Room Verification (Zero Commercial Solver or External Data Required)

Clone or copy this repository into **any isolated directory** (e.g. `/tmp/cleanroom_test`) with Python $\ge 3.9$ and install lightweight open-source dependencies (`pip install -r requirements.txt`), then run:

```bash
# 1) Solve two 46-zone pan-European ERAA 2025 paired LPs (168 h, April 2035 WS03) via SciPy HiGHS (~6 s):
#    - Case A: Europe-30 Central sustainable AD raw biogas (475.48 TWh_raw/yr -> 190.19 TWhe/yr)
#    - Case B: Coupled existing biogas fleet repurposing (161.91 TWh_raw/yr retirement + upgrading load)
python example/replay_46zone.py

# 2) Solve 24-zone subnetwork Pinerolo (ITN1) & regional paired LPs via SciPy HiGHS (~5 s):
python example/replay.py

# 3) Run full clean-room SHA-256 provenance, exact Shapley/Mobius, functional-unit ledger, RED II LCA & QA suite:
python manuscript_scripts/qa_v19_en.py
# (or equivalently: python scripts/verify_results.py)

# 4) Regenerate all 4 main figures and 11 Extended Data / Supplementary figures from source_data/:
python scripts/reproduce_all_figures.py
```

---

## 2. Repository Layout

- `example/`:
  - `replay_46zone.py` + `case_46zone_2035_ws03.npz`: Self-contained **46-zone pan-European ERAA 2025** paired linear-programming benchmark solved with open-source `scipy.optimize.linprog(..., method='highs')` and verified to `< 1e-4` against Cardinal Optimizer (COPT).
  - `replay.py` + `cases.npz`: Self-contained 24-zone subnetwork facility and regional 168-hour paired LP benchmark.
- `source_data/` & `Source_Data_v19_en.xlsx`: All 95+ CSV/JSON/GeoJSON source tables underlying Figs. 1--4, Extended Data Figs. 1--10, Supplementary Fig. S1, and Supplementary Tables S1--S12, with full SHA-256 verification (`source_manifest.json`).
- `dispatch_v39/`: Full 46-zone (30-country) ERAA 2025 National Trends preprocessing (`inputs39.py`), single-objective `VOLL = 100,000 EUR/MWh` two-level 6-hour hydro-anchored monthly dual-simplex LP engine (`lp_core39.py`), accounting (`accounting39.py`), and campaign runner (`run_v39_suite.py`).
- `closure_v40/` & `closure_v41/`: Two-stage lexicographic LP cross-checks, expanded 13-case monolithic 8,760-hour LP verification (including array-matched country-group lignite costs), 36-weather coupled existing-fleet retirement & upgrading-load dispatch, unified plant-gate raw-biogas (`K = 0.9408`) trajectories, direct 50%-pipeline-access LP validation, forward upgrading/heat-pump electricity load checks, and 50% slower VRE growth sensitivity.
- `manuscript_scripts/` & `scripts/`: Figure-plotting, LaTeX table generation, and clean-room QA verification scripts.
- `figures/`: Vector PDF and high-resolution PNG previews of all 15 manuscript and supplementary figures.

---

## 3. External Raw Input Data Sources (for Rebuilding Full Multi-Terabyte Raw Campaigns)

Full continental raw-data preprocessing (`dispatch_v39/inputs39.py`, controlled via `export BIOMETHANE_DATA_ROOT=/path/to/raw_inputs`) ingests publicly available primary datasets:
1. **ENTSO-E ERAA 2025 National Trends** demand, PECD variable renewable profiles, hydro inflows, thermal/storage capacities, commodity prices, and NTC interconnectors: https://www.entsoe.eu/outlooks/eraa/
2. **JRC ENSPRESO** harmonized EU-28 biomass potentials (`MINBIOGAS1`, `MINBIOAGRW1`, `MINBIOMUN1`, `MINBIOSLU1`, `MINBIOFRSR1a`, `MINBIOWOOW1`): https://data.jrc.ec.europa.eu/collection/id-00138
3. **Eurostat** (`nrg_bal_peh`, `nrg_bal_c`, `env_wasfw`), **UK DUKES Table 6.4**, and **Swiss SFOE** statistics for 2023 observed biogas electricity generation and Norway/Switzerland residual biomass harmonization.
4. **Cardinal Optimizer (COPT >= 7.1)** Python interface (`coptpy`) for full 36-weather $\times$ 8,760-hour campaigns (academic license available at https://www.shanshu.ai/copt). All bundled verification scripts and single-case 24-zone/46-zone LP benchmarks run natively on open-source **SciPy HiGHS** without COPT.
