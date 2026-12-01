"""V39 Pan-European Sustainable Biomethane & Power-System Evaluation (Europe-30, 46 ERAA 2025 bidding zones).

Strictly non-destructive: all V1-V38 directories and v14-v17 manuscripts remain read-only.
"""
from pathlib import Path
from datetime import datetime, timezone
import os, sys, json, hashlib, importlib.util
sys.dont_write_bytecode = True
import numpy as np

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
DS = Path(os.environ.get('BIOMETHANE_DATA_ROOT', str(ROOT / 'dataset_one')))
RAW_ERAA = DS / '07_eraa_preprocessed/01_extracted_raw'
DASH = RAW_ERAA / 'ERAA_2025_Dashboard_RawData/ERAA_2025_DashboardRawData1/Dashboard Raw Data'
DEMAND_RAW = RAW_ERAA / 'ERAA_2025_DemandData/Demand data'
RES_RAW = RAW_ERAA / 'ERAA_2025_PECDRES/PECD - RES'
OTHER_RAW = RAW_ERAA / 'ERAA_2025_OtherData/Other Data'
COMMON_RAW = RAW_ERAA / 'ERAA_2025_CommonData/Common data'
NTC_RAW = RAW_ERAA / 'ERAA_2025_NTCs/NTCs'
ETIP_RAW = RAW_ERAA / 'ERAA_2025_EconomicTechnicalInvestmentParameters'
EVA_XLSX = DS / '15_reviewer_priority_model_v3/01_inputs/ERAA_2025_EVA.xlsx'

V36 = DS / '49_use_value_v36'
V37 = DS / '50_decarbonization_trajectory_v37'
V38 = DS / '51_mechanism_boundaries_v38'
COPT_VENDOR = DS / '39_public_validation_system_comparison_v27/validation/solver_vendor'
LUO_STATION = DS / '39_public_validation_system_comparison_v27/station/processed/luo_measured_production_hourly.csv'

YEARS = [2028, 2030, 2033, 2035]
YI = {y: i for i, y in enumerate(YEARS)}
WEATHERS = list(range(1, 37))
REP_WEATHERS = [3, 6, 9, 11, 20, 23, 28, 33]   # exact 8 representative weather years used in V38 factorial/spatial runs
TRAIN_WEATHERS = [23, 11, 9]

# 30 interconnected European countries (EU-27 + UK + NO + CH) mapped to their 46 onshore ERAA 2025 bidding zones
COUNTRY_META = [
    ('AT', 'Austria',        ['AT00'],                                         True,  True),
    ('BE', 'Belgium',        ['BE00'],                                         True,  True),
    ('BG', 'Bulgaria',       ['BG00'],                                         True,  True),
    ('CH', 'Switzerland',    ['CH00'],                                         False, False),
    ('CY', 'Cyprus',         ['CY00'],                                         True,  False),
    ('CZ', 'Czechia',        ['CZ00'],                                         True,  True),
    ('DE', 'Germany',        ['DE00'],                                         True,  True),
    ('DK', 'Denmark',        ['DKE1', 'DKW1'],                                 True,  True),
    ('EE', 'Estonia',        ['EE00'],                                         True,  False),
    ('ES', 'Spain',          ['ES00'],                                         True,  True),
    ('FI', 'Finland',        ['FI00'],                                         True,  False),
    ('FR', 'France',         ['FR00'],                                         True,  True),
    ('GB', 'United Kingdom', ['UK00', 'UKNI'],                                 False, True),
    ('GR', 'Greece',         ['GR00', 'GR03'],                                 True,  True),
    ('HR', 'Croatia',        ['HR00'],                                         True,  True),
    ('HU', 'Hungary',        ['HU00'],                                         True,  False),
    ('IE', 'Ireland',        ['IE00'],                                         True,  False),
    ('IT', 'Italy',          ['ITCA', 'ITCN', 'ITCS', 'ITN1', 'ITS1', 'ITSA', 'ITSI'], True, True),
    ('LT', 'Lithuania',      ['LT00'],                                         True,  False),
    ('LU', 'Luxembourg',     ['LUG1'],                                         True,  False),
    ('LV', 'Latvia',         ['LV00'],                                         True,  False),
    ('MT', 'Malta',          ['MT00'],                                         True,  False),
    ('NL', 'Netherlands',    ['NL00'],                                         True,  False),
    ('NO', 'Norway',         ['NOM1', 'NON1', 'NOS1', 'NOS2', 'NOS3'],         False, False),
    ('PL', 'Poland',         ['PL00'],                                         True,  False),
    ('PT', 'Portugal',       ['PT00'],                                         True,  True),
    ('RO', 'Romania',        ['RO00'],                                         True,  True),
    ('SE', 'Sweden',         ['SE01', 'SE02', 'SE03', 'SE04'],                 True,  False),
    ('SI', 'Slovenia',       ['SI00'],                                         True,  True),
    ('SK', 'Slovakia',       ['SK00'],                                         True,  False),
]

COUNTRIES = [c[0] for c in COUNTRY_META]
COUNTRY_NAMES = {c[0]: c[1] for c in COUNTRY_META}
COUNTRY_ZONES = {c[0]: c[2] for c in COUNTRY_META}
EU27_COUNTRIES = [c[0] for c in COUNTRY_META if c[3]]
EU28_COUNTRIES = EU27_COUNTRIES + ['GB']
LEGACY15_COUNTRIES = [c[0] for c in COUNTRY_META if c[4]]
ZONES = [z for c in COUNTRY_META for z in c[2]]
ZONE_TO_COUNTRY = {z: c[0] for c in COUNTRY_META for z in c[2]}

assert len(COUNTRIES) == 30 and len(ZONES) == 46 and len(EU27_COUNTRIES) == 27 and len(LEGACY15_COUNTRIES) == 15


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for blk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(blk)
    return h.hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=float) + '\n')
    tmp.replace(path)


def arrays(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k].copy() for k in f.files}


def save_arrays(path, values, overwrite=False):
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f, **values)
    tmp.replace(path)
