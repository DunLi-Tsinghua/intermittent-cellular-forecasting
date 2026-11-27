"""Portable paths for the public experiment code."""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANUSCRIPT = PROJECT_ROOT / '01_Manuscript'
RESULTS = PROJECT_ROOT / '03_Results'
RECORDS = PROJECT_ROOT / '06_Records'
ENVIRONMENT = PROJECT_ROOT / '05_Environment'
DATA_PATH = Path(os.environ.get('CELLULAR_DATA_PATH', PROJECT_ROOT / '04_Data' / '510957.csv'))


def project_path(name):
    path = Path(name)
    if path.is_absolute():
        return path
    if path.parts[0] in {'local_runtime', 'vendor'}:
        return ENVIRONMENT / path
    if path.parts[0] == 'paper_figures_tables':
        return MANUSCRIPT / path
    if path.suffix == '.md':
        return RECORDS / path
    if path.suffix == '.py':
        return PROJECT_ROOT / '02_Code' / path
    if path.suffix in {'.json', '.npz'}:
        return RESULTS / path
    raise ValueError(f'Unclassified artifact: {name}')
