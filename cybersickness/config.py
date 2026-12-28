"""Folders and settings shared by every analysis."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"

COVRD_TABLES = RESULTS / "covrd" / "tables"
COVRD_DATA = RESULTS / "covrd" / "data"
VRWALKING_RESULTS = RESULTS / "vrwalking"
CORETURN_RESULTS = RESULTS / "coreturn"
ARCHIVED = RESULTS / "archived"

SEED = 20261224  # used for every random draw unless a script says otherwise
N_BOOTSTRAP = 4000  # participant resamples behind each 95% interval
SCORE_MAX = 160  # COVRD score: 16 symptoms, each marked from 0 to 10
RIDGE_PENALTY = 0.1  # physiological correction and gate
SICKEST_QUANTILE = 0.75  # the "sickest quarter" lies at or above this quantile
