"""Authority codes: the English universe, the MHCLG crosswalk and Isles of Scilly.

The universe is the 296 English local authorities (ONS codes beginning
E06, E07, E08 or E09) listed in VOA Council Tax stock of properties 2026,
table CTSOP1.0, at 31 March 2026. UK HPI uses the same authority codes.
The Barnsley and Sheffield codes changed on 1 April 2025 when the
Oughtibridge Mill development area transferred from Barnsley to Sheffield.
MHCLG's 2023 land estimates use the superseded codes for these authorities.
Neither MHCLG nor UK HPI publishes the Isles of Scilly.
"""

from __future__ import annotations

import re

import pandas as pd

N_ENGLISH_AUTHORITIES = 296
_ENGLISH_LA_CODE = re.compile(r"E0[6-9][0-9]{6}")
ENGLAND_CODE = "E92000001"

# Superseded MHCLG code -> current code.
MHCLG_CODE_CROSSWALK = {
    "E08000016": "E08000038",  # Barnsley
    "E08000019": "E08000039",  # Sheffield
}

ISLES_OF_SCILLY = "E06000053"
CORNWALL = "E06000052"
# Authority with no MHCLG or UK HPI value -> donor whose values it takes.
IMPUTATION_DONORS = {ISLES_OF_SCILLY: CORNWALL}


def is_english_la(code: str) -> bool:
    return isinstance(code, str) and _ENGLISH_LA_CODE.fullmatch(code) is not None


def to_current_code(code: str) -> str:
    """Map an MHCLG authority code to its current code (identity otherwise)."""
    return MHCLG_CODE_CROSSWALK.get(code, code)


def crosswalk_mhclg(frame: pd.DataFrame, code_col: str = "la_code_mhclg") -> pd.DataFrame:
    """Add the current ``la_code`` next to the MHCLG code column."""
    out = frame.copy()
    out["la_code"] = out[code_col].map(to_current_code)
    return out


def check_universe(codes: pd.Series, expected_n: int | None = N_ENGLISH_AUTHORITIES) -> None:
    """Check the count, uniqueness, format and known superseded codes.

    ``expected_n`` is 296 for the real universe; tests pass ``None`` to check
    synthetic universes of any size.
    """
    codes = pd.Series(codes)
    problems = []
    if expected_n is not None and len(codes) != expected_n:
        problems.append(f"{len(codes)} rows, expected {expected_n}")
    dup = codes[codes.duplicated()].unique().tolist()
    if dup:
        problems.append(f"duplicated codes {dup}")
    bad = [c for c in codes if not is_english_la(c)]
    if bad:
        problems.append(f"non-English or malformed codes {bad[:5]}")
    stale = sorted(set(codes) & set(MHCLG_CODE_CROSSWALK))
    if stale:
        problems.append(f"superseded codes present {stale}")
    if problems:
        raise ValueError("authority universe invalid: " + "; ".join(problems))
