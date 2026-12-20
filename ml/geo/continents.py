"""ISO 3166-1 alpha-2 country code -> continent, for grouping results.

Seven-continent convention with the Americas split at Panama/Colombia;
Central America and the Caribbean count as North America. Transcontinental
countries go where most of their population lives (Russia -> Europe,
Turkey / Kazakhstan / Caucasus / Cyprus -> Asia, Egypt -> Africa).
Written out by hand to avoid a dependency; tests check it covers our data.
"""

from __future__ import annotations

import numpy as np

_CONTINENTS = {
    "Africa": "DZ AO BJ BW BF BI CV CM CF TD KM CD CG CI DJ EG GQ ER SZ ET GA GM GH GN GW KE LS LR LY MG MW "
              "ML MR MU YT MA MZ NA NE NG RE RW SH ST SN SC SL SO ZA SS SD TZ TG TN UG EH ZM ZW",
    "Asia": "AF AM AZ BH BD BT BN KH CN CY GE HK IN ID IR IQ IL JP JO KZ KW KG LA LB MO MY MV MN MM NP KP "
            "OM PK PS PH QA SA SG KR LK SY TW TJ TH TL TR TM AE UZ VN YE IO",
    "Europe": "AX AL AD AT BY BE BA BG HR CZ DK EE FO FI FR DE GI GR GG HU IS IE IM IT JE XK LV LI LT LU MT "
              "MD MC ME NL MK NO PL PT RO RU SM RS SK SI ES SJ SE CH UA GB VA",
    "North America": "AI AG AW BS BB BZ BM BQ VG CA KY CR CU CW DM DO SV GL GD GP GT HT HN JM MQ MX MS NI PA "
                     "PR BL KN LC MF PM VC SX TT TC US VI UM",
    "South America": "AR BO BR CL CO EC FK GF GY PY PE SR UY VE GS",
    "Oceania": "AS AU CK FJ PF GU KI MH FM NR NC NZ NU NF MP PW PG PN WS SB TK TO TV VU WF CX CC",
    "Antarctica": "AQ BV HM TF",
}

COUNTRY_TO_CONTINENT: dict[str, str] = {
    code: continent for continent, codes in _CONTINENTS.items() for code in codes.split()
}


def continent_of(codes) -> np.ndarray:
    """Vectorised lookup; unknown or missing codes map to "Unknown"."""
    return np.array([COUNTRY_TO_CONTINENT.get(str(c), "Unknown") for c in codes], dtype=object)


# Koppen-Geiger classes as numbered in the OSV-5M `climate` column (Beck et al. 2018
# numbering, checked against countries: EG -> 4 BWh, FI -> 27 Dfc, GB -> 15 Cfb).
# 0 = no data. Only the five main groups are used for reporting.
def climate_group(codes) -> np.ndarray:
    codes = np.asarray(codes)
    out = np.full(codes.shape, "Unknown", dtype=object)
    for lo, hi, name in [(1, 3, "A tropical"), (4, 7, "B arid"), (8, 16, "C temperate"),
                         (17, 28, "D continental"), (29, 30, "E polar")]:
        out[(codes >= lo) & (codes <= hi)] = name
    return out
