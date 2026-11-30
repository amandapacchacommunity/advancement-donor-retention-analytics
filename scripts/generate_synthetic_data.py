"""
Generate the synthetic donor universe for the Advancement Portfolio & Donor Retention project.

Scenario (fictional, unnamed organization)
-----------------------------------------
A Catholic lay mission association with an annual budget of roughly $5M. Lay missioners
serve in Africa (Kenya, Tanzania), South America (Bolivia, Brazil), Asia (Cambodia) and
North America (U.S.-Mexico border). Historically, most donors came in through a print
magazine. Between FY2021 and FY2025 the organization:

  * absorbed pandemic shocks (missioner repatriation and delayed placements, cancelled
    events, elevated mortality in an older donor base, postage and paper cost spikes,
    PPP loan forgiveness in FY2021);
  * cut the print magazine to two issues (FY2022), printed its last issue (FY2023) and
    moved to web/email appeals and missioner story campaigns;
  * launched a Mission Partner program (FY2023) that ties donors to a specific missioner;
  * leaned on intergenerational family referrals: bequests, memorial/tribute gifts and
    family pledges made on behalf of a parent or grandparent;
  * used employer data from those younger referral donors to launch matching-gift
    outreach (late FY2023).

Every number is synthetic. No real donor, missioner, employer or organization is
represented. Fiscal years run January-December. FY2020 is generated only as a
baseline so FY2021 retention can be measured.

Run:  python scripts/generate_synthetic_data.py
Writes CSVs to data/raw/.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 2025
rng = np.random.default_rng(SEED)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw"
OUT.mkdir(parents=True, exist_ok=True)

YEARS = [2021, 2022, 2023, 2024, 2025]
BASELINE = 2020

# ---------------------------------------------------------------------------
# Assumptions (documented on the site's Methods section)
# ---------------------------------------------------------------------------

# Annual mortality probability by age band, and a pandemic multiplier.
MORTALITY = [(0, 70, 0.012), (70, 80, 0.032), (80, 90, 0.085), (90, 200, 0.17)]
MORTALITY_MULT = {2021: 1.25, 2022: 1.10, 2023: 1.0, 2024: 1.0, 2025: 1.0}

# Base probability that a donor who gave last year gives again.
RETAIN_BASE = {"first_year": 0.28, "repeat": 0.66, "mid": 0.74, "major": 0.82, "sustainer": 0.90}
REACTIVATE = {1: 0.11, 2: 0.05}  # lapsed 1 year, 2+ years

# Year-level shocks to retention for non-sustainers.
YEAR_SHOCK = {2021: -0.03, 2022: -0.05, 2023: -0.01, 2024: 0.0, 2025: 0.01}

# New donors acquired through appeal channels each year (referral and memorial donors
# are generated separately from relationships, see below).
NEW_DONORS = {2021: 1150, 2022: 960, 2023: 1040, 2024: 1140, 2025: 1220}
ACQ_MIX = {  # print magazine, direct mail, web/email, missioner relationship, parish/event
    2021: [0.38, 0.27, 0.25, 0.07, 0.03],
    2022: [0.28, 0.28, 0.30, 0.09, 0.05],
    2023: [0.14, 0.27, 0.36, 0.15, 0.08],
    2024: [0.00, 0.25, 0.42, 0.22, 0.11],
    2025: [0.00, 0.22, 0.44, 0.24, 0.10],
}
ACQ_CHANNELS = ["Print magazine", "Direct mail", "Web & email", "Missioner relationship", "Parish & events"]

# Channel that solicited each gift, by year (before donor-specific adjustments).
GIFT_CHANNEL_MIX = {  # magazine reply, direct mail, web & email, parish & events
    2020: [0.40, 0.38, 0.21, 0.01],
    2021: [0.34, 0.38, 0.27, 0.01],
    2022: [0.24, 0.40, 0.32, 0.04],
    2023: [0.12, 0.40, 0.42, 0.06],
    2024: [0.00, 0.38, 0.54, 0.08],
    2025: [0.00, 0.34, 0.58, 0.08],
}
GIFT_CHANNELS = ["Print magazine", "Direct mail", "Web & email", "Parish & events"]

# Missioners in the field by region and year (FY2021 reflects repatriation/delays).
REGIONS = {
    "Africa": ["Kenya", "Tanzania"],
    "South America": ["Bolivia", "Brazil"],
    "Asia": ["Cambodia"],
    "North America": ["U.S.-Mexico border"],
}
MISSIONERS_IN_FIELD = {
    2021: {"Africa": 7, "South America": 7, "Asia": 3, "North America": 7},
    2022: {"Africa": 10, "South America": 9, "Asia": 5, "North America": 8},
    2023: {"Africa": 13, "South America": 11, "Asia": 7, "North America": 8},
    2024: {"Africa": 14, "South America": 12, "Asia": 8, "North America": 8},
    2025: {"Africa": 14, "South America": 12, "Asia": 8, "North America": 9},
}
REGION_WEIGHTS = [0.36, 0.30, 0.16, 0.18]

# Matching gifts: share of eligible employee gifts actually matched.
MATCH_CAPTURE = {2020: 0.06, 2021: 0.07, 2022: 0.08, 2023: 0.15, 2024: 0.33, 2025: 0.44}

# Fictional employers (none are real companies). ratio 0 = no matching program.
EMPLOYERS = [
    ("Lakeshore Health Partners", "Healthcare", 1.0), ("Meridian Valley Hospital", "Healthcare", 1.0),
    ("Northgate Medical Group", "Healthcare", 0.0), ("Riverside Children's Clinic", "Healthcare", 0.0),
    ("Harborline Financial", "Financial services", 2.0), ("Crestmark Insurance", "Financial services", 1.0),
    ("Pinewood Capital Advisors", "Financial services", 1.0), ("Summit Ridge Bank", "Financial services", 0.0),
    ("Bluepeak Software", "Technology", 1.0), ("Corvane Systems", "Technology", 2.0),
    ("Ironleaf Data", "Technology", 1.0), ("Brightwater Analytics", "Technology", 0.0),
    ("Fairhaven Utilities", "Energy & utilities", 1.0), ("Granite State Power", "Energy & utilities", 0.0),
    ("Oakline Engineering", "Engineering", 1.0), ("Stonebridge Construction", "Engineering", 0.0),
    ("Tidewater Pharma", "Life sciences", 1.0), ("Clearbrook Biosciences", "Life sciences", 1.0),
    ("Westfield Public Schools", "Education", 0.0), ("St. Brendan University", "Education", 0.0),
    ("Cedar Hollow County", "Government", 0.0), ("Marigold Retail Group", "Retail", 0.0),
    ("Juniper Logistics", "Logistics", 0.0), ("Self-employed / small business", "Other", 0.0),
]
EMP_NAMES = [e[0] for e in EMPLOYERS]
EMP_RATIO = {e[0]: e[2] for e in EMPLOYERS}
EMP_SECTOR = {e[0]: e[1] for e in EMPLOYERS}
# Younger referral donors skew toward large employers with matching programs.
EMP_WEIGHTS_GENERAL = np.array([3, 2, 3, 2, 2, 2, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 4, 2, 3, 3, 2, 6], float)
EMP_WEIGHTS_REFERRAL = np.array([5, 4, 3, 1, 4, 3, 2, 1, 3, 3, 2, 1, 2, 1, 2, 1, 2, 2, 3, 1, 2, 2, 1, 3], float)


def band(amount: float) -> str:
    if amount >= 10000:
        return "major"
    if amount >= 1000:
        return "mid"
    return "repeat"


# ---------------------------------------------------------------------------
# Donor table
# ---------------------------------------------------------------------------

donor_rows: list[dict] = []


def new_donor(first_year, channel, birth_year, base_amount, *, region=None, referred_by=None,
              referral_type=None, employer_pool="general"):
    did = f"D{len(donor_rows) + 1:05d}"
    age_in_2025 = 2025 - birth_year
    employer = None
    if age_in_2025 < 67 and rng.random() < 0.72:
        w = EMP_WEIGHTS_REFERRAL if employer_pool == "referral" else EMP_WEIGHTS_GENERAL
        employer = rng.choice(EMP_NAMES, p=w / w.sum())
    donor_rows.append(dict(
        donor_id=did,
        first_gift_year=first_year,
        acquisition_channel=channel,
        birth_year=int(birth_year),
        base_annual_amount=float(base_amount),
        is_sustainer=False,
        missioner_region=region,
        mission_partner_since=(first_year if region else None),
        referred_by_donor_id=referred_by,
        referral_type=referral_type,
        employer=employer,
        bequest_intention=False,
        deceased_year=None,
        last_gift_year=None,
        gave_prev=False,
        years_since_gift=99,
        first_year_flag=True,
        portfolio_officer=None,
        portfolio_type=None,
        assigned_year=None,
    ))
    return did


def draw_amount(n, median=150.0, sigma=1.25):
    return rng.lognormal(np.log(median), sigma, n)


# Legacy base: donors acquired 1995-2020, mostly through the print magazine.
N_LEGACY = 6300
legacy_first = rng.integers(1995, 2021, N_LEGACY)
legacy_birth = np.clip(rng.normal(1946, 9, N_LEGACY).round(), 1920, 1990)
legacy_channel = rng.choice(["Print magazine", "Direct mail", "Parish & events"], N_LEGACY, p=[0.74, 0.20, 0.06])
legacy_amt = draw_amount(N_LEGACY, 400, 1.2)
for i in range(N_LEGACY):
    did = new_donor(int(legacy_first[i]), legacy_channel[i], legacy_birth[i], legacy_amt[i])
    d = donor_rows[-1]
    tenure = 2020 - d["first_gift_year"]
    d["bequest_intention"] = bool(rng.random() < (0.010 + 0.0025 * min(tenure, 20) + (0.05 if legacy_amt[i] > 1000 else 0)))
    d["is_sustainer"] = bool(rng.random() < 0.06)
    d["first_year_flag"] = False

donors = pd.DataFrame(donor_rows)

# Baseline status in FY2020: ~74% active, the rest lapsed 1-2 years.
status = rng.choice(["active", "lapsed1", "lapsed2"], len(donors), p=[0.74, 0.16, 0.10])
for i, d in enumerate(donor_rows):
    if status[i] == "active" or d["is_sustainer"]:
        d["last_gift_year"], d["gave_prev"], d["years_since_gift"] = 2020, True, 0
    elif status[i] == "lapsed1":
        d["last_gift_year"], d["years_since_gift"] = 2019, 1
    else:
        d["last_gift_year"], d["years_since_gift"] = 2018, 2
    d["first_year_flag"] = d["first_gift_year"] == 2020

# ---------------------------------------------------------------------------
# Gift generation
# ---------------------------------------------------------------------------

gift_rows: list[dict] = []
pledge_rows: list[dict] = []
contact_rows: list[dict] = []
pending_bequests: list[tuple] = []


def add_gift(donor, year, amount, gift_type, channel, *, region=None, employer=None, pledge_id=None, month=None):
    month = month or int(rng.choice(range(1, 13), p=[.06, .05, .06, .07, .06, .05, .05, .05, .06, .09, .14, .26]))
    day = int(rng.integers(1, 28))
    gift_rows.append(dict(
        gift_id=f"G{len(gift_rows) + 1:06d}",
        donor_id=donor["donor_id"],
        gift_date=f"{year}-{month:02d}-{day:02d}",
        fiscal_year=year,
        amount=round(float(amount), 2),
        gift_type=gift_type,
        appeal_channel=channel,
        missioner_region=region,
        matching_employer=employer,
        pledge_id=pledge_id,
    ))


def maybe_match(donor, year, amount, month):
    emp = donor["employer"]
    if not emp or EMP_RATIO[emp] == 0 or amount < 25:
        return
    if rng.random() < MATCH_CAPTURE[year]:
        match = min(amount * EMP_RATIO[emp], 10000)
        add_gift(donor, year, match, "Matching gift", "Corporate match", employer=emp,
                 month=min(12, month + int(rng.integers(1, 3))))


def gift_channel(donor, year):
    mix = np.array(GIFT_CHANNEL_MIX[year], float)
    if donor["acquisition_channel"] == "Print magazine" and year <= 2023:
        mix[0] *= 1.6
    if donor["acquisition_channel"] == "Web & email" or 2025 - donor["birth_year"] < 60:
        mix[2] *= 1.8
    mix = mix / mix.sum()
    ch = rng.choice(GIFT_CHANNELS, p=mix)
    # Mission Partners give most gifts in response to their missioner's stories.
    if donor["missioner_region"] and rng.random() < 0.65:
        ch = "Missioner relationship"
    return ch


def give_year(donor, year):
    """Create the donor's gifts for a year. Returns annual total (excl. matches)."""
    base = donor["base_annual_amount"]
    noise = rng.lognormal(0, 0.28)
    infl = 0.95 if (year == 2022 and 1000 <= base < 10000) else 1.0
    partner_lift = 1.25 if donor["missioner_region"] else 1.0
    total = base * noise * infl * partner_lift
    region = donor["missioner_region"]
    if donor["is_sustainer"]:
        monthly = max(10, round(total / 12 / 5) * 5)
        start = 1 if donor["first_gift_year"] < year else int(rng.integers(1, 12))
        for m in range(start, 13):
            ch = "Missioner relationship" if region else "Web & email"
            add_gift(donor, year, monthly, "Recurring (monthly)", ch, region=region, month=m)
            maybe_match(donor, year, monthly, m)
        return monthly * (13 - start)
    n = 1 + rng.poisson(0.5 if base < 500 else 1.2)
    parts = rng.dirichlet(np.ones(n)) * total
    for p in parts:
        amt = max(10, round(p / 5) * 5)
        ch = gift_channel(donor, year)
        month = int(rng.choice(range(1, 13), p=[.06, .05, .06, .07, .06, .05, .05, .05, .06, .09, .14, .26]))
        add_gift(donor, year, amt, "One-time", ch, region=region if ch == "Missioner relationship" else None, month=month)
        maybe_match(donor, year, amt, month)
    return total


# FY2020 baseline gifts
for d in donor_rows:
    if d["last_gift_year"] == 2020:
        give_year(d, 2020)


def mortality_p(age, year):
    for lo, hi, p in MORTALITY:
        if lo <= age < hi:
            return p * MORTALITY_MULT.get(year, 1.0)
    return 0.2


def retention_p(d, year):
    if d["years_since_gift"] == 0:
        if d["is_sustainer"]:
            p = RETAIN_BASE["sustainer"]
        elif d["first_year_flag"]:
            p = RETAIN_BASE["first_year"]
        else:
            p = RETAIN_BASE[band(d["base_annual_amount"])]
        if not d["is_sustainer"]:
            p += YEAR_SHOCK[year]
    else:
        p = REACTIVATE[1] if d["years_since_gift"] == 1 else REACTIVATE[2]
    if d["missioner_region"]:
        p += 0.14
    if d["referral_type"] in ("Family referral", "Memorial / tribute"):
        p += 0.08
    if d["acquisition_channel"] == "Print magazine" and year >= 2024 and not d["missioner_region"]:
        p -= 0.06  # lost their main touchpoint when print ended
    age = year - d["birth_year"]
    if age >= 85:
        p -= 0.07
    if d["portfolio_officer"] and year >= 2023 and d.get("_contacted"):
        p += 0.12
    return float(np.clip(p, 0.01, 0.97))


def assign_portfolios(year):
    """FY2023 restructure: officers take donors by trailing giving, bequest intent, pledges."""
    g = pd.DataFrame(gift_rows)
    trailing = g[g.fiscal_year.isin([year - 2, year - 1]) & (g.gift_type != "Matching gift")].groupby("donor_id").amount.sum()
    living = {d["donor_id"]: d for d in donor_rows if d["deceased_year"] is None}
    cands = []
    for did, amt in trailing.items():
        if did in living and amt >= 2500:
            cands.append((amt, did))
    cands.sort(reverse=True)
    officers = {"Officer A (Major gifts)": 120, "Officer B (Major gifts)": 120, "Officer C (Mid-level)": 160}
    caps = dict(officers)
    names = list(officers)
    k = 0
    for amt, did in cands:
        # Capacity-limited: ~15% of qualifying donors are skipped (new to file, no ask history).
        if rng.random() < 0.15:
            continue
        name = names[0] if amt >= 10000 and caps[names[0]] > 0 else (names[1] if amt >= 10000 and caps[names[1]] > 0 else names[2])
        if caps[name] <= 0:
            name = next((n for n in names if caps[n] > 0), None)
            if name is None:
                break
        caps[name] -= 1
        d = living[did]
        d["portfolio_officer"], d["assigned_year"] = name, year
        d["portfolio_type"] = "Major gifts" if "Major" in name else "Mid-level"
        k += 1
    # Planned-giving officer: known bequest intentions, age 70+
    pg = [d for d in living.values() if d["bequest_intention"] and d["portfolio_officer"] is None and year - d["birth_year"] >= 70]
    rng.shuffle(pg)
    for d in pg[:140]:
        d["portfolio_officer"], d["assigned_year"], d["portfolio_type"] = "Officer D (Planned giving)", year, "Planned giving"


def make_pledge(d, year, ptype, amount, term, region=None):
    pid = f"P{len(pledge_rows) + 1:05d}"
    pledge_rows.append(dict(pledge_id=pid, donor_id=d["donor_id"], pledge_year=year, pledge_type=ptype,
                            pledge_amount=round(amount, -1), term_years=term, missioner_region=region,
                            on_behalf_of=d.get("_honoree"), _paid=0.0, _due=0.0, _writeoff=False))
    return pledge_rows[-1]


def pay_pledges(year, living_ids):
    for p in pledge_rows:
        if p["_writeoff"] or not (p["pledge_year"] <= year < p["pledge_year"] + p["term_years"]):
            continue
        inst = p["pledge_amount"] / p["term_years"]
        p["_due"] += inst
        donor = donor_lookup[p["donor_id"]]
        alive = p["donor_id"] in living_ids
        pay_p = {"Family pledge": 0.93, "Missioner sponsorship": 0.88, "Major gift pledge": 0.9}[p["pledge_type"]]
        if year == 2022:
            pay_p -= 0.05
        if not alive:
            # estates honor ~half of remaining pledge balances
            if rng.random() < 0.5:
                p["_writeoff"] = True
                continue
        if rng.random() < pay_p:
            amt = inst
            if p["_paid"] < p["_due"] - inst and rng.random() < 0.4:
                amt += inst  # catch-up payment
            amt = min(amt, p["pledge_amount"] - p["_paid"])
            p["_paid"] += amt
            ch = "Missioner relationship" if p["pledge_type"] == "Missioner sponsorship" else "Gift officer"
            add_gift(donor, year, amt, "Pledge payment", ch, region=p["missioner_region"], pledge_id=p["pledge_id"],
                     month=int(rng.integers(3, 13)))
            donor["_pledge_paid_year"] = year


donor_lookup = {d["donor_id"]: d for d in donor_rows}

# Estates already in settlement from FY2019-FY2020 deaths (realized FY2021-FY2022).
for d in rng.choice([d for d in donor_rows if d["bequest_intention"]], 16, replace=False):
    rng.choice([2019, 2020])  # keep the random stream stable
    d["deceased_year"] = 2020  # gave in the FY2020 baseline, died later that year
    pending_bequests.append((d["donor_id"], 2021 if rng.random() < 0.6 else 2022, float(min(rng.lognormal(np.log(24000), 0.85), 400000))))

for year in YEARS:
    living = [d for d in donor_rows if d["deceased_year"] is None]

    # 1) Mortality, bequests and memorial gifts
    for d in living:
        if rng.random() < mortality_p(year - d["birth_year"], year):
            d["deceased_year"] = year
            if d["bequest_intention"] or rng.random() < 0.015:
                size = rng.lognormal(np.log(20000), 0.8) * (1.8 if d["base_annual_amount"] > 1000 else 1.0)
                pending_bequests.append((d["donor_id"], year + int(rng.choice([1, 1, 2])), min(size, 600000)))
            # Memorial / tribute gifts from family and friends
            if d["last_gift_year"] and d["last_gift_year"] >= year - 2 and rng.random() < 0.22:
                for _ in range(int(rng.integers(1, 6))):
                    nd = new_donor(year, "Memorial / tribute", rng.integers(1955, 1996), draw_amount(1, 150, 0.9)[0],
                                   referred_by=d["donor_id"], referral_type="Memorial / tribute", employer_pool="referral")
                    donor_lookup[nd] = donor_rows[-1]

    # Realize bequests due this year (gift recorded on the deceased donor's record)
    for did, due, amt in list(pending_bequests):
        if due == year:
            add_gift(donor_lookup[did], year, round(amt, -2), "Bequest", "Planned giving", month=int(rng.integers(1, 13)))
            pending_bequests.remove((did, due, amt))

    living = [d for d in donor_rows if d["deceased_year"] is None]

    # 2) Intergenerational family referrals: legacy donors introduce children/grandchildren.
    fam_rate = {2021: 0.010, 2022: 0.013, 2023: 0.035, 2024: 0.055, 2025: 0.065}[year]
    for d in living:
        if d["years_since_gift"] <= 1 and year - d["birth_year"] >= 68 and year - d["first_gift_year"] >= 8 \
                and d["referral_type"] is None and rng.random() < fam_rate:
            nd = new_donor(year, "Family referral", rng.integers(1962, 2000), draw_amount(1, 320, 1.0)[0],
                           referred_by=d["donor_id"], referral_type="Family referral", employer_pool="referral")
            nr = donor_rows[-1]
            donor_lookup[nd] = nr
            nr["is_sustainer"] = bool(rng.random() < 0.22)
            if rng.random() < 0.35:
                nr["missioner_region"] = rng.choice(list(REGIONS), p=REGION_WEIGHTS)
                nr["mission_partner_since"] = year

    # 3) Channel acquisition
    n_new = NEW_DONORS[year]
    chans = rng.choice(ACQ_CHANNELS, n_new, p=ACQ_MIX[year])
    for ch in chans:
        if ch == "Print magazine":
            by = rng.normal(1950, 9)
        elif ch == "Direct mail":
            by = rng.normal(1955, 11)
        else:
            by = rng.normal(1972, 13)
        nd = new_donor(year, ch, int(np.clip(by, 1925, 2003)), draw_amount(1, 230 if ch != "Missioner relationship" else 360, 1.1)[0])
        nr = donor_rows[-1]
        donor_lookup[nd] = nr
        if ch == "Missioner relationship":
            nr["missioner_region"] = rng.choice(list(REGIONS), p=REGION_WEIGHTS)
            nr["mission_partner_since"] = year
        if ch == "Web & email":
            nr["is_sustainer"] = bool(rng.random() < (0.10 if year < 2023 else 0.16))

    # 4) Mission Partner program (FY2023+) converts existing active donors.
    if year >= 2023:
        conv = {2023: 0.05, 2024: 0.05, 2025: 0.04}[year]
        for d in donor_rows:
            if d["deceased_year"] is None and d["years_since_gift"] == 0 and not d["missioner_region"] \
                    and d["first_gift_year"] < year and rng.random() < conv:
                d["missioner_region"] = rng.choice(list(REGIONS), p=REGION_WEIGHTS)
                d["mission_partner_since"] = year

    # 5) Portfolio restructure at the start of FY2023
    if year == 2023:
        assign_portfolios(year)

    # 6) Officer contacts (FY2023+)
    for d in donor_rows:
        d["_contacted"] = False
        if d["portfolio_officer"] and d["deceased_year"] is None and year >= 2023:
            p_contact = 0.82 if "Major" in d["portfolio_officer"] else (0.70 if "Mid" in d["portfolio_officer"] else 0.60)
            if rng.random() < p_contact:
                d["_contacted"] = True
                n_c = 1 + rng.poisson(1.5)
                for _ in range(n_c):
                    contact_rows.append(dict(donor_id=d["donor_id"], officer=d["portfolio_officer"],
                                             contact_date=f"{year}-{int(rng.integers(1, 13)):02d}-{int(rng.integers(1, 28)):02d}",
                                             contact_type=rng.choice(["Visit", "Call", "Video call", "Missioner-hosted visit", "Personal note"],
                                                                     p=[0.25, 0.30, 0.15, 0.10, 0.20])))

    # 7) Giving decisions for donors on file before this year
    living_ids = {d["donor_id"] for d in donor_rows if d["deceased_year"] is None}
    for d in donor_rows:
        if d["deceased_year"] is not None:
            continue
        if d["first_gift_year"] == year:
            give_year(d, year)
            d["_gave"] = True
            continue
        d["_gave"] = rng.random() < retention_p(d, year)
        if d["_gave"]:
            give_year(d, year)

    # 8) New pledges
    for d in donor_rows:
        if d["deceased_year"] is not None or not d.get("_gave"):
            continue
        if d["referral_type"] in ("Family referral", "Memorial / tribute") and rng.random() < (0.06 if year < 2023 else 0.11):
            d["_honoree"] = d["referred_by_donor_id"]
            make_pledge(d, year, "Family pledge", rng.choice([1500, 3000, 5000, 7500, 10000, 15000, 25000], p=[.22, .26, .2, .12, .1, .06, .04]),
                        int(rng.choice([2, 3, 5], p=[.3, .5, .2])))
            d["_honoree"] = None
        elif d["missioner_region"] and rng.random() < (0.03 if year < 2023 else 0.07):
            make_pledge(d, year, "Missioner sponsorship", rng.choice([1200, 2400, 3600, 6000, 12000], p=[.35, .3, .18, .12, .05]),
                        int(rng.choice([1, 2, 3], p=[.3, .3, .4])), region=d["missioner_region"])
        elif d["base_annual_amount"] >= 5000 and rng.random() < (0.06 if year < 2023 else 0.15) and d["portfolio_officer"]:
            make_pledge(d, year, "Major gift pledge", round(d["base_annual_amount"] * rng.uniform(2, 4), -2), int(rng.choice([2, 3, 5])))
        elif d["base_annual_amount"] >= 5000 and rng.random() < 0.03:
            make_pledge(d, year, "Major gift pledge", round(d["base_annual_amount"] * rng.uniform(2, 3), -2), 3)

    pay_pledges(year, living_ids)

    # 9) Roll status forward
    for d in donor_rows:
        if d["deceased_year"] is not None and d["deceased_year"] < year:
            continue
        gave = d.get("_gave") or d.get("_pledge_paid_year") == year
        if gave:
            d["last_gift_year"], d["years_since_gift"] = year, 0
            d["first_year_flag"] = d["first_gift_year"] == year
        else:
            d["years_since_gift"] = min(d["years_since_gift"] + 1, 2)
            d["first_year_flag"] = False
        # A small share of loyal donors upgrade to monthly giving each year (digital push FY2023+)
        if gave and not d["is_sustainer"] and rng.random() < (0.01 if year < 2023 else 0.025):
            d["is_sustainer"] = True
        d["_gave"] = False

# ---------------------------------------------------------------------------
# Assemble outputs
# ---------------------------------------------------------------------------

gifts = pd.DataFrame(gift_rows)
donors = pd.DataFrame(donor_rows)


def age_band(by):
    age = 2025 - by
    if age < 40:
        return "Under 40"
    if age < 55:
        return "40-54"
    if age < 70:
        return "55-69"
    if age < 85:
        return "70-84"
    return "85+"


donors["age_band_2025"] = donors.birth_year.map(age_band)
donors["employer_sector"] = donors.employer.map(EMP_SECTOR)
donors["employer_match_ratio"] = donors.employer.map(EMP_RATIO)
missioner_country = {}
for i, d in donors.iterrows():
    if isinstance(d.missioner_region, str):
        missioner_country[d.donor_id] = rng.choice(REGIONS[d.missioner_region])
donors["missioner_country"] = donors.donor_id.map(missioner_country)

donor_cols = ["donor_id", "first_gift_year", "acquisition_channel", "birth_year", "age_band_2025",
              "missioner_region", "missioner_country", "mission_partner_since", "is_sustainer",
              "referred_by_donor_id", "referral_type", "employer", "employer_sector", "employer_match_ratio",
              "bequest_intention", "deceased_year", "portfolio_officer", "portfolio_type", "assigned_year"]
donors_out = donors[donor_cols].copy()
for c in ["mission_partner_since", "deceased_year", "assigned_year", "referred_by_donor_id"]:
    donors_out[c] = donors_out[c].astype("object")
donors_out["mission_partner_since"] = donors.mission_partner_since.map(lambda v: "" if pd.isna(v) or v is None else int(v))
donors_out["deceased_year"] = donors.deceased_year.map(lambda v: "" if pd.isna(v) or v is None else int(v))
donors_out["assigned_year"] = donors.assigned_year.map(lambda v: "" if pd.isna(v) or v is None else int(v))

pledges = pd.DataFrame(pledge_rows)
pledges["amount_paid"] = pledges._paid.round(2)
pledges["amount_due_through_fy2025"] = pledges._due.round(2)


def pledge_status(r):
    if r._writeoff:
        return "Written off"
    if r._paid >= r.pledge_amount - 1:
        return "Fulfilled"
    if r._paid >= r._due - 1:
        return "On schedule"
    return "Behind schedule"


pledges["status"] = pledges.apply(pledge_status, axis=1)
pledges = pledges.drop(columns=[c for c in pledges.columns if c.startswith("_")])

contacts = pd.DataFrame(contact_rows).sort_values(["donor_id", "contact_date"])

# Organization-level revenue so donor revenue reconciles to the ~$5M budget.
donor_rev = gifts[gifts.fiscal_year.isin(YEARS)].groupby("fiscal_year").amount.sum()
other = {
    "Foundation, parish & diocesan grants": {2021: 720000, 2022: 640000, 2023: 610000, 2024: 625000, 2025: 640000},
    "PPP loan forgiveness (pandemic relief)": {2021: 318000, 2022: 0, 2023: 0, 2024: 0, 2025: 0},
    "Investment & other income": {2021: 120000, 2022: -60000, 2023: 150000, 2024: 175000, 2025: 165000},
    "Events (net)": {2021: 0, 2022: 28000, 2023: 52000, 2024: 61000, 2025: 66000},
}
org_rows = []
for y in YEARS:
    gy = gifts[gifts.fiscal_year == y]
    org_rows.append(dict(fiscal_year=y, revenue_line="Individual gifts (incl. recurring & pledge payments)",
                         amount=round(gy[~gy.gift_type.isin(["Bequest", "Matching gift"])].amount.sum(), 2), source="gifts.csv"))
    org_rows.append(dict(fiscal_year=y, revenue_line="Bequests", amount=round(gy[gy.gift_type == "Bequest"].amount.sum(), 2), source="gifts.csv"))
    org_rows.append(dict(fiscal_year=y, revenue_line="Corporate matching gifts", amount=round(gy[gy.gift_type == "Matching gift"].amount.sum(), 2), source="gifts.csv"))
    for line, vals in other.items():
        org_rows.append(dict(fiscal_year=y, revenue_line=line, amount=vals[y], source="org budget (synthetic)"))
org = pd.DataFrame(org_rows)

missioners = []
mid = 1
for region, countries in REGIONS.items():
    peak = max(MISSIONERS_IN_FIELD[y][region] for y in YEARS)
    for k in range(peak):
        row = dict(missioner_id=f"M{mid:02d}", region=region, country=countries[k % len(countries)])
        for y in YEARS:
            row[f"in_field_fy{y}"] = k < MISSIONERS_IN_FIELD[y][region]
        missioners.append(row)
        mid += 1
missioners = pd.DataFrame(missioners)

# Remove old v1 files
for old in ["synthetic_campaign_participation.csv", "synthetic_donor_profiles.csv", "synthetic_membership_history.csv",
            "synthetic_pledge_history.csv", "synthetic_portfolio_assignments.csv"]:
    (OUT / old).unlink(missing_ok=True)

donors_out.to_csv(OUT / "donors.csv", index=False)
gifts.to_csv(OUT / "gifts.csv", index=False)
pledges.to_csv(OUT / "pledges.csv", index=False)
contacts.to_csv(OUT / "officer_contacts.csv", index=False)
org.to_csv(OUT / "org_revenue.csv", index=False)
missioners.to_csv(OUT / "missioners.csv", index=False)

if __name__ == "__main__":
    print(f"donors={len(donors_out):,} gifts={len(gifts):,} pledges={len(pledges):,} contacts={len(contacts):,}")
    print(org.groupby("fiscal_year").amount.sum().round(0))
    print(org.pivot(index="revenue_line", columns="fiscal_year", values="amount").round(0))
