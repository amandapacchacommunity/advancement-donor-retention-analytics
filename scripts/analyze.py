"""
Retention, segmentation, portfolio coverage and matching-gift analysis.

Reads data/raw/*.csv (from generate_synthetic_data.py) and writes:
  * data/processed/*.csv   - analysis tables
  * assets/site-data.js    - the numbers the website charts use (window.SITE_DATA)

Run:  python scripts/analyze.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
PROC.mkdir(parents=True, exist_ok=True)
(ROOT / "assets").mkdir(exist_ok=True)

YEARS = [2021, 2022, 2023, 2024, 2025]

donors = pd.read_csv(RAW / "donors.csv")
gifts = pd.read_csv(RAW / "gifts.csv")
pledges = pd.read_csv(RAW / "pledges.csv")
contacts = pd.read_csv(RAW / "officer_contacts.csv")
org = pd.read_csv(RAW / "org_revenue.csv")
missioners = pd.read_csv(RAW / "missioners.csv")

# Hard credit = gifts from the donor (matches are soft-credited to the employee but are
# corporate money, so they are excluded from donor counts and donor retention).
hard = gifts[gifts.gift_type != "Matching gift"]
# Bequests come from deceased donors; exclude them from retention counts too.
living_hard = hard[hard.gift_type != "Bequest"]
givers = {y: set(living_hard.loc[living_hard.fiscal_year == y, "donor_id"]) for y in [2020] + YEARS}
first_year = donors.set_index("donor_id").first_gift_year
deceased = donors.set_index("donor_id").deceased_year


def alive_in(ids, year):
    return {i for i in ids if pd.isna(deceased.get(i)) or deceased.get(i) > year}


def pct(a, b):
    return round(100 * a / b, 1) if b else None


# ---------------------------------------------------------------------------
# 1. Retention by year
# ---------------------------------------------------------------------------
ret_rows = []
for y in YEARS:
    prev = alive_in(givers[y - 1], y)  # donors who could still give
    retained = prev & givers[y]
    new_prev = {i for i in prev if first_year[i] == y - 1}
    rep_prev = prev - new_prev
    new_now = {i for i in givers[y] if first_year[i] == y}
    reactivated = givers[y] - prev - new_now
    ret_rows.append(dict(
        fiscal_year=y,
        donors=len(givers[y]),
        new_donors=len(new_now),
        retained_donors=len(retained),
        reactivated_donors=len(reactivated),
        lost_donors=len(prev - givers[y]),
        overall_retention=pct(len(retained), len(prev)),
        first_year_retention=pct(len(new_prev & givers[y]), len(new_prev)),
        repeat_retention=pct(len(rep_prev & givers[y]), len(rep_prev)),
        deaths=int((donors.deceased_year == y).sum()),
    ))
retention = pd.DataFrame(ret_rows)

# Dollar retention: FY2025 dollars from FY2024 donors / FY2024 dollars from those donors
amt_by = living_hard.groupby(["fiscal_year", "donor_id"]).amount.sum()
dollar_ret = []
for y in YEARS:
    prev_ids = list(givers[y - 1])
    prev_amt = amt_by.loc[y - 1].reindex(prev_ids).sum()
    now_amt = amt_by.loc[y].reindex(prev_ids).fillna(0).sum()
    dollar_ret.append(round(100 * now_amt / prev_amt, 1))
retention["dollar_retention"] = dollar_ret
retention.to_csv(PROC / "retention_by_year.csv", index=False)

# ---------------------------------------------------------------------------
# 2. Retention FY2024 -> FY2025 by donor attribute
# ---------------------------------------------------------------------------
prev = alive_in(givers[2024], 2025)
d24 = donors[donors.donor_id.isin(prev)].copy()
d24["retained"] = d24.donor_id.isin(givers[2025])
d24["is_partner"] = d24.mission_partner_since.notna()
d24["status_group"] = np.where(d24.first_gift_year == 2024, "First-year", "Repeat")


def ret_by(col, order=None):
    t = d24.groupby(col).retained.agg(["mean", "size"]).reset_index()
    t["retention"] = (t["mean"] * 100).round(1)
    t = t.drop(columns="mean").rename(columns={"size": "donors_fy2024"})
    if order:
        t[col] = pd.Categorical(t[col], order, ordered=True)
        t = t.sort_values(col)
    return t


acq_order = ["Print magazine", "Direct mail", "Parish & events", "Web & email", "Missioner relationship",
             "Memorial / tribute", "Family referral"]
ret_acq = ret_by("acquisition_channel", acq_order)
ret_acq.to_csv(PROC / "retention_by_acquisition_channel.csv", index=False)
ret_partner = d24.groupby(["status_group", "is_partner"]).retained.mean().mul(100).round(1).unstack()
ret_sust = d24.groupby("is_sustainer").retained.mean().mul(100).round(1)

# ---------------------------------------------------------------------------
# 3. Revenue by appeal channel (shift from print to digital & relationships)
# ---------------------------------------------------------------------------
chan_order = ["Print magazine", "Direct mail", "Web & email", "Missioner relationship", "Parish & events",
              "Gift officer", "Planned giving", "Corporate match"]
rev_chan = gifts[gifts.fiscal_year.isin(YEARS)].pivot_table(index="appeal_channel", columns="fiscal_year",
                                                            values="amount", aggfunc="sum").reindex(chan_order).fillna(0)
rev_chan.to_csv(PROC / "revenue_by_appeal_channel.csv")
new_by_acq = donors[donors.first_gift_year.isin(YEARS)].pivot_table(index="acquisition_channel", columns="first_gift_year",
                                                                    values="donor_id", aggfunc="count").reindex(acq_order).fillna(0)
new_by_acq.to_csv(PROC / "new_donors_by_acquisition_channel.csv")

# ---------------------------------------------------------------------------
# 4. Mission Partners by region (FY2025)
# ---------------------------------------------------------------------------
g25 = hard[hard.fiscal_year == 2025]
partners = donors[donors.mission_partner_since.notna()]
p25 = partners[partners.donor_id.isin(givers[2025])]
reg = p25.groupby("missioner_region").donor_id.count().rename("active_partners").to_frame()
reg["revenue_fy2025"] = g25[g25.donor_id.isin(p25.donor_id)].merge(donors[["donor_id", "missioner_region"]], on="donor_id") \
    .groupby("missioner_region_y").amount.sum()
reg = reg.reindex(["Africa", "South America", "Asia", "North America"]).fillna(0)
reg.to_csv(PROC / "mission_partners_by_region.csv")
partner_share_rev = g25[g25.donor_id.isin(p25.donor_id) & (g25.gift_type != "Bequest")].amount.sum() / \
    g25[g25.gift_type != "Bequest"].amount.sum()

# ---------------------------------------------------------------------------
# 5. Intergenerational referrals, memorials, family pledges, bequests
# ---------------------------------------------------------------------------
refd = donors[donors.referral_type.notna()]
ref_rows = []
for y in YEARS:
    gy = hard[hard.fiscal_year == y]
    ref_rows.append(dict(
        fiscal_year=y,
        new_family_referrals=int(((refd.referral_type == "Family referral") & (refd.first_gift_year == y)).sum()),
        new_memorial_donors=int(((refd.referral_type == "Memorial / tribute") & (refd.first_gift_year == y)).sum()),
        referral_donor_revenue=round(gy[gy.donor_id.isin(refd.donor_id)].amount.sum()),
        family_pledges_made=int(((pledges.pledge_type == "Family pledge") & (pledges.pledge_year == y)).sum()),
        family_pledge_value=round(pledges[(pledges.pledge_type == "Family pledge") & (pledges.pledge_year == y)].pledge_amount.sum()),
        bequests_received=int(((gifts.gift_type == "Bequest") & (gifts.fiscal_year == y)).sum()),
        bequest_revenue=round(gifts[(gifts.gift_type == "Bequest") & (gifts.fiscal_year == y)].amount.sum()),
    ))
referrals = pd.DataFrame(ref_rows)
referrals.to_csv(PROC / "intergenerational_referrals.csv", index=False)
# Do referral donors' "parents" stay longer? Share of referrers still giving or with bequest
referrer_ids = set(refd.referred_by_donor_id.dropna())

# ---------------------------------------------------------------------------
# 6. Matching gifts: realized vs. potential, and where employers come from
# ---------------------------------------------------------------------------
emp = donors[["donor_id", "employer", "employer_match_ratio", "referral_type", "acquisition_channel"]]
gg = hard[hard.fiscal_year.isin(YEARS) & (hard.gift_type != "Bequest")].merge(emp, on="donor_id")
elig = gg[(gg.employer_match_ratio > 0) & (gg.amount >= 25)].copy()
elig["potential_match"] = np.minimum(elig.amount * elig.employer_match_ratio, 10000)
match_rows = []
for y in YEARS:
    pot = elig[elig.fiscal_year == y].potential_match.sum()
    real = gifts[(gifts.gift_type == "Matching gift") & (gifts.fiscal_year == y)].amount.sum()
    match_rows.append(dict(fiscal_year=y, matching_revenue=round(real), potential_match=round(pot),
                           capture_rate=pct(real, pot),
                           eligible_donors=int(elig[elig.fiscal_year == y].donor_id.nunique())))
matching = pd.DataFrame(match_rows)
matching.to_csv(PROC / "matching_gifts_by_year.csv", index=False)

active25 = donors[donors.donor_id.isin(givers[2025])].copy()
active25["source_group"] = np.where(active25.referral_type.notna(), "Family & memorial referrals",
                                    np.where(active25.acquisition_channel.isin(["Print magazine", "Direct mail"]),
                                             "Print & mail donors", "Digital, missioner & parish donors"))
emp_mix = active25.groupby("source_group").apply(
    lambda t: pd.Series(dict(active_donors=len(t), employed_share=pct(t.employer.notna().sum(), len(t)),
                             match_eligible_share=pct((t.employer_match_ratio > 0).sum(), len(t)))),
    include_groups=False).reset_index()
emp_mix.to_csv(PROC / "matching_eligibility_by_source.csv", index=False)
top_emp = gifts[gifts.gift_type == "Matching gift"].groupby("matching_employer").amount.sum().sort_values(ascending=False)
top_emp.to_csv(PROC / "matching_revenue_by_employer.csv")
unclaimed_2025 = matching.set_index("fiscal_year").loc[2025]
unclaimed_2025 = unclaimed_2025.potential_match - unclaimed_2025.matching_revenue

# ---------------------------------------------------------------------------
# 7. Segmentation (FY2025 donors) and LYBUNT / SYBUNT
# ---------------------------------------------------------------------------
tot25 = living_hard[living_hard.fiscal_year == 2025].groupby("donor_id").amount.sum()
seg = donors.set_index("donor_id").loc[tot25.index].copy()
seg["fy2025_giving"] = tot25


def segment(r):
    if r.fy2025_giving >= 10000:
        return "Major ($10K+)"
    if r.fy2025_giving >= 1000:
        return "Mid-level ($1K-$9.9K)"
    if r.is_sustainer:
        return "Monthly sustainer"
    if r.first_gift_year == 2025:
        return "New in FY2025"
    if pd.notna(r.mission_partner_since):
        return "Mission Partner"
    return "Core annual (<$1K)"


seg["segment"] = seg.apply(segment, axis=1)
seg_order = ["Major ($10K+)", "Mid-level ($1K-$9.9K)", "Monthly sustainer", "Mission Partner", "Core annual (<$1K)", "New in FY2025"]
segments = seg.groupby("segment").agg(donors=("fy2025_giving", "size"), revenue=("fy2025_giving", "sum"),
                                      median_gift=("fy2025_giving", "median")).reindex(seg_order)
segments["donor_share"] = (100 * segments.donors / segments.donors.sum()).round(1)
segments["revenue_share"] = (100 * segments.revenue / segments.revenue.sum()).round(1)
# next-year retention for the same segments one year earlier (FY2024 -> FY2025)
tot24 = living_hard[living_hard.fiscal_year == 2024].groupby("donor_id").amount.sum()
s24 = donors.set_index("donor_id").loc[tot24.index].copy()
s24["fy2025_giving"] = tot24  # reuse segment() thresholds on FY2024 totals
s24["first_gift_year"] = s24.first_gift_year.replace(2024, 2025)  # "new" = new that year
s24["segment"] = s24.apply(segment, axis=1)
s24 = s24[s24.index.isin(alive_in(set(s24.index), 2025))]
segments["retention_next_year"] = s24.groupby("segment").apply(lambda t: pct(t.index.isin(givers[2025]).sum(), len(t)),
                                                                include_groups=False).reindex(seg_order)
segments.to_csv(PROC / "segments_fy2025.csv")

alive25 = alive_in(set(donors.donor_id), 2025)
lybunt = (givers[2024] - givers[2025]) & alive25
sybunt = (set().union(*[givers[y] for y in [2020, 2021, 2022, 2023]]) - givers[2024] - givers[2025]) & alive25
lybunt_value = amt_by.loc[2024].reindex(list(lybunt)).sum()

# ---------------------------------------------------------------------------
# 8. Portfolio coverage (FY2025)
# ---------------------------------------------------------------------------
trail = living_hard[living_hard.fiscal_year.isin([2024, 2025])].groupby("donor_id").amount.sum()
qual = set(trail[trail >= 2500].index) & alive25
assigned = set(donors[donors.portfolio_officer.notna()].donor_id) & alive25
contacted25 = set(contacts[contacts.contact_date.str.startswith("2025")].donor_id)
cov = dict(
    qualifying_donors=len(qual),
    qualifying_assigned=len(qual & assigned),
    coverage_rate=pct(len(qual & assigned), len(qual)),
    assigned_total=len(assigned),
    assigned_contacted_fy2025=len(assigned & contacted25),
    contact_rate=pct(len(assigned & contacted25), len(assigned)),
    unassigned_qualifying_revenue=round(trail.reindex(list(qual - assigned)).sum()),
)
officer = donors[donors.donor_id.isin(assigned)].groupby("portfolio_officer").donor_id.count().rename("portfolio_size").to_frame()
officer["contacted_fy2025"] = donors[donors.donor_id.isin(assigned & contacted25)].groupby("portfolio_officer").donor_id.count()
officer["contact_rate"] = (100 * officer.contacted_fy2025 / officer.portfolio_size).round(1)
officer["fy2025_revenue"] = hard[(hard.fiscal_year == 2025)].merge(donors[["donor_id", "portfolio_officer"]], on="donor_id") \
    .groupby("portfolio_officer").amount.sum().round()
officer.to_csv(PROC / "portfolio_by_officer.csv")
# Retention FY2024->FY2025 among $1K+ FY2024 donors: assigned & contacted vs unassigned
mid24 = set(tot24[tot24 >= 1000].index) & alive25
grp = {
    "Assigned & contacted": mid24 & assigned & contacted25,
    "Assigned, not contacted": (mid24 & assigned) - contacted25,
    "Unassigned": mid24 - assigned,
}
cov_ret = {k: pct(len(v & givers[2025]), len(v)) for k, v in grp.items()}
cov_n = {k: len(v) for k, v in grp.items()}

# ---------------------------------------------------------------------------
# 9. Pledges
# ---------------------------------------------------------------------------
pl = pledges.groupby("pledge_type").agg(pledges=("pledge_id", "count"), committed=("pledge_amount", "sum"),
                                        paid=("amount_paid", "sum"), due=("amount_due_through_fy2025", "sum"))
pl.loc["All pledges"] = pl.sum()
pl["fulfillment_vs_due"] = (100 * pl.paid / pl.due).round(1)
pl["outstanding_balance"] = pl.committed - pl.paid
pl.to_csv(PROC / "pledge_fulfillment.csv")
pledge_status = pledges.status.value_counts().reindex(["Fulfilled", "On schedule", "Behind schedule", "Written off"]).fillna(0)

# ---------------------------------------------------------------------------
# 10. Revenue lines (reconciles to the ~$5M budget)
# ---------------------------------------------------------------------------
rev = org.pivot(index="revenue_line", columns="fiscal_year", values="amount")
rev_order = ["Individual gifts (incl. recurring & pledge payments)", "Bequests", "Corporate matching gifts",
             "Foundation, parish & diocesan grants", "PPP loan forgiveness (pandemic relief)",
             "Investment & other income", "Events (net)"]
rev = rev.reindex(rev_order)
rev.to_csv(PROC / "org_revenue_by_line.csv")
total_rev = rev.sum()

# Age of base
age_mix = {y: None for y in YEARS}
for y in [2021, 2025]:
    ids = givers[y]
    ages = y - donors.set_index("donor_id").loc[list(ids)].birth_year
    age_mix[y] = dict(median_age=int(ages.median()), share_70_plus=pct((ages >= 70).sum(), len(ages)),
                      share_under_55=pct((ages < 55).sum(), len(ages)))

digital_share = {y: pct(rev_chan.loc[["Web & email", "Missioner relationship"], y].sum(),
                        rev_chan.loc[["Print magazine", "Direct mail", "Web & email", "Missioner relationship", "Parish & events"], y].sum())
                 for y in YEARS}
print_share = {y: pct(rev_chan.loc[["Print magazine", "Direct mail"], y].sum(),
                      rev_chan.loc[["Print magazine", "Direct mail", "Web & email", "Missioner relationship", "Parish & events"], y].sum())
               for y in YEARS}

# ---------------------------------------------------------------------------
# 11. Cohort retention: share of each acquisition-year cohort giving N years later
# ---------------------------------------------------------------------------
cohort_rows = []
for c in [2020] + YEARS:
    ids = {i for i in givers[c] if first_year[i] == c}
    row = dict(cohort=c, size=len(ids))
    for k in range(1, 6):
        y = c + k
        row[f"year_{k}"] = pct(len(ids & givers[y]), len(ids)) if y <= 2025 else None
    cohort_rows.append(row)
cohorts = pd.DataFrame(cohort_rows)
cohorts.to_csv(PROC / "cohort_retention.csv", index=False)

# ---------------------------------------------------------------------------
# 12. Donors gained vs. lost each year (lost = lapsed while living + died)
# ---------------------------------------------------------------------------
flow_rows = []
for y in YEARS:
    prev_all = givers[y - 1]
    died = {i for i in prev_all if deceased.get(i) == y}
    living_prev = prev_all - died
    new_now = {i for i in givers[y] if first_year[i] == y}
    flow_rows.append(dict(fiscal_year=y, new=len(new_now), reactivated=len(givers[y] - prev_all - new_now),
                          lapsed=-len(living_prev - givers[y]), died=-len(died),
                          net_change=len(givers[y]) - len(prev_all)))
flows = pd.DataFrame(flow_rows)
flows.to_csv(PROC / "donor_flows.csv", index=False)

# ---------------------------------------------------------------------------
# 13. Age shift of the active donor base
# ---------------------------------------------------------------------------
age_bands = ["Under 40", "40-54", "55-69", "70-84", "85+"]


def band_of(a):
    return "Under 40" if a < 40 else "40-54" if a < 55 else "55-69" if a < 70 else "70-84" if a < 85 else "85+"


age_shift = {}
for y in [2021, 2025]:
    ages = (y - donors.set_index("donor_id").loc[list(givers[y])].birth_year).map(band_of)
    age_shift[y] = [pct((ages == b).sum(), len(ages)) for b in age_bands]
pd.DataFrame(age_shift, index=age_bands).to_csv(PROC / "age_shift.csv")

# ---------------------------------------------------------------------------
# 14. Revenue bridge FY2021 -> FY2025
# ---------------------------------------------------------------------------
bridge_groups = {
    "Individual gifts": ["Individual gifts (incl. recurring & pledge payments)"],
    "Bequests": ["Bequests"],
    "Matching gifts": ["Corporate matching gifts"],
    "Grants": ["Foundation, parish & diocesan grants"],
    "PPP relief": ["PPP loan forgiveness (pandemic relief)"],
    "Investments & events": ["Investment & other income", "Events (net)"],
}
bridge = [dict(label="FY2021 revenue", value=round(total_rev[2021]), kind="total")]
for name, lines in bridge_groups.items():
    bridge.append(dict(label=name, value=round(rev.loc[lines, 2025].sum() - rev.loc[lines, 2021].sum()), kind="delta"))
bridge.append(dict(label="FY2025 revenue", value=round(total_rev[2025]), kind="total"))
pd.DataFrame(bridge).to_csv(PROC / "revenue_bridge_2021_2025.csv", index=False)

# ---------------------------------------------------------------------------
# 15. Money at stake (uncaptured or at-risk revenue, FY2025)
# ---------------------------------------------------------------------------
live_pl = pledges[pledges.status != "Written off"]
overdue = float((live_pl.amount_due_through_fy2025 - live_pl.amount_paid).clip(lower=0).sum())
stake = [
    dict(label="Top donors with no gift officer", value=round(cov["unassigned_qualifying_revenue"] / 2),
         note=f"Average yearly giving from {len(qual - assigned):,} donors giving $2.5K+ who are not in a portfolio. At risk; not new money."),
    dict(label="Lapsed last-year donors (LYBUNT)", value=round(lybunt_value),
         note=f"What {len(lybunt):,} living FY2024 donors gave before skipping FY2025."),
    dict(label="Unclaimed matching gifts", value=round(unclaimed_2025),
         note="Eligible FY2025 matches that employers would have paid but no one requested."),
    dict(label="Overdue pledge payments", value=round(overdue),
         note="Pledge installments due by the end of FY2025 but not yet paid."),
]
pd.DataFrame(stake).to_csv(PROC / "money_at_stake_fy2025.csv", index=False)

pl_risk = []
for t in ["Family pledge", "Missioner sponsorship", "Major gift pledge"]:
    s = live_pl[live_pl.pledge_type == t]
    paid_ = s.amount_paid.sum()
    due_ = s.amount_due_through_fy2025.sum()
    pl_risk.append(dict(type=t, paid=round(paid_), overdue=round(max(due_ - paid_, 0)),
                        not_yet_due=round(s.pledge_amount.sum() - due_)))

# ---------------------------------------------------------------------------
# Site data
# ---------------------------------------------------------------------------
r25 = retention.set_index("fiscal_year").loc[2025]
m25 = matching.set_index("fiscal_year")
site = dict(
    years=YEARS,
    missioners_in_field={r: [int(missioners[missioners.region == r][f"in_field_fy{y}"].sum()) for y in YEARS]
                         for r in ["Africa", "South America", "Asia", "North America"]},
    kpis=dict(
        total_revenue_2025=round(total_rev[2025]),
        total_revenue_2021=round(total_rev[2021]),
        donors_2025=int(r25.donors),
        donors_2021=int(retention.set_index("fiscal_year").loc[2021].donors),
        donors_2020=len(givers[2020]),
        retention_2025=r25.overall_retention,
        first_year_retention_2025=r25.first_year_retention,
        repeat_retention_2025=r25.repeat_retention,
        dollar_retention_2025=r25.dollar_retention,
        partner_retention=float(d24[d24.is_partner].retained.mean().round(3) * 100),
        nonpartner_retention=float(d24[~d24.is_partner].retained.mean().round(3) * 100),
        partner_share_rev=round(100 * partner_share_rev, 1),
        sustainer_retention=float(ret_sust.get(True)),
        matching_2025=int(m25.loc[2025].matching_revenue),
        matching_2022=int(m25.loc[2022].matching_revenue),
        match_capture_2025=float(m25.loc[2025].capture_rate),
        match_capture_2022=float(m25.loc[2022].capture_rate),
        match_unclaimed_2025=round(unclaimed_2025),
        pledge_fulfillment=float(pl.loc["All pledges", "fulfillment_vs_due"]),
        pledge_committed=round(pl.loc["All pledges", "committed"]),
        pledge_paid=round(pl.loc["All pledges", "paid"]),
        pledge_outstanding=round(pl.loc["All pledges", "outstanding_balance"]),
        pledges_behind=int(pledge_status["Behind schedule"]),
        pledges_count=int(len(pledges)),
        bequests_total=round(rev.loc["Bequests"].sum()),
        bequests_count=int((gifts.gift_type == "Bequest").sum()),
        lybunt=len(lybunt), lybunt_value=round(lybunt_value), sybunt=len(sybunt),
        coverage=cov, coverage_retention=cov_ret, coverage_n=cov_n,
        age_mix=age_mix, digital_share=digital_share, print_share=print_share,
        referral_donors_total=int(refd.first_gift_year.isin(YEARS).sum()),
        family_referrals_total=int(((refd.referral_type == "Family referral") & refd.first_gift_year.isin(YEARS)).sum()),
        memorial_donors_total=int(((refd.referral_type == "Memorial / tribute") & refd.first_gift_year.isin(YEARS)).sum()),
        deaths_total=int(donors.deceased_year.isin(YEARS).sum()),
        deaths_2021=int((donors.deceased_year == 2021).sum()),
        deaths_2023=int((donors.deceased_year == 2023).sum()),
        family_pledge_value_total=round(pledges[pledges.pledge_type == "Family pledge"].pledge_amount.sum()),
        partner_first_year_ret=float(ret_partner.loc["First-year", True]),
        nonpartner_first_year_ret=float(ret_partner.loc["First-year", False]),
    ),
    revenue_lines={k: [round(v) for v in rev.loc[k, YEARS]] for k in rev_order},
    revenue_total=[round(total_rev[y]) for y in YEARS],
    retention={c: retention[c].tolist() for c in retention.columns},
    revenue_by_channel={k: [round(v) for v in rev_chan.loc[k, YEARS]] for k in chan_order},
    new_by_acquisition={k: [int(v) for v in new_by_acq.loc[k, YEARS]] for k in acq_order},
    retention_by_acquisition=dict(labels=[str(x) for x in ret_acq.acquisition_channel], retention=ret_acq.retention.tolist(),
                                  donors=ret_acq.donors_fy2024.tolist()),
    partner_regions=dict(labels=reg.index.tolist(), donors=[int(x) for x in reg.active_partners], revenue=[round(x) for x in reg.revenue_fy2025]),
    referrals={c: referrals[c].tolist() for c in referrals.columns},
    matching={c: matching[c].tolist() for c in matching.columns},
    matching_eligibility=emp_mix.to_dict(orient="list"),
    top_match_employers=dict(labels=top_emp.head(6).index.tolist(), revenue=[round(x) for x in top_emp.head(6)]),
    segments=dict(labels=seg_order, donors=[int(x) for x in segments.donors], revenue=[round(x) for x in segments.revenue],
                  donor_share=segments.donor_share.tolist(), revenue_share=segments.revenue_share.tolist(),
                  median_gift=[round(x) for x in segments.median_gift], retention=segments.retention_next_year.tolist()),
    officers=dict(labels=officer.index.tolist(), size=[int(x) for x in officer.portfolio_size],
                  contact_rate=officer.contact_rate.tolist(), revenue=[round(x) for x in officer.fy2025_revenue.fillna(0)]),
    pledges=dict(types=pl.index.tolist(), count=[int(x) for x in pl.pledges], committed=[round(x) for x in pl.committed], paid=[round(x) for x in pl.paid],
                 fulfillment=pl.fulfillment_vs_due.tolist(), outstanding=[round(x) for x in pl.outstanding_balance],
                 status_labels=pledge_status.index.tolist(), status_counts=[int(x) for x in pledge_status]),
    cohorts=dict(cohort=cohorts.cohort.tolist(), size=cohorts["size"].tolist(),
                 years=[[cohorts.loc[i, f"year_{k}"] for k in range(1, 6)] for i in cohorts.index]),
    flows={c: flows[c].tolist() for c in flows.columns},
    age_shift=dict(bands=age_bands, fy2021=age_shift[2021], fy2025=age_shift[2025]),
    bridge=bridge,
    stake=stake,
    pledge_risk=pl_risk,
)


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if np.isnan(o) else round(float(o), 1)
    return o


(ROOT / "assets" / "site-data.js").write_text(
    "// Generated by scripts/analyze.py - do not edit by hand.\nwindow.SITE_DATA = " + json.dumps(clean(site), indent=1) + ";\n")

if __name__ == "__main__":
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print(retention.to_string(index=False))
    print(rev.round(-3).to_string())
    print("TOTAL", total_rev.round(-3).to_dict())
    print(rev_chan.round(-3).to_string())
    print(ret_acq.to_string(index=False))
    print(ret_partner, ret_sust)
    print(reg)
    print(referrals.to_string(index=False))
    print(matching.to_string(index=False))
    print(emp_mix.to_string(index=False))
    print(segments.round(1).to_string())
    print("LYBUNT", len(lybunt), round(lybunt_value), "SYBUNT", len(sybunt))
    print(cov, cov_ret, cov_n)
    print(officer)
    print(pl.round(1).to_string())
    print(pledge_status.to_dict())
    print(age_mix, digital_share, print_share)
