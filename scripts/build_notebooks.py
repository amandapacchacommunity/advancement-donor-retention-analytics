"""Writes the two project notebooks (kept as plain Python here so they are easy to review)."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "amandapacchacommunity/advancement-donor-retention-analytics"


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": src.strip("\n").splitlines(keepends=True)}


def badge(nb):
    return md(f'<a href="https://colab.research.google.com/github/{REPO}/blob/main/notebooks/{nb}" target="_parent">'
              '<img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>')


SETUP = f'''
# Works locally (from the notebooks/ folder) and in Colab (clones the repo first).
import os, sys, subprocess
if not os.path.exists("data/raw") and not os.path.exists("../data/raw"):
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/{REPO}.git"], check=True)
    os.chdir("advancement-donor-retention-analytics")
elif os.path.exists("../data/raw"):
    os.chdir("..")
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
pd.set_option("display.max_columns", 30)
plt.rcParams.update({{"figure.figsize": (9, 4.5), "axes.spines.top": False, "axes.spines.right": False}})
RAW = "data/raw/"
'''

nb1 = [
    badge("01_data_validation_and_preparation.ipynb"),
    md("""
# 01 · Data validation and preparation

**Scenario.** This notebook uses synthetic data for a fictional, unnamed human rights education nonprofit with about $5M in annual revenue.
Its field educators run human rights awareness workshops in Africa, South America, Asia and North America. From FY2021 to FY2025 it moved from print-magazine fundraising
to web and email appeals, donor relationships with individual field educators, and family referrals across generations.

**Why synthetic?** Using synthetic data keeps every donor's information private. The data comes from `scripts/generate_synthetic_data.py`
(random seed 2025), and each assumption in that script is documented on the project site.

This notebook loads the six tables, checks their structure and key relationships, and confirms that revenue adds up to the organization's budget.
"""),
    code(SETUP),
    code('''
donors = pd.read_csv(RAW + "donors.csv")
gifts = pd.read_csv(RAW + "gifts.csv", parse_dates=["gift_date"])
pledges = pd.read_csv(RAW + "pledges.csv")
contacts = pd.read_csv(RAW + "officer_contacts.csv")
org = pd.read_csv(RAW + "org_revenue.csv")
educators = pd.read_csv(RAW + "educators.csv")
for name, df in [("donors", donors), ("gifts", gifts), ("pledges", pledges), ("contacts", contacts),
                 ("org_revenue", org), ("educators", educators)]:
    print(f"{name:12s} {df.shape[0]:>7,} rows  {df.shape[1]:>3} columns")
'''),
    md("## Structure and keys"),
    code('''
checks = {
    "donor_id unique": donors.donor_id.is_unique,
    "gift_id unique": gifts.gift_id.is_unique,
    "pledge_id unique": pledges.pledge_id.is_unique,
    "every gift has a known donor": gifts.donor_id.isin(donors.donor_id).all(),
    "every pledge has a known donor": pledges.donor_id.isin(donors.donor_id).all(),
    "every contact has a known donor": contacts.donor_id.isin(donors.donor_id).all(),
    "referrers exist in donor file": donors.referred_by_donor_id.dropna().isin(donors.donor_id).all(),
    "pledge payments link to pledges": gifts.pledge_id.dropna().isin(pledges.pledge_id).all(),
    "no negative or zero gifts": (gifts.amount > 0).all(),
    "gift fiscal_year matches gift_date": (gifts.gift_date.dt.year == gifts.fiscal_year).all(),
    "pledge paid never exceeds commitment": (pledges.amount_paid <= pledges.pledge_amount + 1).all(),
    # estates may settle bequests and finish pledge payments after death; nothing else should appear
    "no gifts after death (except estate bequests/pledges)": not gifts.merge(donors[["donor_id", "deceased_year"]], on="donor_id")
        .query("deceased_year.notna() and fiscal_year > deceased_year and gift_type not in ['Bequest', 'Pledge payment']").shape[0],
}
pd.Series(checks, name="passed").to_frame()
'''),
    code('''
# Missing values: blanks are expected for optional attributes (e.g., employer, educator_region)
donors.isna().mean().mul(100).round(1).sort_values(ascending=False).to_frame("% blank")
'''),
    md("## Sample records"),
    code("display(donors.sample(5, random_state=1))\ndisplay(gifts.sample(5, random_state=1))\ndisplay(pledges.head())"),
    md("## Reconciliation: does revenue add up to the ~$5M budget?\nRows sourced from `gifts.csv` should match the gift table exactly; the other lines are organization-level budget lines."),
    code('''
from_gifts = gifts[gifts.fiscal_year.between(2021, 2025)].groupby("fiscal_year").amount.sum()
from_org = org[org.source == "gifts.csv"].groupby("fiscal_year").amount.sum()
assert np.allclose(from_gifts.values, from_org.values, atol=1), "gift revenue does not reconcile"
table = org.pivot(index="revenue_line", columns="fiscal_year", values="amount")
table.loc["TOTAL"] = table.sum()
(table / 1000).round(0).astype(int).style.format("${:,}K")
'''),
    md("## Distribution checks"),
    code('''
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
annual = gifts[(gifts.gift_type != "Bequest") & (gifts.gift_type != "Matching gift")].groupby(["fiscal_year", "donor_id"]).amount.sum()
ax[0].hist(np.log10(annual), bins=40, color="#1d4ed8")
ax[0].set(title="Annual giving per donor (log10 $)", xlabel="log10(amount)")
gifts.gift_date.dt.month.value_counts().sort_index().plot.bar(ax=ax[1], color="#0ea5e9")
ax[1].set(title="Gifts by month (year-end concentration)", xlabel="Month")
plt.tight_layout(); plt.show()
'''),
]

nb2 = [
    badge("02_retention_segmentation_portfolio.ipynb"),
    md("""
# 02 · Retention, segmentation, portfolio coverage and matching gifts

This notebook runs `scripts/analyze.py`, which writes every table to `data/processed/` and the website data to `assets/site-data.js`.
It then charts the main results. Fiscal years are FY2021–FY2025, and FY2020 is used only as the baseline for retention.
"""),
    code(SETUP),
    code('subprocess.run([sys.executable, "scripts/analyze.py"], check=True, stdout=subprocess.DEVNULL)\nP = "data/processed/"'),
    md("## 1. Retention by year\nRetention counts only living donors and leaves out bequests and corporate matches."),
    code('''
ret = pd.read_csv(P + "retention_by_year.csv").set_index("fiscal_year")
display(ret)
ret[["overall_retention", "first_year_retention", "repeat_retention", "dollar_retention"]].plot(marker="o")
plt.title("Donor retention (%)"); plt.ylim(0, 100); plt.show()
'''),
    md("## 2. Retention by acquisition channel (FY2024 → FY2025)"),
    code('''
acq = pd.read_csv(P + "retention_by_acquisition_channel.csv")
ax = acq.plot.barh(x="acquisition_channel", y="retention", legend=False, color="#1d4ed8")
ax.set(xlabel="Retention %", ylabel="", xlim=(0, 100), title="Family referrals retain best; print-era donors are aging out")
plt.show(); acq
'''),
    md("## 3. From print to relationships: revenue by appeal channel"),
    code('''
ch = pd.read_csv(P + "revenue_by_appeal_channel.csv", index_col=0)
(ch.T / 1e6).plot.bar(stacked=True, figsize=(10, 5))
plt.ylabel("$M"); plt.title("Revenue by appeal channel"); plt.legend(bbox_to_anchor=(1, 1)); plt.show()
(ch / 1000).round(0)
'''),
    md("## 4. Educator Partners by region and intergenerational referrals"),
    code('''
display(pd.read_csv(P + "educator_partners_by_region.csv"))
ref = pd.read_csv(P + "intergenerational_referrals.csv").set_index("fiscal_year")
ref
'''),
    md("## 5. Matching gifts: received vs. available"),
    code('''
m = pd.read_csv(P + "matching_gifts_by_year.csv").set_index("fiscal_year")
(m[["potential_match", "matching_revenue"]] / 1000).plot.bar()
plt.ylabel("$K"); plt.title("Matching gifts: available vs. received"); plt.show()
display(m)
pd.read_csv(P + "matching_eligibility_by_source.csv")
'''),
    md("## 6. Segmentation, LYBUNT and SYBUNT"),
    code('pd.read_csv(P + "segments_fy2025.csv")'),
    md("## 7. Portfolio coverage"),
    code('pd.read_csv(P + "portfolio_by_officer.csv")'),
    md("## 8. Pledge fulfillment (paid ÷ due to date)"),
    code('pd.read_csv(P + "pledge_fulfillment.csv")'),
    md("""
## Findings

1. **Relationships retain donors better than publications.** Educator Partners kept giving at about 73%, compared with about 61% for other donors.
2. **Family referrals are now the best source of new donors.** About 85% of them gave again, and they are making family pledges on behalf of parents and grandparents.
3. **Matching gifts are under-claimed.** In FY2025 about $427K in available matches went unclaimed. Referral donors, who are still working, account for most of the eligible money.
4. **Many top donors have no gift officer.** Only about 39% of donors giving $2.5K+ are in a portfolio. Donors who were contacted retained about 14 points better.
5. **First-year retention, now 40%, is the number to watch.** Moving new donors into monthly giving or an Educator Partner connection is the main way to raise it.

*All effects are assumptions built into the synthetic data. The notebook shows how to detect and size them; it does not show that they exist in real data.*
"""),
]


def write(name, cells):
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    (ROOT / "notebooks" / name).write_text(json.dumps(nb, indent=1))


write("01_data_validation_and_preparation.ipynb", nb1)
write("02_retention_segmentation_portfolio.ipynb", nb2)
print("notebooks written")
