# Advancement Portfolio and Donor Retention Analysis (FY2021–FY2025)

<a href="https://amandapacchacommunity.github.io/resume2026/portfolio.html"><img src="assets/amanda-paccha-mark.svg" alt="Amanda Paccha logo" width="24" height="24" align="absmiddle"></a> by [Amanda Paccha](https://amandapacchacommunity.github.io/resume2026/portfolio.html). See more of my work in the [portfolio](https://amandapacchacommunity.github.io/resume2026/portfolio.html).

**Live site:** https://amandapacchacommunity.github.io/advancement-donor-retention-analytics/

This is a synthetic case study of a fictional, unnamed human rights education nonprofit with about $5M in annual revenue. Its field educators run human rights awareness workshops in Africa, South America, Asia and North America. After the pandemic, the organization stopped fundraising mainly through a **print magazine** and moved to:

- **web and email appeals and field-story campaigns**
- **direct donor relationships with field educators** through an Educator Partner program
- **intergenerational family referrals**: bequests, memorial and tribute gifts, and family pledges made on behalf of a parent or grandparent
- **corporate matching gifts**, found by recording the employers of the younger donors who came in through family referrals

## What the analysis covers

| Area | Question answered |
|---|---|
| Pandemic context | How suspended field programs, cancelled events, excess mortality, paper and postage costs and PPP relief affected revenue |
| Retention | Overall, first-year, repeat and dollar retention by year, and retention by acquisition channel, Educator Partner status and sustainer status |
| Print → digital | Revenue by appeal channel and new donors by acquisition channel |
| Relationships | Educator Partners by region, family and memorial referrals, family pledges and bequests |
| Matching gifts | Matches received vs. available, capture rate, and eligibility by donor source |
| Segmentation | Major, mid-level, sustainer, Educator Partner, core and new segments; LYBUNT and SYBUNT counts |
| Portfolio coverage | Share of $2.5K+ donors assigned to a gift officer, contact rates, and retention by coverage |
| Pledges | Fulfillment measured as amount paid ÷ amount due to date, by pledge type and status |

The site ends with **findings and recommendations**, and the **Methods** section lists every modeling assumption.

## Headline results (synthetic)

- Revenue fell to **$3.67M in FY2022** and recovered to **$5.13M in FY2025**.
- Donor retention fell to **53.6%** in FY2022 and recovered to **63.1%**. First-year donor retention rose from **26.9% to 40.1%**.
- Educator Partners retained at **72.5%**, compared with **60.6%** for other donors. Family-referred donors retained at **85%**.
- Matching gifts grew from **$13K to $214K**, but **$427K** in eligible FY2025 matches went unclaimed.
- Only **39%** of donors giving $2.5K+ are assigned to a gift officer. Those who are not assigned gave **$1.79M** over FY2024–FY2025.

## Repository layout

```
index.html                      GitHub Pages site
assets/site-data.js             numbers for the site's charts (generated, do not edit)
assets/site.js                  draws every chart as plain SVG (no chart library) with tooltips and data tables
scripts/generate_synthetic_data.py   simulates the donor file year by year (seed 2025)
scripts/analyze.py              retention, segmentation, coverage, matching and pledge analysis
scripts/build_notebooks.py      writes the notebooks
data/raw/                       donors, gifts, pledges, officer_contacts, org_revenue, educators
data/processed/                 analysis tables
notebooks/01_data_validation_and_preparation.ipynb
notebooks/02_retention_segmentation_portfolio.ipynb
```

## Reproduce

```bash
pip install -r requirements.txt
python scripts/generate_synthetic_data.py
python scripts/analyze.py
```

## Data note

All data is synthetic, to protect donor privacy. No real donor, educator, employer or organization is represented. The effects in the data, such as higher retention for Educator Partners, are assumptions built into the simulation. The project demonstrates how to detect and size such effects; it does not show that they exist in real data.

## Author

Amanda Paccha
Institutional Strategy, Governance & Decision Support
GitHub: https://github.com/amandapacchacommunity
