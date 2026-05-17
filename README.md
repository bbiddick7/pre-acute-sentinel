# The Pre-Acute Sentinel — Project Package

**Predictive risk modeling for resident hospitalization in skilled nursing facilities.**

This is a complete starter package. It contains the planning documents, the executive pitch, and a working Python prototype with synthetic data so you can demonstrate the idea end-to-end before any real EHR data is touched.

---

## What's in here

| File | What it is | Who it's for |
|---|---|---|
| `01_Project_Charter.docx` | Charter, scope, model spec, governance, implementation roadmap, ROI | NHA, DON, clinical leadership |
| `02_Data_Dictionary.docx` | Every model feature, source system, SQL extraction sketch, NLP keyword list, data-quality rules | IT / data team building the extract |
| `03_Executive_Deck.pptx` | 10-slide pitch with stoplight visual, business case, and the ask | Ownership, board, facility leadership |
| `sentinel_dashboard.html` | Static "stoplight" dashboard you can open in any browser, no server needed | Demo for the NHA — what they'd see every morning |
| `python/` | Working Python prototype: data generation, model training, dashboard build | Data team / analytics partner |
| `data/residents.csv` | 400 synthetic residents with realistic feature distributions | Modeling input |
| `data/risk_scores.csv` | Sample daily output: resident_id, risk_score (1–100), tier, top drivers | Dashboard input |
| `data/model_metrics.json` | AUC, precision/recall at the Red threshold | Validation reference |

---

## Recommended technology stack

After thinking through what most skilled nursing facilities actually run on, the recommendation is **the Microsoft stack**:

- **Data warehouse:** SQL Server (on-prem or Azure SQL), nightly ETL via SQL Server Agent or Azure Data Factory.
- **Modeling:** Python with scikit-learn on a small VM. Monthly retraining via a scheduled job.
- **Dashboard:** Power BI Pro, published to a clinical-leadership workspace, refreshed daily at 05:30.
- **Pathway triggers:** Inside the existing EHR (PointClickCare's CDS module, MatrixCare's equivalent, etc.) so the alert lives where the nurses already work.

This wins because (a) most SNFs already license Office 365 / Power BI, (b) PointClickCare and MatrixCare both publish to SQL natively or via flat files, and (c) Power BI is the path of least resistance when ownership or a parent company wants to see the data.

If the facility doesn't run on Microsoft, the Python prototype here runs unchanged on any platform — only the dashboard layer needs swapping (Streamlit, Tableau, Metabase, etc.).

---

## How to run the prototype

```bash
# 1. Generate synthetic resident data
python python/01_generate_data.py

# 2. Train the model + score the cohort
python python/02_train_model.py

# 3. Build the static HTML dashboard
python python/04_build_static_dashboard.py

# Optional: run the live Streamlit dashboard instead
pip install streamlit altair
streamlit run python/03_dashboard.py
```

The static HTML dashboard (`sentinel_dashboard.html`) is the easiest demo — open it on any tablet or laptop, no Python needed at viewing time.

---

## What the prototype shows

On the synthetic 400-resident demo cohort:

- Event rate (72-hour hospitalization): **23.8%** — realistic for a high-acuity SNF mix
- Random Forest held-out AUC: **~0.60**
- Top features the model leans on: ADL decline (7-day), blood-pressure volatility (72h), recent temperature, O₂ saturation volatility, temperature volatility

**An important note on the AUC:** the synthetic cohort is small (400 residents) and the signal-to-noise is generous-but-not-overpowering by design — it's meant to *look like* real SNF data rather than make the model look great in a demo. A real implementation against 18–24 months of facility EHR history typically lands in the **0.75–0.85** AUC range, which is where the financial case in the charter starts to clearly pay off.

The point of this prototype isn't to ship a model into production — it's to prove the **pipeline shape** is right, the **dashboard shape** is right, and the **clinical pathway** ties cleanly to the score. Those three things are the actual hard parts; tuning the model on real data is the easy part.

---

## Recommended next step

The deck closes with a specific ask: a **6-week Phase I (Extraction) pilot**. Concretely that means:

1. Read-only EHR access for the analytics team
2. ~1 hour / week of DON time for clinical face-validity review
3. Sign-off to deploy on facility infrastructure under the existing BAAs

At the end of the six weeks, you should be able to show leadership:
- The top-5 historical predictors that *actually* preceded transfers at *this* facility
- Cohort-level event rate the model can already catch on a held-out slice
- A go/no-go decision for Phase II (Modeling)

---

*Prototype · Synthetic data · Not for clinical use. Deploy behind facility SSO and BAA-covered infrastructure before going live.*
