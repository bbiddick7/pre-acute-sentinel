"""
Pre-Acute Sentinel — Synthetic Data Generator
=============================================
Generates a realistic-shaped dataset of skilled nursing facility (SNF) residents
with the engineered features described in the project plan:

    - Vital sign volatility (rolling 72-hr std dev for temp, O2 sat, BP, HR)
    - MDS / progress-note NLP trigger counts (lethargy, agitation, etc.)
    - ADL decline deltas (mobility, self-feeding, toileting)
    - Lab abnormality flags (WBC, BUN/Cr ratio, glucose)
    - Medication changes in last 72 hr (new diuretic, antipsychotic, antibiotic)
    - Staffing inconsistency (# distinct caregivers in last 48 hr)

Outcome variable: `hospitalized_72h` — 1 if the resident was transferred to a
hospital within 72 hours of the snapshot.

The data is **synthetic** — it is structurally plausible but contains no PHI.
It exists to let the model and dashboard be demonstrated end-to-end without
needing a live EHR connection.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(seed=20260512)
N_RESIDENTS = 400
OUT = Path(__file__).resolve().parent.parent / "data" / "residents.csv"


def _clip(x, lo, hi):
    return np.clip(x, lo, hi)


def generate() -> pd.DataFrame:
    n = N_RESIDENTS

    # ---- demographics ----------------------------------------------------
    resident_id = [f"R{1000 + i}" for i in range(n)]
    age = _clip(RNG.normal(82, 8, n), 60, 102).round().astype(int)
    sex = RNG.choice(["F", "M"], size=n, p=[0.62, 0.38])
    wing = RNG.choice(["A — Long-Term", "B — Long-Term", "C — Memory Care",
                       "D — Skilled Rehab"], size=n, p=[0.30, 0.30, 0.20, 0.20])
    los_days = _clip(RNG.exponential(180, n), 1, 1500).round().astype(int)

    # ---- "true" latent risk (hidden from model) --------------------------
    # Driven by age, memory-care residency, recent admit (short LOS),
    # plus a per-resident random frailty term.
    latent = (
        0.025 * (age - 75)
        + 0.6 * (wing == "C — Memory Care")
        + 0.4 * (los_days < 30)
        + 0.35 * (wing == "D — Skilled Rehab")
        + RNG.normal(0, 0.6, n)
    )

    # Sigmoid into a base probability of decline
    p_decline = 1 / (1 + np.exp(-latent + 1.8))  # offset → ~12-15% base rate

    # ---- observed features (correlated with latent risk) -----------------
    # 1) Vital sign volatility (std dev over 72h window)
    temp_sd = _clip(RNG.normal(0.4, 0.15, n) + 0.6 * p_decline, 0.05, 2.5).round(2)
    o2_sd = _clip(RNG.normal(0.8, 0.4, n) + 1.6 * p_decline, 0.1, 5.0).round(2)
    sbp_sd = _clip(RNG.normal(6, 3, n) + 8 * p_decline, 1, 35).round(1)
    hr_sd = _clip(RNG.normal(5, 2.5, n) + 6 * p_decline, 1, 30).round(1)

    # 2) Most recent absolute vitals (some directly worrying)
    temp_latest = _clip(RNG.normal(98.4, 0.5, n) + 0.8 * p_decline, 96, 103).round(1)
    o2_latest = _clip(RNG.normal(96, 2, n) - 4 * p_decline, 78, 100).round().astype(int)
    sbp_latest = _clip(RNG.normal(128, 14, n) - 12 * p_decline, 70, 200).round().astype(int)

    # 3) NLP trigger keyword count from last 24h of nursing notes
    #   (lethargic, refused meals, confused, agitated, dyspnea, etc.)
    nlp_triggers = RNG.poisson(0.4 + 3.5 * p_decline, n).astype(int)

    # 4) ADL decline — drop in Barthel-style score over last 7d (0-100)
    adl_drop_7d = _clip(RNG.normal(0.5, 1.5, n) + 8 * p_decline, 0, 35).round(1)

    # 5) Labs — abnormal flag counts (WBC, BUN/Cr, glucose, sodium)
    abnormal_labs = RNG.binomial(4, _clip(0.05 + 0.45 * p_decline, 0, 1), n)

    # 6) Medication changes in last 72h (new diuretic / antipsychotic / abx)
    new_high_risk_med = RNG.binomial(1, _clip(0.08 + 0.30 * p_decline, 0, 1), n)

    # 7) Caregiver inconsistency — distinct CNAs in last 48h
    caregivers_48h = _clip(RNG.normal(2.2, 0.8, n) + 1.5 * p_decline, 1, 8).round().astype(int)

    # 8) Days since last hospitalization (lower = riskier)
    days_since_hosp = _clip(RNG.exponential(180, n) - 90 * p_decline, 0, 1500).round().astype(int)

    # ---- outcome ---------------------------------------------------------
    # Combine the OBSERVED features (not the latent) so model can actually learn them.
    score = (
        0.6 * (temp_latest > 99.5)
        + 0.7 * (o2_latest < 92)
        + 0.5 * (sbp_latest < 95)
        + 0.4 * (temp_sd > 0.8)
        + 0.5 * (o2_sd > 1.8)
        + 0.4 * (sbp_sd > 14)
        + 0.15 * nlp_triggers
        + 0.05 * adl_drop_7d
        + 0.45 * abnormal_labs
        + 0.6 * new_high_risk_med
        + 0.25 * (caregivers_48h >= 4)
        + 0.4 * (days_since_hosp < 30)
        + RNG.normal(0, 0.4, n)
    )
    p_event = 1 / (1 + np.exp(-(score - 2.2)))
    hospitalized_72h = (RNG.random(n) < p_event).astype(int)

    df = pd.DataFrame({
        "resident_id": resident_id,
        "age": age,
        "sex": sex,
        "wing": wing,
        "length_of_stay_days": los_days,
        "temp_latest_f": temp_latest,
        "o2_sat_latest": o2_latest,
        "sbp_latest": sbp_latest,
        "temp_sd_72h": temp_sd,
        "o2_sd_72h": o2_sd,
        "sbp_sd_72h": sbp_sd,
        "hr_sd_72h": hr_sd,
        "nlp_trigger_count_24h": nlp_triggers,
        "adl_drop_7d": adl_drop_7d,
        "abnormal_labs_count": abnormal_labs,
        "new_high_risk_med_72h": new_high_risk_med,
        "distinct_caregivers_48h": caregivers_48h,
        "days_since_last_hosp": days_since_hosp,
        "hospitalized_72h": hospitalized_72h,
    })
    return df


if __name__ == "__main__":
    df = generate()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Wrote {len(df):,} rows → {OUT}")
    print(f"Event rate: {df['hospitalized_72h'].mean():.1%}")
    print(df.head().to_string(index=False))
