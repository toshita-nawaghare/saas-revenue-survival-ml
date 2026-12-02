"""
Synthetic B2B SaaS Dataset Generator.

Generates 4 relational CSV tables inside `data/raw/`:
1. customers.csv     - Customer profile & signup cohort metadata
2. subscriptions.csv - Plan tier, seats, MRR, tenure, churn flag, realized LTV
3. usage_events.csv  - Monthly product usage & support tickets per customer
4. invoices.csv      - Monthly billing & payment status records

Everything is seeded with `np.random.default_rng(seed)` so results are 100%
reproducible and work offline without external downloads.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd


PLAN_CONFIG = {
    "Starter": {"base_price": 49.0, "seat_price": 12.0, "base_hazard": 0.095},
    "Growth": {"base_price": 199.0, "seat_price": 22.0, "base_hazard": 0.048},
    "Enterprise": {"base_price": 799.0, "seat_price": 35.0, "base_hazard": 0.020},
}


def generate_saas_datasets(
    output_dir: str | Path = "data/raw",
    n_customers: int = 1200,
    max_months: int = 24,
    seed: int = 42,
) -> Dict[str, Path]:
    """Generate realistic multi-table B2B SaaS CSV datasets."""
    rng = np.random.default_rng(seed)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    customer_ids = np.arange(1, n_customers + 1, dtype=np.int32)

    industries = np.array(["FinTech", "HealthTech", "E-Commerce", "EdTech", "Logistics"])
    regions = np.array(["North America", "Europe", "APAC", "LATAM"])
    channels = np.array(["Organic", "Paid Search", "Outbound Sales", "Partner"])
    sizes = np.array(["SMB", "Mid-Market", "Enterprise"])

    # Signup cohorts spread across 12 months in 2024
    cohort_offsets = rng.integers(0, 12, size=n_customers)
    signup_dates = pd.to_datetime("2024-01-01") + pd.to_timedelta(
        cohort_offsets * 30 + rng.integers(0, 28, size=n_customers), unit="D"
    )
    cohort_months = signup_dates.strftime("%Y-%m")

    company_sizes = rng.choice(sizes, size=n_customers, p=[0.50, 0.32, 0.18])
    customers_df = pd.DataFrame(
        {
            "customer_id": customer_ids,
            "company_name": [f"AcmeSaaS_{cid:04d}" for cid in customer_ids],
            "industry": rng.choice(industries, size=n_customers),
            "region": rng.choice(regions, size=n_customers, p=[0.45, 0.28, 0.17, 0.10]),
            "signup_date": signup_dates.strftime("%Y-%m-%d"),
            "cohort_month": cohort_months,
            "acquisition_channel": rng.choice(channels, size=n_customers, p=[0.35, 0.30, 0.22, 0.13]),
            "company_size": company_sizes,
        }
    )

    # Assign plan tier correlated with company_size
    plan_tiers = []
    seats_list = []
    billing_cycles = []
    for sz in company_sizes:
        if sz == "SMB":
            plan = rng.choice(["Starter", "Growth", "Enterprise"], p=[0.70, 0.26, 0.04])
            seats = int(rng.integers(2, 12))
            cycle = rng.choice(["Monthly", "Annual"], p=[0.75, 0.25])
        elif sz == "Mid-Market":
            plan = rng.choice(["Starter", "Growth", "Enterprise"], p=[0.20, 0.62, 0.18])
            seats = int(rng.integers(10, 45))
            cycle = rng.choice(["Monthly", "Annual"], p=[0.45, 0.55])
        else:
            plan = rng.choice(["Starter", "Growth", "Enterprise"], p=[0.04, 0.31, 0.65])
            seats = int(rng.integers(30, 140))
            cycle = rng.choice(["Monthly", "Annual"], p=[0.20, 0.80])
        plan_tiers.append(plan)
        seats_list.append(seats)
        billing_cycles.append(cycle)

    # Simulate survival tenure, churn, monthly usage, and invoices
    sub_rows = []
    usage_rows = []
    invoice_rows = []

    invoice_counter = 1
    for idx, cid in enumerate(customer_ids):
        plan = plan_tiers[idx]
        seats = seats_list[idx]
        cycle = billing_cycles[idx]
        cfg = PLAN_CONFIG[plan]

        # Base MRR with slight customer-level discount/addon noise
        mrr = round(
            (cfg["base_price"] + seats * cfg["seat_price"]) * rng.uniform(0.92, 1.12),
            2,
        )

        # Latent customer engagement quality (higher -> lower churn, higher usage)
        engagement = float(np.clip(rng.normal(1.0, 0.28), 0.35, 1.80))
        cycle_factor = 0.58 if cycle == "Annual" else 1.15
        monthly_hazard = float(np.clip(cfg["base_hazard"] * cycle_factor / engagement, 0.005, 0.35))

        # Observation window limited by 2024-01 + max_months
        max_possible_tenure = max(3, max_months - int(cohort_offsets[idx]))
        tenure = 0
        churned = 0
        churn_month = np.nan

        # Monthly base usage metrics
        base_api = int(seats * rng.uniform(180, 450) * engagement)
        signup_dt = pd.Timestamp(signup_dates[idx]).to_period("M")

        total_paid = 0.0
        for m in range(max_possible_tenure):
            tenure = m + 1
            act_month = (signup_dt + m).strftime("%Y-%m")

            # Usage declines slightly right before churn if engagement is low
            fatigue = max(0.35, 1.0 - 0.02 * m / engagement)
            api_calls = int(max(10, rng.poisson(max(10, base_api * fatigue))))
            active_users = int(np.clip(round(seats * rng.uniform(0.45, 0.98) * min(engagement, 1.15)), 1, seats))
            tickets = int(rng.poisson(0.35 / engagement + (0.45 if plan == "Starter" else 0.2)))

            # Deliberately introduce ~6% missing NPS scores to practice imputation
            nps = np.nan if rng.random() < 0.06 else round(float(np.clip(6.0 + 2.2 * engagement - 0.4 * tickets + rng.normal(0, 0.8), 0.0, 10.0)), 1)

            usage_rows.append(
                {
                    "customer_id": int(cid),
                    "month_index": m,
                    "activity_month": act_month,
                    "api_calls": api_calls,
                    "active_users": active_users,
                    "support_tickets": tickets,
                    "nps_score": nps,
                }
            )

            # Invoice record (MRR grows modestly with seat/usage expansion)
            expansion_mult = 1.0 + 0.008 * m * (engagement - 0.7)
            inv_amount = round(max(19.0, mrr * expansion_mult), 2)
            pay_prob = [0.92, 0.06, 0.02] if engagement > 0.8 else [0.78, 0.14, 0.08]
            pay_status = str(rng.choice(["Paid", "Late", "Failed"], p=pay_prob))
            if pay_status != "Failed":
                total_paid += inv_amount

            invoice_rows.append(
                {
                    "invoice_id": f"INV-{invoice_counter:06d}",
                    "customer_id": int(cid),
                    "billing_month": act_month,
                    "month_index": m,
                    "amount_usd": inv_amount,
                    "payment_status": pay_status,
                }
            )
            invoice_counter += 1

            # Check churn event at end of month m (slightly higher hazard on failed payment)
            eff_hazard = monthly_hazard * (1.8 if pay_status == "Failed" else 1.0) + 0.012 * tickets
            if rng.random() < min(eff_hazard, 0.65) and tenure >= 1:
                churned = 1
                churn_month = float(tenure)
                break

        # Realized LTV = cumulative paid invoices + remaining discounted value if active
        remaining_expected_months = 0.0 if churned else min(18.0, 1.0 / max(monthly_hazard, 0.02))
        ltv_realized = round(total_paid + remaining_expected_months * mrr * 0.72, 2)

        sub_rows.append(
            {
                "subscription_id": f"SUB-{cid:05d}",
                "customer_id": int(cid),
                "plan_tier": plan,
                "seats": seats,
                "mrr": mrr,
                "billing_cycle": cycle,
                "tenure_months": tenure,
                "churned": churned,
                "churn_month": churn_month,
                "ltv_realized": ltv_realized,
            }
        )

    subscriptions_df = pd.DataFrame(sub_rows)
    usage_df = pd.DataFrame(usage_rows)
    invoices_df = pd.DataFrame(invoice_rows)

    paths = {
        "customers": out_path / "customers.csv",
        "subscriptions": out_path / "subscriptions.csv",
        "usage_events": out_path / "usage_events.csv",
        "invoices": out_path / "invoices.csv",
    }
    customers_df.to_csv(paths["customers"], index=False)
    subscriptions_df.to_csv(paths["subscriptions"], index=False)
    usage_df.to_csv(paths["usage_events"], index=False)
    invoices_df.to_csv(paths["invoices"], index=False)
    return paths


if __name__ == "__main__":
    generated = generate_saas_datasets()
    for name, p in generated.items():
        print(f"Generated {name}: {p}")
