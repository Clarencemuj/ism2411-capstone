"""
ISM2411 Capstone — Shipping & Delivery Analysis
Author: Clarence Mujica
Date:   2026-12-04

Business Questions:
1. Which carrier is late most often, and is the cheapest carrier worth the reliability trade-off?
2. Which warehouse ships late most often, and in which months do delays peak?
3. How much freight cost did on-time guarantees refund, and how do refunds compare to total late shipments across carriers?

AI Disclosure: Used AI to help with chart formatting and creation and navigation of pandas, matplotlib, and seaborn. AI was also used to help review/edit code for final product and submission. All business question selections, data
interpretations, report writing, and business recommendations are my own.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Make sure the charts folder is there if someone runs this fresh from GitHub
os.makedirs("charts", exist_ok=True)
sns.set_theme(style="whitegrid")

# ── 1. LOAD ───────────────────────────────────────────────────
DATA_FILE = "data/capstone_shipments.csv"
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print("\nMissing values (raw):")
print(df.isnull().sum())
print("\nNumeric summary (raw):")
print(df.describe())

# ── 2. CLEAN ──────────────────────────────────────────────────
# Cleaning steps below with a quick note on why each one was done

# Switch column names to lowercase snake_case so they are easier to work with
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_", regex=False)

# Drop exact duplicate rows so we don't double-count shipments or freight costs
df = df.drop_duplicates().copy()

# Parse ship_date with format="mixed" to keep valid alternate formats (like "01/11/2025")
# and turn junk dates ("TBD", "2025-02-30") into NaT
df["ship_date"] = pd.to_datetime(df["ship_date"], format="mixed", errors="coerce")

# Drop rows with blank or bad dates since we need valid dates for monthly trends
df = df.dropna(subset=["ship_date"]).copy()

# Take out "$" and "," from money columns and turn them into floats so we can do math on them
for col in ["order_value", "freight_cost"]:
    df[col] = (
        df[col]
        .astype(str)
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .astype(float)
    )

# Keep negative freight_cost rows instead of dropping them because they are on-time guarantee refunds needed for Q3

# Drop impossible unit counts (0 or 9999) since normal orders top out at 499 and these skew the averages
df = df[(df["units"] > 0) & (df["units"] < 9999)].copy()

# Clean up carrier casing and spacing first, then fix the spelling/spacing typos
df["carrier"] = df["carrier"].astype(str).str.strip().str.title()
print("\nCarrier values before typo mapping:")
print(df["carrier"].value_counts())

df["carrier"] = df["carrier"].replace(
    {
        "Costal Express": "Coastal Express",
        "Gulf  Parcel": "Gulf Parcel",
    }
)
df["carrier"] = df["carrier"].str.replace(r"\s+", " ", regex=True)
df["product_category"] = df["product_category"].astype(str).str.strip()

# Label missing warehouses as "Unknown" instead of dropping rows so we keep the valid carrier and cost data
df["warehouse"] = df["warehouse"].fillna("Unknown").str.strip()

# Leave blank actual_days as NaN because guessing delivery times would mess up the real late rates
print("\nClean shape:", df.shape)
print("Clean carriers:", df["carrier"].value_counts().to_dict())

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
df["month"] = df["ship_date"].dt.month
df["quarter"] = df["ship_date"].dt.quarter

# Split out guarantee refunds (negative freight) from regular paid freight
df["is_refunded"] = df["freight_cost"] < 0
df["refund_amount"] = df["freight_cost"].where(df["is_refunded"], 0.0).abs()
df["paid_freight"] = df["freight_cost"].where(~df["is_refunded"])

# Flag late deliveries and delay days only when actual_days is recorded
df["delay_days"] = df["actual_days"] - df["promised_days"]
df["is_late"] = (df["actual_days"] > df["promised_days"]).astype("boolean")
df.loc[df["actual_days"].isna(), "is_late"] = pd.NA

# Filter to rows with recorded delivery times for on-time and late rate calculations
delivered = df.dropna(subset=["actual_days"]).copy()
delivered["is_late"] = delivered["is_late"].astype(bool)

# ── 4. DESCRIPTIVE SUMMARY ────────────────────────────────────
print("\nDescriptive stats (clean):")
print(df[["units", "order_value", "freight_cost", "promised_days", "actual_days"]].describe())
print("\nNet freight cost by carrier:")
print(df.groupby("carrier")["freight_cost"].sum().sort_values(ascending=False))

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Question 1: Which carrier is late most often, and is the cheapest carrier worth the reliability trade-off?

overall_late_rate = delivered["is_late"].mean() * 100
overall_avg_freight = delivered["paid_freight"].mean()

carrier_summary = (
    delivered.groupby("carrier", as_index=False)
    .agg(
        shipments=("shipment_id", "count"),
        late_shipments=("is_late", "sum"),
        late_rate=("is_late", lambda s: s.mean() * 100),
        avg_delay_days=("delay_days", "mean"),
        avg_paid_freight=("paid_freight", "mean"),
    )
    .sort_values("late_rate", ascending=False)
)

print("\n── Q1: Carrier Late Rate vs. Average Paid Freight ──")
print(carrier_summary.to_string(index=False))
print(f"Network overall late rate: {overall_late_rate:.2f}% | Avg paid freight: ${overall_avg_freight:.2f}")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

ax1 = sns.barplot(
    data=carrier_summary,
    x="carrier",
    y="late_rate",
    hue="carrier",
    palette="Reds_r",
    legend=False,
    ax=axes[0],
)
ax1.axhline(overall_late_rate, color="black", linestyle="--", linewidth=1.2, zorder=2, label=f"Network Avg ({overall_late_rate:.1f}%)")
for container in ax1.containers:
    for lbl in ax1.bar_label(container, fmt="%.1f%%", padding=3, fontsize=9):
        lbl.set_zorder(5)
        lbl.set_bbox(dict(facecolor="white", edgecolor="none", pad=1.2, alpha=0.85))
ax1.set_ylim(0, carrier_summary["late_rate"].max() * 1.18)
ax1.set_title("Late Delivery Rate by Carrier (%)", fontweight="bold")
ax1.set_xlabel("Carrier")
ax1.set_ylabel("Late Shipments (%)")
ax1.tick_params(axis="x", rotation=15)
ax1.legend()

ax2 = sns.barplot(
    data=carrier_summary,
    x="carrier",
    y="avg_paid_freight",
    hue="carrier",
    palette="Blues_r",
    legend=False,
    ax=axes[1],
)
ax2.axhline(overall_avg_freight, color="black", linestyle="--", linewidth=1.2, zorder=2, label=f"Network Avg (${overall_avg_freight:.2f})")
for container in ax2.containers:
    for lbl in ax2.bar_label(container, fmt="$%.2f", padding=3, fontsize=9):
        lbl.set_zorder(5)
        lbl.set_bbox(dict(facecolor="white", edgecolor="none", pad=1.2, alpha=0.85))
ax2.set_ylim(0, carrier_summary["avg_paid_freight"].max() * 1.18)
ax2.set_title("Average Paid Freight Cost by Carrier ($)", fontweight="bold")
ax2.set_xlabel("Carrier")
ax2.set_ylabel("Average Freight Cost ($)")
ax2.tick_params(axis="x", rotation=15)
ax2.legend()

plt.tight_layout()
plt.savefig("charts/q1_carrier_reliability_vs_cost.png", dpi=150, bbox_inches="tight")
plt.close()

# Finding (Q1): The carrier that is the most late is Gulf Parcel with a late rate of 38.4%. I would say the reliability trade-off for Gulf Parcel, which is also the cheapest carrier with an average paid freight of $50.20, is not worth it because the late rate is significantly higher than the network average of 20.7%.

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Question 2: Which warehouse ships late most often, and in which months do delays peak across the network?

known_wh = delivered[delivered["warehouse"] != "Unknown"].copy()
month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

warehouse_summary = (
    known_wh.groupby("warehouse", as_index=False)
    .agg(
        shipments=("shipment_id", "count"),
        late_shipments=("is_late", "sum"),
        late_rate=("is_late", lambda s: s.mean() * 100),
    )
    .sort_values("late_rate", ascending=False)
)

monthly_wh = (
    known_wh.groupby(["month", "warehouse"], as_index=False)
    .agg(late_rate=("is_late", lambda s: s.mean() * 100))
)
monthly_overall = (
    delivered.groupby("month", as_index=False)
    .agg(
        shipments=("shipment_id", "count"),
        late_shipments=("is_late", "sum"),
        late_rate=("is_late", lambda s: s.mean() * 100),
    )
)

print("\n── Q2: Warehouse Late Rates ──")
print(warehouse_summary.to_string(index=False))
print("\n── Q2: Monthly Late Rate Trend (All Warehouses) ──")
print(monthly_overall.to_string(index=False))
print("\n── Q2: Warehouse x Month Late Rate (%) ──")
print((known_wh.pivot_table(index="month", columns="warehouse", values="is_late", aggfunc="mean") * 100).round(1))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Left chart: overall late rate by warehouse
wh_avg = known_wh["is_late"].mean() * 100
ax_w = sns.barplot(
    data=warehouse_summary,
    x="warehouse",
    y="late_rate",
    hue="warehouse",
    palette="viridis",
    legend=False,
    ax=axes[0],
)
ax_w.axhline(wh_avg, color="crimson", linestyle="--", linewidth=1.2, label=f"4-Warehouse Avg ({wh_avg:.1f}%)")
for container in ax_w.containers:
    ax_w.bar_label(container, fmt="%.1f%%", padding=3, fontsize=9)
ax_w.set_ylim(0, warehouse_summary["late_rate"].max() * 1.18)
ax_w.set_title("Late Delivery Rate by Warehouse (%)", fontweight="bold")
ax_w.set_xlabel("Warehouse")
ax_w.set_ylabel("Late Shipments (%)")
ax_w.legend()

# Right chart: monthly late rate across the year for each warehouse
ax_m = sns.lineplot(
    data=monthly_wh,
    x="month",
    y="late_rate",
    hue="warehouse",
    marker="o",
    linewidth=2,
    ax=axes[1],
)
ax_m.axhline(overall_late_rate, color="black", linestyle="--", linewidth=1.1, label=f"Annual Avg ({overall_late_rate:.1f}%)")
ax_m.set_xticks(range(1, 13))
ax_m.set_xticklabels(month_labels)
ax_m.set_title("Monthly Late Delivery Rate by Warehouse (2025)", fontweight="bold")
ax_m.set_xlabel("Month")
ax_m.set_ylabel("Late Shipments (%)")
ax_m.legend(title="Warehouse", fontsize=8)

plt.tight_layout()
plt.savefig("charts/q2_warehouse_and_monthly_delays.png", dpi=150, bbox_inches="tight")
plt.close()

# Finding (Q2): Dallas warehouse ships late the most often with a late delivery rate of 26.3%, the months which delay rates peak across the network are between November and December.

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Question 3: How much freight cost did on-time guarantees refund, and how do refunds compare to total late shipments across carriers?

delivered_refunds = (
    delivered.groupby("carrier", as_index=False)
    .agg(delivered_refund_count=("is_refunded", "sum"))
)

refund_summary = (
    df.groupby("carrier", as_index=False)
    .agg(
        total_shipments=("shipment_id", "count"),
        refund_count=("is_refunded", "sum"),
        total_refunded=("refund_amount", "sum"),
        gross_paid_freight=("paid_freight", "sum"),
    )
    .merge(carrier_summary[["carrier", "late_shipments"]], on="carrier", how="left")
    .merge(delivered_refunds, on="carrier", how="left")
    .sort_values("total_refunded", ascending=False)
)
refund_summary["refund_share_pct"] = (
    refund_summary["total_refunded"] / refund_summary["total_refunded"].sum() * 100
)
refund_summary["refund_capture_of_late_pct"] = (
    refund_summary["delivered_refund_count"] / refund_summary["late_shipments"] * 100
)

total_refunds = df["refund_amount"].sum()
avg_carrier_refund = refund_summary["total_refunded"].mean()

print("\n── Q3: On-Time Guarantee Refunds by Carrier ──")
print(refund_summary.to_string(index=False))
print(f"Total guarantee refunds: ${total_refunds:,.2f} across {int(df['is_refunded'].sum())} shipments")

plt.figure(figsize=(8.5, 5))
ax_r = sns.barplot(
    data=refund_summary,
    x="carrier",
    y="total_refunded",
    hue="carrier",
    palette="magma",
    legend=False,
)
ax_r.axhline(avg_carrier_refund, color="black", linestyle="--", linewidth=1.2, label=f"Carrier Avg (${avg_carrier_refund:,.2f})")
for container in ax_r.containers:
    ax_r.bar_label(
        container,
        labels=[f"${v:,.2f}" for v in container.datavalues],
        padding=3,
        fontsize=9.5,
    )
ax_r.yaxis.set_major_formatter("${x:,.0f}")
ax_r.set_ylim(0, refund_summary["total_refunded"].max() * 1.18)
ax_r.set_title("Total On-Time Guarantee Freight Refunds by Carrier ($)", fontweight="bold")
ax_r.set_xlabel("Carrier")
ax_r.set_ylabel("Total Freight Refunded ($)")
ax_r.tick_params(axis="x", rotation=15)
ax_r.legend()

plt.tight_layout()
plt.savefig("charts/q3_guarantee_refunds.png", dpi=150, bbox_inches="tight")
plt.close()

# Finding (Q3): The total guarantee of refunds are $21,010.86, this compares to the total late shipments by the carriers having the most amount refunded are also the carriers that have a low late delivery rate. The opposite is also true, the carriers that have the most late shipments are also the carriers that have the least amount refunded most likely because of a lack of a refund policy.

# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")