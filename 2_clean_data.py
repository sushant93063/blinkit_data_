from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
REPORT_DIR = ROOT / "reports"

DATA_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Correct raw and cleaned file paths
source = DATA_DIR / "blinkit_raw_data.csv"
target = DATA_DIR / "blinkit_clean_data.csv"

if not source.exists():
    raise FileNotFoundError(
        f"Raw data not found: {source}. "
        "First run: python 1_generate_data.py"
    )

df = pd.read_csv(source)

rows_before = len(df)
missing_before = int(df.isna().sum().sum())
duplicates_before = int(df.duplicated().sum())

# Standardise column names
df.columns = [c.strip() for c in df.columns]

required = [
    "Item_Fat_Content", "Item_Type", "Outlet_Size",
    "Outlet_Location_Type", "Outlet_Type",
    "Item_Weight", "Item_Visibility", "Item_MRP",
    "Discount_Rate", "Outlet_Establishment_Year",
    "Item_Outlet_Sales", "Item_Identifier",
    "Outlet_Identifier"
]

missing_columns = [c for c in required if c not in df.columns]
if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

# Standardise text categories
df["Item_Fat_Content"] = (
    df["Item_Fat_Content"].astype("string").str.strip().str.lower()
    .replace({
        "lf": "low fat",
        "low fat": "low fat",
        "reg": "regular"
    })
    .str.title()
)

df["Item_Type"] = (
    df["Item_Type"].astype("string").str.strip().str.title()
)

for col in ["Outlet_Size", "Outlet_Location_Type", "Outlet_Type"]:
    df[col] = df[col].astype("string").str.strip()

# Remove duplicate rows
df = df.drop_duplicates().copy()

# Convert numeric columns
numeric_cols = [
    "Item_Weight", "Item_Visibility", "Item_MRP",
    "Discount_Rate", "Outlet_Establishment_Year",
    "Item_Outlet_Sales"
]

for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Handle missing values
df["Item_Weight"] = df.groupby("Item_Type")["Item_Weight"].transform(
    lambda s: s.fillna(s.median())
)

df["Item_Weight"] = df["Item_Weight"].fillna(
    df["Item_Weight"].median()
)

df["Item_Visibility"] = df["Item_Visibility"].fillna(
    df["Item_Visibility"].median()
)

mode_values = df["Outlet_Size"].mode()

if not mode_values.empty:
    df["Outlet_Size"] = df["Outlet_Size"].fillna(mode_values.iloc[0])
else:
    df["Outlet_Size"] = df["Outlet_Size"].fillna("Unknown")

# Add derived fields
df["Outlet_Age"] = (
    2026 - df["Outlet_Establishment_Year"]
).clip(lower=0)

df["Sales_Per_MRP"] = (
    df["Item_Outlet_Sales"] / df["Item_MRP"].replace(0, pd.NA)
).round(3)

df["Discount_Percent"] = (
    df["Discount_Rate"] * 100
).round(1)

# Remove invalid rows
df = df.dropna(subset=[
    "Item_Identifier",
    "Item_Type",
    "Item_MRP",
    "Item_Outlet_Sales"
])

df = df[
    df["Item_MRP"].between(0, 1000)
    & df["Item_Outlet_Sales"].between(0, 2000)
]

df = df.sort_values(
    ["Outlet_Type", "Item_Type", "Item_Outlet_Sales"],
    ascending=[True, True, False]
)

df = df.reset_index(drop=True)

# Organise columns
ordered = [
    "Item_Identifier", "Item_Type", "Item_Fat_Content",
    "Item_Weight", "Item_Visibility", "Item_MRP",
    "Discount_Rate", "Discount_Percent",
    "Outlet_Identifier", "Outlet_Establishment_Year",
    "Outlet_Age", "Outlet_Size", "Outlet_Location_Type",
    "Outlet_Type", "Item_Outlet_Sales", "Sales_Per_MRP"
]

df = df[[c for c in ordered if c in df.columns]]

# Save cleaned data
df.to_csv(target, index=False)

# Generate cleaning report
report = f"""
BLINKIT-STYLE DATA CLEANING REPORT
==================================

Input file: {source}
Output file: {target}

Rows before cleaning: {rows_before:,}
Rows after cleaning: {len(df):,}

Duplicate rows found: {duplicates_before:,}
Missing cells before cleaning: {missing_before:,}
Missing cells after cleaning: {int(df.isna().sum().sum()):,}

Columns: {len(df.columns)}

Missing values by column:
{df.isna().sum().to_string()}
"""

(REPORT_DIR / "cleaning_report.txt").write_text(
    report, encoding="utf-8"
)

print(report)
print(f"Saved cleaned data to {target.resolve()}")
