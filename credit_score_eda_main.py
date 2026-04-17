"""
Credit Score EDA Analysis
Week 2 Data Science Project - Ahadu Bank
Using pandas groupby, agg, data cleaning, and matplotlib visualization
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================================
# STEP 1: LOAD AND EXPLORE DATA
# ============================================================================

print("=" * 80)
print("CREDIT SCORE DATASET - EXPLORATORY DATA ANALYSIS")
print("=" * 80)

# Load the full dataset (150,000 rows)
df = pd.read_csv("credit-score-dataset.csv")

print(f"\n1. DATASET SHAPE: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"\n2. FIRST 5 ROWS:")
print(df.head())

print(f"\n3. DATA TYPES:")
print(df.dtypes)

print(f"\n4. DATASET INFO:")
print(df.info())

# ============================================================================
# STEP 2: DATA QUALITY CHECK
# ============================================================================

print("\n" + "=" * 80)
print("DATA QUALITY CHECK")
print("=" * 80)

# Check missing values
print("\nMissing Values per column:")
missing = df.isnull().sum()
print(missing[missing > 0])

# Check duplicates
print(f"\nDuplicate rows: {df.duplicated().sum()}")

# Basic statistics
print("\nBasic Statistics:")
print(df.describe())

# ============================================================================
# STEP 3: DATA CLEANING
# ============================================================================

print("\n" + "=" * 80)
print("DATA CLEANING")
print("=" * 80)

# Create a copy for cleaning
df_clean = df.copy()

# 3.1 Handle missing values - Fill with median (numeric columns)
numeric_columns = df_clean.select_dtypes(include=['float64', 'int64']).columns
for col in numeric_columns:
    if df_clean[col].isnull().sum() > 0:
        df_clean[col] = df_clean[col].fillna(df_clean[col].median())
        print(f"Filled missing values in '{col}' with median")

# 3.2 Remove negative values (take absolute value)
if 'DebtRatio' in df_clean.columns:
    df_clean['DebtRatio'] = df_clean['DebtRatio'].abs()
    print("Cleaned negative DebtRatio values")

# 3.3 Remove rows with missing critical columns
df_clean = df_clean.dropna(subset=['SeriousDlqin2yrs', 'age'])
print(f"Dataset after cleaning: {df_clean.shape[0]} rows")

# ============================================================================
# STEP 4: BASIC ANALYSIS USING GROUPBY AND AGG
# ============================================================================

print("\n" + "=" * 80)
print("ANALYSIS 1: DEFAULT RATE BY AGE GROUP")
print("=" * 80)

# Create age groups
df_clean['AgeGroup'] = pd.cut(df_clean['age'], bins=[0, 30, 40, 50, 60, 100])

# Use groupby + agg (Week 2 method)
age_analysis = df_clean.groupby('AgeGroup').agg({
    'SeriousDlqin2yrs': ['sum', 'count', 'mean'],
    'age': 'mean',
    'DebtRatio': 'mean',
    'MonthlyIncome': 'mean'
}).round(4)

print("\nDefault rate by Age Group:")
print(age_analysis)

# ============================================================================
# STEP 5: ANALYSIS 2 - DEFAULT RATE BY DEBT RATIO LEVEL
# ============================================================================

print("\n" + "=" * 80)
print("ANALYSIS 2: DEFAULT RATE BY DEBT RATIO LEVEL")
print("=" * 80)

# Create debt ratio levels
df_clean['DebtLevel'] = pd.cut(df_clean['DebtRatio'], 
                                bins=[0, 0.2, 0.4, 0.6, 0.8, 10],
                                labels=['Low', 'Medium', 'High', 'VeryHigh', 'Critical'])

# Group and aggregate
debt_analysis = df_clean.groupby('DebtLevel').agg({
    'SeriousDlqin2yrs': ['sum', 'count', 'mean'],
    'DebtRatio': ['min', 'mean', 'max'],
    'MonthlyIncome': 'mean'
}).round(4)

print("\nDefault rate by Debt Level:")
print(debt_analysis)

# ============================================================================
# STEP 6: ANALYSIS 3 - PAST DUE IMPACT
# ============================================================================

print("\n" + "=" * 80)
print("ANALYSIS 3: IMPACT OF PAST DUE PAYMENTS")
print("=" * 80)

# Total past due times (sum all delinquency columns)
df_clean['TotalPastDue'] = (
    df_clean['NumberOfTime30-59DaysPastDueNotWorse'] +
    df_clean['NumberOfTime60-89DaysPastDueNotWorse'] +
    df_clean['NumberOfTimes90DaysLate']
)

# Group by total past due
past_due_analysis = df_clean.groupby('TotalPastDue').agg({
    'SeriousDlqin2yrs': ['count', 'sum', 'mean']
}).round(4)

print("\nDefault rate by Total Past Due times:")
print(past_due_analysis.head(15))

# ============================================================================
# STEP 7: CORRELATION ANALYSIS
# ============================================================================

print("\n" + "=" * 80)
print("CORRELATION WITH DEFAULT (SeriousDlqin2yrs)")
print("=" * 80)

# Select numeric columns
numeric_cols = df_clean.select_dtypes(include=['float64', 'int64']).columns

# Calculate correlation with target
correlation = df_clean[numeric_cols].corr()['SeriousDlqin2yrs'].sort_values(ascending=False)
print("\nCorrelation with Default (SeriousDlqin2yrs):")
print(correlation)

# ============================================================================
# STEP 8: VISUALIZATIONS
# ============================================================================

print("\n" + "=" * 80)
print("CREATING VISUALIZATIONS")
print("=" * 80)

# Create output folder if needed
import os
if not os.path.exists('visualizations'):
    os.makedirs('visualizations')

# Visualization 1: Default Distribution
plt.figure(figsize=(10, 6))
default_counts = df_clean['SeriousDlqin2yrs'].value_counts()
colors = ['green', 'red']
plt.bar(['No Default (0)', 'Default (1)'], default_counts.values, color=colors, edgecolor='black')
plt.title('Distribution of Default Status', fontsize=14, fontweight='bold')
plt.ylabel('Count', fontsize=12)
plt.xlabel('Default Status', fontsize=12)
for i, v in enumerate(default_counts.values):
    plt.text(i, v + 1000, str(v), ha='center', fontweight='bold')
plt.tight_layout()
plt.savefig('visualizations/01_default_distribution.png', dpi=100)
print("✓ Saved: 01_default_distribution.png")
plt.close()

# Visualization 2: Default Rate by Age Group
plt.figure(figsize=(10, 6))
age_default_rate = df_clean.groupby('AgeGroup')['SeriousDlqin2yrs'].mean() * 100
age_default_rate.plot(kind='bar', color='steelblue', edgecolor='black')
plt.title('Default Rate by Age Group', fontsize=14, fontweight='bold')
plt.ylabel('Default Rate (%)', fontsize=12)
plt.xlabel('Age Group', fontsize=12)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('visualizations/02_default_by_age.png', dpi=100)
print("✓ Saved: 02_default_by_age.png")
plt.close()

# Visualization 3: Default Rate by Debt Level
plt.figure(figsize=(10, 6))
debt_default_rate = df_clean.groupby('DebtLevel')['SeriousDlqin2yrs'].mean() * 100
debt_default_rate.plot(kind='bar', color='coral', edgecolor='black')
plt.title('Default Rate by Debt Level', fontsize=14, fontweight='bold')
plt.ylabel('Default Rate (%)', fontsize=12)
plt.xlabel('Debt Level', fontsize=12)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('visualizations/03_default_by_debt.png', dpi=100)
print("✓ Saved: 03_default_by_debt.png")
plt.close()

# Visualization 4: Impact of Past Due Payments
plt.figure(figsize=(12, 6))
past_due_impact = df_clean.groupby('TotalPastDue')['SeriousDlqin2yrs'].mean() * 100
past_due_impact = past_due_impact[past_due_impact.index <= 10]  # First 10 values
past_due_impact.plot(kind='bar', color='orange', edgecolor='black')
plt.title('Default Rate by Total Past Due Payments (0-10)', fontsize=14, fontweight='bold')
plt.ylabel('Default Rate (%)', fontsize=12)
plt.xlabel('Number of Past Due Times', fontsize=12)
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('visualizations/04_past_due_impact.png', dpi=100)
print("✓ Saved: 04_past_due_impact.png")
plt.close()

# Visualization 5: Age Distribution (Histogram)
plt.figure(figsize=(10, 6))
plt.hist(df_clean['age'], bins=30, color='skyblue', edgecolor='black')
plt.title('Age Distribution of Borrowers', fontsize=14, fontweight='bold')
plt.xlabel('Age', fontsize=12)
plt.ylabel('Frequency', fontsize=12)
plt.tight_layout()
plt.savefig('visualizations/05_age_distribution.png', dpi=100)
print("✓ Saved: 05_age_distribution.png")
plt.close()

# Visualization 6: Monthly Income Distribution (Histogram)
plt.figure(figsize=(10, 6))
plt.hist(df_clean['MonthlyIncome'].dropna(), bins=30, color='lightgreen', edgecolor='black')
plt.title('Monthly Income Distribution', fontsize=14, fontweight='bold')
plt.xlabel('Monthly Income', fontsize=12)
plt.ylabel('Frequency', fontsize=12)
plt.tight_layout()
plt.savefig('visualizations/06_income_distribution.png', dpi=100)
print("✓ Saved: 06_income_distribution.png")
plt.close()

# Visualization 7: Correlation Heatmap
plt.figure(figsize=(12, 8))
correlation_matrix = df_clean[numeric_cols].corr()
sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0, 
            square=True, cbar_kws={'label': 'Correlation'})
plt.title('Feature Correlation Matrix', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('visualizations/07_correlation_heatmap.png', dpi=100)
print("✓ Saved: 07_correlation_heatmap.png")
plt.close()

# Visualization 8: Revolving Utilization vs Default
plt.figure(figsize=(10, 6))
revolving_data = df_clean[df_clean['RevolvingUtilizationOfUnsecuredLines'] <= 1]
plt.hist([revolving_data[revolving_data['SeriousDlqin2yrs'] == 0]['RevolvingUtilizationOfUnsecuredLines'],
          revolving_data[revolving_data['SeriousDlqin2yrs'] == 1]['RevolvingUtilizationOfUnsecuredLines']],
         bins=30, label=['No Default', 'Default'], color=['green', 'red'], alpha=0.7, edgecolor='black')
plt.title('Credit Utilization Distribution by Default Status', fontsize=14, fontweight='bold')
plt.xlabel('Revolving Utilization Ratio', fontsize=12)
plt.ylabel('Frequency', fontsize=12)
plt.legend()
plt.tight_layout()
plt.savefig('visualizations/08_credit_utilization.png', dpi=100)
print("✓ Saved: 08_credit_utilization.png")
plt.close()

# ============================================================================
# STEP 9: KEY FINDINGS AND SUMMARY
# ============================================================================

print("\n" + "=" * 80)
print("KEY FINDINGS & SUMMARY")
print("=" * 80)

total_records = len(df_clean)
default_count = (df_clean['SeriousDlqin2yrs'] == 1).sum()
default_rate = (default_count / total_records) * 100

print(f"\n✓ Total Records Analyzed: {total_records:,}")
print(f"✓ Default Cases: {default_count:,} ({default_rate:.2f}%)")
print(f"✓ Non-Default Cases: {total_records - default_count:,} ({100-default_rate:.2f}%)")

print(f"\n✓ Average Age: {df_clean['age'].mean():.1f} years")
print(f"✓ Average Monthly Income: ${df_clean['MonthlyIncome'].mean():,.0f}")
print(f"✓ Average Debt Ratio: {df_clean['DebtRatio'].mean():.2f}")

print(f"\n✓ Top Risk Factor (Correlation with Default):")
print(f"   {correlation.index[1]}: {correlation.values[1]:.4f}")

print(f"\n✓ Borrowers with Past Due Payments: {(df_clean['TotalPastDue'] > 0).sum():,}")
print(f"✓ Default Rate (with past due): {df_clean[df_clean['TotalPastDue'] > 0]['SeriousDlqin2yrs'].mean()*100:.2f}%")
print(f"✓ Default Rate (no past due): {df_clean[df_clean['TotalPastDue'] == 0]['SeriousDlqin2yrs'].mean()*100:.2f}%")

print("\n" + "=" * 80)
print("EDA ANALYSIS COMPLETE!")
print(f"Check 'visualizations' folder for 8 charts")
print("=" * 80)