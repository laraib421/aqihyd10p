import json

# Load the notebook
with open('notebooks/eda_analysis.ipynb', 'r') as f:
    nb = json.load(f)

# New cells to add
new_cells = [
    {
        'cell_type': 'markdown',
        'metadata': {},
        'source': ['## 7. Data Quality Checks']
    },
    {
        'cell_type': 'code',
        'execution_count': None,
        'metadata': {},
        'outputs': [],
        'source': [
            '### Check for Duplicates\n',
            'print(f"Number of duplicate rows: {df.duplicated().sum()}")\n',
            '\n',
            '### Data Types\n',
            'print("Data Types:")\n',
            'print(df.dtypes)\n',
            '\n',
            '### Missing Values Analysis\n',
            'missing_values = df.isnull().sum()\n',
            'print("Missing Values per Column:")\n',
            'print(missing_values[missing_values > 0])\n',
            '\n',
            'plt.figure(figsize=(10, 6))\n',
            'missing_values[missing_values > 0].plot(kind="bar", color="skyblue")\n',
            'plt.title("Missing Values per Column")\n',
            'plt.ylabel("Count")\n',
            'plt.show()'
        ]
    },
    {
        'cell_type': 'markdown',
        'metadata': {},
        'source': ['## 8. Outlier Detection']
    },
    {
        'cell_type': 'code',
        'execution_count': None,
        'metadata': {},
        'outputs': [],
        'source': [
            '### Boxplots for Numeric Features\n',
            'numeric_cols = df.select_dtypes(include=[np.number]).columns\n',
            'plt.figure(figsize=(15, 10))\n',
            'for i, col in enumerate(numeric_cols):\n',
            '    plt.subplot(len(numeric_cols)//3 + 1, 3, i+1)\n',
            '    sns.boxplot(y=df[col])\n',
            '    plt.title(f"Boxplot of {col}")\n',
            'plt.tight_layout()\n',
            'plt.show()'
        ]
    },
    {
        'cell_type': 'markdown',
        'metadata': {},
        'source': ['## 9. Feature Distributions']
    },
    {
        'cell_type': 'code',
        'execution_count': None,
        'metadata': {},
        'outputs': [],
        'source': [
            '### Histograms for All Features\n',
            'plt.figure(figsize=(15, 10))\n',
            'for i, col in enumerate(numeric_cols):\n',
            '    plt.subplot(len(numeric_cols)//3 + 1, 3, i+1)\n',
            '    sns.histplot(df[col], kde=True)\n',
            '    plt.title(f"Distribution of {col}")\n',
            'plt.tight_layout()\n',
            'plt.show()'
        ]
    },
    {
        'cell_type': 'markdown',
        'metadata': {},
        'source': ['## 10. Correlations with Target (PM2.5)']
    },
    {
        'cell_type': 'code',
        'execution_count': None,
        'metadata': {},
        'outputs': [],
        'source': [
            '### Correlation Matrix Focused on PM2.5\n',
            'corr_with_pm25 = numeric_df.corr()["pm2_5"].sort_values(ascending=False)\n',
            'print("Correlations with PM2.5:")\n',
            'print(corr_with_pm25)\n',
            '\n',
            'plt.figure(figsize=(10, 6))\n',
            'corr_with_pm25.drop("pm2_5").plot(kind="bar", color="coral")\n',
            'plt.title("Correlations with PM2.5")\n',
            'plt.ylabel("Correlation Coefficient")\n',
            'plt.show()'
        ]
    },
    {
        'cell_type': 'markdown',
        'metadata': {},
        'source': ['## 11. Time Series Analysis']
    },
    {
        'cell_type': 'code',
        'execution_count': None,
        'metadata': {},
        'outputs': [],
        'source': [
            '### Time Series Plots for Key Pollutants\n',
            'key_pollutants = ["pm2_5", "pm10", "carbon_monoxide", "nitrogen_dioxide", "ozone", "sulphur_dioxide"]\n',
            'df_sorted = df.sort_values("timestamp")\n',
            '\n',
            'plt.figure(figsize=(15, 10))\n',
            'for i, pollutant in enumerate(key_pollutants):\n',
            '    plt.subplot(len(key_pollutants)//2 + 1, 2, i+1)\n',
            '    plt.plot(df_sorted["timestamp"], df_sorted[pollutant], label=pollutant)\n',
            '    plt.title(f"Time Series of {pollutant}")\n',
            '    plt.xlabel("Timestamp")\n',
            '    plt.ylabel(pollutant)\n',
            '    plt.xticks(rotation=45)\n',
            'plt.tight_layout()\n',
            'plt.show()'
        ]
    },
    {
        'cell_type': 'markdown',
        'metadata': {},
        'source': ['## 12. Lag Analysis']
    },
    {
        'cell_type': 'code',
        'execution_count': None,
        'metadata': {},
        'outputs': [],
        'source': [
            '### Plot Lags vs PM2.5\n',
            'lag_cols = ["lag1", "lag2", "lag3"]\n',
            'plt.figure(figsize=(15, 5))\n',
            'for i, lag in enumerate(lag_cols):\n',
            '    plt.subplot(1, 3, i+1)\n',
            '    sns.scatterplot(data=df, x=lag, y="pm2_5", alpha=0.5)\n',
            '    plt.title(f"{lag} vs PM2.5")\n',
            'plt.tight_layout()\n',
            'plt.show()'
        ]
    },
    {
        'cell_type': 'markdown',
        'metadata': {},
        'source': ['## 13. Seasonal Patterns']
    },
    {
        'cell_type': 'code',
        'execution_count': None,
        'metadata': {},
        'outputs': [],
        'source': [
            '### AQI by Month\n',
            'plt.figure(figsize=(10, 6))\n',
            'monthly_avg = df.groupby("month")["aqi"].mean()\n',
            'sns.barplot(x=monthly_avg.index, y=monthly_avg.values, palette="viridis")\n',
            'plt.title("Average AQI by Month")\n',
            'plt.xlabel("Month")\n',
            'plt.ylabel("Mean AQI")\n',
            'plt.show()\n',
            '\n',
            '### AQI by Day of Week\n',
            'plt.figure(figsize=(10, 6))\n',
            'weekly_avg = df.groupby("day_of_week")["aqi"].mean()\n',
            'sns.barplot(x=weekly_avg.index, y=weekly_avg.values, palette="plasma")\n',
            'plt.title("Average AQI by Day of Week")\n',
            'plt.xlabel("Day of Week (0=Monday)")\n',
            'plt.ylabel("Mean AQI")\n',
            'plt.show()'
        ]
    }
]

# Append new cells
nb['cells'].extend(new_cells)

# Save the notebook
with open('notebooks/eda_analysis.ipynb', 'w') as f:
    json.dump(nb, f, indent=1)
