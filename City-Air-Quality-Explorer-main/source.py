import pandas as pd
import matplotlib.pyplot as plt
import os

# ==========================
# Create Output Folder
# ==========================
os.makedirs("charts", exist_ok=True)

# ==========================
# Load Dataset
# ==========================
df = pd.read_csv("air_quality.csv")

print("\nDataset Shape:")
print(df.shape)

# ==========================
# Convert Datetime
# ==========================
df['Datetime'] = pd.to_datetime(df['Datetime'])

# ==========================
# Select City
# ==========================
city_df = df[df['City'] == 'Delhi'].copy()

print("\nDelhi Dataset Shape:")
print(city_df.shape)

# ==========================
# Remove Duplicates
# ==========================
print("\nDuplicate Rows:", city_df.duplicated().sum())

city_df = city_df.drop_duplicates()

# ==========================
# Feature Engineering
# ==========================
city_df['Hour'] = city_df['Datetime'].dt.hour
city_df['Month'] = city_df['Datetime'].dt.month_name()
city_df['Weekday'] = city_df['Datetime'].dt.day_name()

# ==========================
# Save Clean Dataset
# ==========================
city_df.to_csv(
    "cleaned_air_quality.csv",
    index=False
)

print("\nCleaned dataset saved.")

# ==========================
# Month Order
# ==========================
month_order = [
    'January','February','March',
    'April','May','June',
    'July','August','September',
    'October','November','December'
]

# ==========================
# Monthly AQI Analysis
# ==========================
monthly_aqi = city_df.groupby('Month')['AQI'].mean()
monthly_aqi = monthly_aqi.reindex(month_order)

print("\nAverage AQI by Month")
print(monthly_aqi)

plt.figure(figsize=(12,6))
monthly_aqi.plot(kind='bar')

plt.title("Delhi Average AQI by Month")
plt.xlabel("Month")
plt.ylabel("AQI")
plt.grid(True)

plt.tight_layout()
plt.savefig(
    "charts/monthly_aqi.png",
    dpi=300,
    bbox_inches='tight'
)

plt.show()

# ==========================
# Hourly AQI Analysis
# ==========================
hourly_aqi = city_df.groupby('Hour')['AQI'].mean()

print("\nAverage AQI by Hour")
print(hourly_aqi)

plt.figure(figsize=(12,6))

plt.plot(
    hourly_aqi.index,
    hourly_aqi.values,
    marker='o'
)

plt.title("Average AQI by Hour")
plt.xlabel("Hour")
plt.ylabel("AQI")
plt.grid(True)

plt.tight_layout()
plt.savefig(
    "charts/hourly_aqi.png",
    dpi=300,
    bbox_inches='tight'
)

plt.show()

# ==========================
# Weekday AQI Analysis
# ==========================
weekday_order = [
    'Monday',
    'Tuesday',
    'Wednesday',
    'Thursday',
    'Friday',
    'Saturday',
    'Sunday'
]

weekday_aqi = city_df.groupby('Weekday')['AQI'].mean()
weekday_aqi = weekday_aqi.reindex(weekday_order)

print("\nAverage AQI by Weekday")
print(weekday_aqi)

plt.figure(figsize=(10,5))

weekday_aqi.plot(kind='bar')

plt.title("Average AQI by Weekday")
plt.xlabel("Weekday")
plt.ylabel("AQI")

plt.tight_layout()
plt.savefig(
    "charts/weekday_aqi.png",
    dpi=300,
    bbox_inches='tight'
)

plt.show()

# ==========================
# Daily AQI Trend
# ==========================
daily_aqi = city_df.resample(
    'D',
    on='Datetime'
)['AQI'].mean()

plt.figure(figsize=(14,6))

plt.plot(daily_aqi)

plt.title("Delhi Daily AQI Trend")
plt.xlabel("Date")
plt.ylabel("AQI")
plt.grid(True)

plt.tight_layout()
plt.savefig(
    "charts/daily_trend.png",
    dpi=300,
    bbox_inches='tight'
)

plt.show()

# ==========================
# 7-Day Rolling Average
# ==========================
rolling = daily_aqi.rolling(7).mean()

plt.figure(figsize=(14,6))

plt.plot(
    daily_aqi,
    label='Daily AQI'
)

plt.plot(
    rolling,
    label='7-Day Average'
)

plt.legend()

plt.title("Delhi AQI Trend with 7-Day Rolling Average")
plt.xlabel("Date")
plt.ylabel("AQI")

plt.tight_layout()
plt.savefig(
    "charts/rolling_average.png",
    dpi=300,
    bbox_inches='tight'
)

plt.show()

# ==========================
# Heatmap
# ==========================
pivot = city_df.pivot_table(
    values='AQI',
    index='Weekday',
    columns='Hour',
    aggfunc='mean'
)

pivot = pivot.reindex(weekday_order)

plt.figure(figsize=(12,6))

plt.imshow(
    pivot,
    aspect='auto'
)

plt.colorbar(label='AQI')

plt.xticks(
    range(len(pivot.columns)),
    pivot.columns
)

plt.yticks(
    range(len(pivot.index)),
    pivot.index
)

plt.title("Hour vs Weekday AQI Heatmap")
plt.xlabel("Hour")
plt.ylabel("Weekday")

plt.tight_layout()
plt.savefig(
    "charts/heatmap.png",
    dpi=300,
    bbox_inches='tight'
)

plt.show()

# ==========================
# Summary
# ==========================
print("\nProject Completed Successfully!")
print("Cleaned Dataset Saved: cleaned_air_quality.csv")
print("Charts Saved in charts/ folder")