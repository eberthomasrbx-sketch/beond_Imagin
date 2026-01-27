# Python project
# PROJECT: Comprehensive Overview of Reliance Industries Limited and Prediction System

# AUTHORS:
#  Eber Thomas

# DATE: 
# January 2026

# PROJECT OVERVIEW-

# This project provides a comprehensive data analysis and price prediction system 
# for Reliance Industries Limited (RIL) stock data. Using historical data from 
# the year 2020, the project performs the following operations:

# 1. Data Collection: Loading historical stock data (Open, High, Low, Close, Volume).
# 2. Data Cleaning: Handling missing values (imputation), removing duplicates, 
#   and dropping irrelevant columns.
# 3. Data Analysis: Answering key analytical questions (e.g., Max/Min price, 
#   highest volume days, volatility analysis).
# 4. Machine Learning (ML): Predicting the next day's closing price using 
#   Linear Regression.
# 5. Deep Learning (DL): Predicting the next day's closing price using a 
#   Multi-Layer Perceptron (MLP) Neural Network.
# 6. Visualization: Comparing actual vs. predicted prices and model performance.

# FILES INCLUDED-
# read_data.py            : The main Python source code containing all logic 
# reliance_data.csv       : The raw dataset containing historical stock prices.
# reliance_data_cleaned.csv : (Generated) The processed dataset after cleaning.

# LIBRARIES-
# To run this project, ensure you have Python installed along with the 
# following libraries:

# pandas            (Data manipulation)
# numpy             (Numerical computations)
# matplotlib        (Graph plotting)
# seaborn           (Advanced visualization)
# scikit-learn      (Machine Learning & Neural Network models)

# You can install these using pip/pip3:
# pip/pip3 install pandas numpy matplotlib seaborn scikit-learn


# I. Showcasing the Historical stock market data of Reliance Ltd.

import pandas as pd                           #for handling data

# Load the data
df = pd.read_csv("reliance_data.csv")

# To display the whole data
print(df.head())

# Preprocessing: Convert Date to datetime format for accurate analysis
df['Date'] = pd.to_datetime(df['Date'], format='%d-%m-%Y')


# II. Data Cleaning (if any)

# 1. Load the Data
file_path = "reliance_data.csv"
print(f"Loading data from {file_path}...")
df = pd.read_csv(file_path)

# Display initial shape
print(f"Original Data Size: {df.shape}")

# Step 1: Remove Duplicates

# This removes rows that are identical across all columns
initial_rows = len(df)
df.drop_duplicates(inplace=True)
cleaned_rows = len(df)
print(f"Step 1: Removed {initial_rows - cleaned_rows} duplicate rows.")

# Step 2: Remove Unnecessary Columns

# For single-stock files, 'Symbol' and 'Series' are usually static and redundant.
# We also drop 'Trades' or 'Deliverable Volume' if you strictly only want Price/Volume analysis,
# but here we will just drop the identifiers.
cols_to_drop = ['Symbol', 'Series']

# Check if they exist before dropping to avoid errors
existing_cols_to_drop = [col for col in cols_to_drop if col in df.columns]
df.drop(columns=existing_cols_to_drop, inplace=True)
print(f"Step 2: Removed columns: {existing_cols_to_drop}")

# Step 3: Handle Missing Values

# Check for missing values
missing_count = df.isnull().sum().sum()

if missing_count > 0:
    print(f"Step 3: Found {missing_count} missing values. Filling them...")
    
    # STRATEGY: Forward Fill (ffill)
    # In stock data, if a value is missing, the previous day's value is the safest assumption.
    df.fillna(method='ffill', inplace=True)
    
    # If any remain (e.g., the very first row), backfill them
    df.fillna(method='bfill', inplace=True)
else:
    print("Step 3: No missing values found (Data is clean).")

# Step 4: Formatting (Optional but recommended)

# Ensure Date is actually a Date object, not text
if 'Date' in df.columns:
    df['Date'] = pd.to_datetime(df['Date'], format='%d-%m-%Y', errors='coerce')

# Save the Cleaned Data

output_file = "reliance_data_cleaned.csv"
df.to_csv(output_file, index=False)

print(f"\nSuccess! Cleaned data saved to: {output_file}")
print(f"Final Data Size: {df.shape}")
print(df.head())


# III. Basic Data Analysis

# Q1: Max and Min Closing Prices
max_close = df['Close'].max()
min_close = df['Close'].min()
print(f"1. Max Close: {max_close}, Min Close: {min_close}")

# Q2: Date with Highest Trading Volume
max_vol_row = df.loc[df['Volume'].idxmax()]
print(f"2. Highest Volume Date: {max_vol_row['Date'].date()} ({max_vol_row['Volume']})")

# Q3: Average Daily Trading Volume
print(f"3. Average Daily Volume: {df['Volume'].mean():.2f}")

# Q4: Highest Single Day Percentage Gain
# Formula: ((Close - Prev Close) / Prev Close) * 100
df['Daily_Return'] = ((df['Close'] - df['Prev Close']) / df['Prev Close']) * 100
max_gain_row = df.loc[df['Daily_Return'].idxmax()]
print(f"4. Highest Daily Gain Date: {max_gain_row['Date'].date()} ({max_gain_row['Daily_Return']:.2f}%)")

# Q5: Correlation between Close Price and Volume
corr = df['Close'].corr(df['Volume'])
print(f"5. Correlation (Close vs Volume): {corr:.4f}")

# Q6: Number of Bullish Days (Close > Open)
bullish_days = df[df['Close'] > df['Open']].shape[0]
print(f"6. Number of Bullish Days: {bullish_days}")

# Q7: Average Intraday Spread (High - Low)
df['Spread'] = df['High'] - df['Low']
print(f"7. Average Intraday Spread: {df['Spread'].mean():.2f}")

# Q8: Month with Highest Average Closing Price
df['Month'] = df['Date'].dt.to_period('M')
best_month = df.groupby('Month')['Close'].mean().idxmax()
print(f"8. Best Month (Avg Close): {best_month}")

# Q9: Total Turnover
print(f"9. Total Turnover: {df['Turnover'].sum()}")

# Q10: Date with Highest % Deliverable
max_del_row = df.loc[df['%Deliverble'].idxmax()]
print(f"10. Highest % Deliverable Date: {max_del_row['Date'].date()} ({max_del_row['%Deliverble']*100:.2f}%)")


# IV. Data Prediction

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor  # Built-in Neural Network
from sklearn.metrics import mean_squared_error
 
# 1. DATA LOADING & PREPROCESSING

print("Loading Data...")
try:
    # Ensure this path matches your file location
    df = pd.read_csv("reliance_data.csv")
except FileNotFoundError:
    print("Error: 'reliance_data.csv' not found. Please check the file path.")
    exit()

# Predict Next Day's Close
df['Target_Next_Close'] = df['Close'].shift(-1)
df = df.dropna()

# Features
feature_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
X = df[feature_cols].values
y = df['Target_Next_Close'].values

# Split (Shuffle=False to keep time order)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

# Scaling (Required for Neural Networks)
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 2. ELEMENTARY ML (Linear Regression)

print("\n--- Training Linear Regression ---")
lr_model = LinearRegression()
lr_model.fit(X_train_scaled, y_train)
lr_preds = lr_model.predict(X_test_scaled)
lr_rmse = np.sqrt(mean_squared_error(y_test, lr_preds))

# 3. ELEMENTARY DL (Neural Network - MLP)

print("\n--- Training Neural Network (MLP) ---")
# MLPRegressor is a "Deep Learning" model inside Scikit-Learn
dl_model = MLPRegressor(
    hidden_layer_sizes=(64, 32), # Two hidden layers
    activation='relu', 
    solver='adam', 
    max_iter=500, 
    random_state=42
)
dl_model.fit(X_train_scaled, y_train)
dl_preds = dl_model.predict(X_test_scaled)
dl_rmse = np.sqrt(mean_squared_error(y_test, dl_preds))

# 4. RESULTS

print(f"\nLinear Regression RMSE: {lr_rmse:.2f}")
print(f"Neural Network RMSE   : {dl_rmse:.2f}")

if lr_rmse < dl_rmse:
    print("Winner: Linear Regression")
else:
    print("Winner: Neural Network")

# Plotting
plt.figure(figsize=(10, 5))
plt.plot(y_test, label='Actual', color='black')
plt.plot(lr_preds, label='Linear Reg', linestyle='--', color='blue')
plt.plot(dl_preds, label='Neural Net', linestyle='--', color='red')
plt.legend()
plt.title('Prediction: ML vs DL')
plt.show()

![Project Screenshot](Image/Graphical_Analysis_Compare.png)

# V. Data Visulisation

# GRAPH 1: Line Graph – Actual vs Predicted Prices (Time Series)
# Different shape: Multi-line time-based plot

plt.figure(figsize=(12,5))
plt.plot(y_test[:100], label='Actual Price', linewidth=2)
plt.plot(lr_preds[:100], label='Linear Regression', linestyle='--')
plt.plot(dl_preds[:100], label='Neural Network', linestyle=':')
plt.title("Actual vs Predicted Prices (First 100 Days)")
plt.xlabel("Time")
plt.ylabel("Price")
plt.legend()
plt.show()

![Project Screenshot](Image/Graphical_Analysis_Compare.png)

# GRAPH 2: Bar Graph – RMSE Comparison
# Different shape: Bar chart comparison

models = ['Linear Regression', 'Neural Network']
rmse_values = [lr_rmse, dl_rmse]

plt.figure(figsize=(6,5))
plt.bar(models, rmse_values)
plt.title("RMSE Comparison of Models")
plt.ylabel("RMSE")
plt.show()

![Project Screenshot](Image/Graphical_Analysis_Compare.png)

# GRAPH 3: Histogram – Distribution of Closing Prices
# Different shape: Histogram

plt.figure(figsize=(8,5))
plt.hist(df['Close'], bins=30)
plt.title("Distribution of Closing Prices")
plt.xlabel("Closing Price")
plt.ylabel("Frequency")
plt.show()

![Project Screenshot](Image/Graphical_Analysis_Compare.png)

# GRAPH 4: Box Plot – Price Spread (Seaborn)
# Different shape: Box plot (statistical view)

plt.figure(figsize=(8,5))
sns.boxplot(data=df[['Open', 'High', 'Low', 'Close']])
plt.title("Stock Price Spread")
plt.ylabel("Price")
plt.show()

![Project Screenshot](Image/Graphical_Analysis_Compare.png)

# GRAPH 5: Scatter Plot – Volume vs Closing Price
# Different shape: Scatter plot

plt.figure(figsize=(8,5))
plt.scatter(df['Volume'], df['Close'], alpha=0.5)
plt.title("Volume vs Closing Price")
plt.xlabel("Volume")
plt.ylabel("Close Price")
plt.show()

![Project Screenshot](Image/Graphical_Analysis_Compare.png)

# GRAPH 6:Area Chart – Closing Price Over Time
plt.figure(figsize=(12,6))
plt.fill_between(df['Date'], df['Close'], color='skyblue', alpha=0.7)
plt.title("Closing Price Trend (Area Chart)")
plt.xlabel("Date")
plt.ylabel("Close Price")
plt.tight_layout()
plt.savefig("area_close_price.png")
plt.show()

![Project Screenshot](Image/Graphical_Analysis_Compare.png)

# Graph 7:Pie Chart – Average Price Contribution
avg_prices = [
    df['Open'].mean(),
    df['High'].mean(),
    df['Low'].mean(),
    df['Close'].mean()
]

labels = ['Open', 'High', 'Low', 'Close']
colors = ['gold', 'lightcoral', 'lightskyblue', 'lightgreen']

plt.figure(figsize=(7,7))
plt.pie(avg_prices, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
plt.title("Average Price Contribution (Pie Chart)")
plt.savefig("price_pie_chart.png")
plt.show()

![Project Screenshot](Image/Graphical_Analysis_Compare.png)

# Graph 8:Horizontal Bar Chart – Top 10 Highest Volumes
top_volume = df.sort_values(by='Volume', ascending=False).head(10)

plt.figure(figsize=(10,6))
plt.barh(top_volume['Date'].astype(str), top_volume['Volume'], color='purple')
plt.title("Top 10 Trading Volume Days")
plt.xlabel("Volume")
plt.ylabel("Date")
plt.tight_layout()
plt.savefig("top_volume_barh.png")
plt.show()

![Project Screenshot](Image/Graphical_Analysis_Compare.png)

# Graph 9:Violin Plot – Distribution of Closing Prices
plt.figure(figsize=(8,6))
sns.violinplot(y=df['Close'], color='orange')
plt.title("Closing Price Distribution (Violin Plot)")
plt.ylabel("Close Price")
plt.savefig("violin_close_price.png")
plt.show()

![Project Screenshot](Image/Graphical_Analysis_Compare.png)

# Graph 10:Heatmap – Correlation Between Numerical Columns
plt.figure(figsize=(8,6))
corr = df[['Open','High','Low','Close','Volume']].corr()

sns.heatmap(corr, annot=True, cmap='coolwarm', linewidths=0.5)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("correlation_heatmap.png")
plt.show()

![Project Screenshot](Image/Graphical_Analysis_Compare.png) 

