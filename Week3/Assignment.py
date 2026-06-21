# IMPORT LIBRARIES
import pandas as pd
pd.set_option('display.max_columns', None)
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LinearRegression

from sklearn.model_selection import train_test_split

from sklearn.metrics import accuracy_score, confusion_matrix

from sklearn.preprocessing import LabelEncoder

# PART A
# Q1

# load dataset

df = pd.read_csv("agriculture_yield_dataset.csv")

# determine the number of rows and columns in the dataset
print("Shape:", df.shape)
print("\nNumber of rows:", df.shape[0])
print("\nNumber of columns:", df.shape[1])

# display all column names
print("\nColumn names:", df.columns)

# display the first ten records
print("\n", df.head(10))

# Q2

# check data types of each column
print("\nData types of each column:", df.dtypes)

# check whether the dataset contains missing values
# .isnull() returns true for missing and false for not missing
# .sum() adds up all the true values (since true = 1 and false = 0)
print("\nMissing values per column:", df.isnull().sum())

# Q3

# which feature has the highest mean value?
print("\nFeature with the highest mean value:", df.mean(numeric_only = True).idxmax())

# which feature has the highest standard deviation?
print("\nFeature with the highest standard deviation:", df.std(numeric_only = True).idxmax())

# PART B
# Q4

# create histograms for: rainfall_mm, temperature_c, fertilizer_kg, yield_ton_per_hectare
plt.figure(figsize = (15, 10))

plt.subplot(2, 2, 1)
plt.hist(df['rainfall_mm'], bins = 10, edgecolor = 'black', color = 'skyblue')
plt.title('Histogram of Rainfall (mm)')
plt.xlabel('Rainfall (mm)')
plt.ylabel('Frequency')

plt.subplot(2, 2, 2)
plt.hist(df['temperature_c'], bins = 10, edgecolor = 'black', color = 'salmon')
plt.title('Histogram of Temperature (c)')
plt.xlabel('Temperature (c)')
plt.ylabel('Frequency')

plt.subplot(2, 2, 3)
plt.hist(df['fertilizer_kg'], bins = 10, edgecolor = 'black', color = 'lightgreen')
plt.title('Histogram of Fertilizer (kg)')
plt.xlabel('Fertilizer (kg)')
plt.ylabel('Frequency')

plt.subplot(2, 2, 4)
plt.hist(df['yield_ton_per_hectare'], bins = 10, edgecolor = 'black', color = 'gold')
plt.title('Histogram of Yield (ton/hectare)')
plt.xlabel('Yield (ton/hectare)')
plt.ylabel('Frequency')

plt.tight_layout()
plt.show()

# 2-3 observations about these histograms:
# 1. Rainfall is broadly distributed, with the highest frequency peak occurring between 840.1mm and 930.1mm.
# 2. Temperature shows a relatively even spread, with a slight peak in frequency observed between 24.0c and 26.0c.
# 3. Fertilizer distribution is fairly uniform across its range, though a noticeable peak appears between 70.3kg and 90.2kg.
# 4. Yield exhibits a roughly normal, bell-shaped distribution, peaking centrally between 4.4 and 5.0 ton/hectare.

# Q5

# find the number of records for each crop type:
print("\nNumber of records for each crop type:", df['crop_type'].value_counts())

# create a bar plot to visualize the number of records for each crop type
plt.figure(figsize = (10, 6))
plt.bar(df['crop_type'].value_counts().index, df['crop_type'].value_counts().values, edgecolor = 'black', color = 'skyblue')
plt.title('Number of Records for Each Crop Type')
plt.xlabel('Crop Type')
plt.ylabel('Number of Records')
plt.show()

# which crop appears most frequently?
print("\nMost frequent crop:", df['crop_type'].mode()[0])

# Q6

# find the frequency of each soil type
print("\nFrequency of each soil type:", df['soil_type'].value_counts())

# create a count plot for soil_type
plt.figure(figsize = (10, 6))
plt.bar(df['soil_type'].value_counts().index, df['soil_type'].value_counts().values, edgecolor = 'black', color = 'skyblue')
plt.title('Frequency of Each Soil Type')
plt.xlabel('Soil Type')
plt.ylabel('Frequency')
plt.show()

# which soil type appears most frequently?
print("\nMost frequent soil type:", df['soil_type'].mode()[0])

# Q7

# create a histogram of yield_ton_per_hectare
plt.figure(figsize = (10, 6))
plt.hist(df['yield_ton_per_hectare'], bins = 10, edgecolor = 'black', color = 'skyblue')
plt.title('Histogram of Yield (ton/hectare)')
plt.xlabel('Yield (ton/hectare)')
plt.ylabel('Frequency')
plt.show()

# is the distribution approximately normal? 
# yes

# does the histogram show any obvious outliers?
# yes

# Q8

# create a scatter plot of rainfall (mm) versus yield (ton/hectare)
plt.figure(figsize = (10, 6))
plt.scatter(df['rainfall_mm'], df['yield_ton_per_hectare'], edgecolor = 'black', color = 'skyblue')
plt.title('Scatter Plot of Rainfall (mm) vs Yield (ton/hectare)')
plt.xlabel('Rainfall (mm)')
plt.ylabel('Yield (ton/hectare)')
plt.show()

# create a scatter plot of fertilizer (kg) versus yield (ton/hectare)
plt.figure(figsize = (10, 6))
plt.scatter(df['fertilizer_kg'], df['yield_ton_per_hectare'], edgecolor = 'black', color = 'skyblue')
plt.title('Scatter Plot of Fertilizer (kg) vs Yield (ton/hectare)')
plt.xlabel('Fertilizer (kg)')
plt.ylabel('Yield (ton/hectare)')
plt.show()

# which feature appears to have a stronger relationship with yield?
# fertilizer (kg) appears to have a stronger relationship with yield than rainfall (mm)

# Q9

# generate a correlation matrix for numerical features
print("\nCorrelation matrix of numerical features:", df.corr(numeric_only = True))

# create a heatmap
# pyrefly: ignore [missing-import]
plt.figure(figsize = (10, 6))
sns.heatmap(df.corr(numeric_only = True), annot = True, cmap = 'coolwarm', edgecolor = 'black')
plt.title('Correlation Matrix of Numerical Features')
plt.show()

# identify the top three features most correlated with crop yield
print("\nTop three features most correlated with crop yield:", df.corr(numeric_only = True)['yield_ton_per_hectare'].abs().sort_values(ascending = False)[1:4])

# Q10

# calculate the mean yield for each crop type
print("\nMean yield for each crop type:", df.groupby('crop_type')['yield_ton_per_hectare'].mean())

# calculate the mean yield for each soil type
print("\nMean yield for each soil type:", df.groupby('soil_type')['yield_ton_per_hectare'].mean())

# which crop and soil type have the highest average yield?
print("\nCrop and soil type with the highest average yield:", df.groupby(['crop_type', 'soil_type'])['yield_ton_per_hectare'].mean().idxmax())

# PART C
# Q11

# identify the categorical columns
categorical_cols = ['crop_type', 'soil_type']

# convert them into numerical form using one-hot encoding
df_encoded = pd.get_dummies(df, columns = categorical_cols)

# display the first five records of the encoded dataset
print("\nFirst five records of the encoded dataset:", df_encoded.head())

# Q12

# separate the input features (X) and target variable (y)
X = df_encoded.drop('yield_ton_per_hectare', axis = 1)
y = df_encoded['yield_ton_per_hectare']

# Specify which column is being used as the target variable
print("\nTarget variable:", y.name)

# Specify which columns are being used as the input features
print("\nInput features:", X.columns)

# PART D
# Q13

# split the dataset into training and testing sets using an 80:20 ratio
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42)

# display the shapes of the training and testing sets
print("\nShape of X_train:", X_train.shape)
print("\nShape of X_test:", X_test.shape)
print("\nShape of y_train:", y_train.shape)
print("\nShape of y_test:", y_test.shape)

# Q14

# train a Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# print the coefficients and intercept
print("\nCoefficients:", model.coef_)
print("\nIntercept:", model.intercept_)

# which feature has the highest positive coefficient?
print("\nFeature with the highest positive coefficient:", X.columns[model.coef_.argmax()])
