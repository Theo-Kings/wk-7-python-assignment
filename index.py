# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Task 1: Load and Explore the Dataset

try:
    # Load the dataset
    df = pd.read_csv('Iris.csv')

    # Display the first few rows
    print("First 5 rows of the dataset:")
    print(df.head())

    # Check for missing values
    print("\nMissing values in each column:")
    print(df.isnull().sum())

    # Display dataset information
    print("\nDataset Information:")
    df.info()

    # Clean the dataset by removing rows with missing values
    df.dropna(inplace=True)

except FileNotFoundError:
    print("The dataset file 'Iris.csv' was not found. Please ensure the file is in the correct directory.")

# Task 2: Basic Data Analysis

# Compute basic statistics
print("\nBasic Statistics:")
print(df.describe())

# Group by species and compute mean of numerical columns
print("\nMean of numerical columns grouped by species:")
print(df.groupby('Species').mean())

# Task 3: Data Visualization

# Set the style for seaborn
sns.set(style="whitegrid")

# Line chart: Sepal length over index
plt.figure(figsize=(10, 6))
plt.plot(df['SepalLengthCm'], label='Sepal Length')
plt.title('Sepal Length Over Index')
plt.xlabel('Index')
plt.ylabel('Sepal Length (cm)')
plt.legend()
plt.show()

# Bar chart: Average petal length by species
plt.figure(figsize=(10, 6))
sns.barplot(x='Species', y='PetalLengthCm', data=df, palette='muted')
plt.title('Average Petal Length by Species')
plt.xlabel('Species')
plt.ylabel('Average Petal Length (cm)')
plt.show()

# Histogram: Distribution of sepal width
plt.figure(figsize=(10, 6))
plt.hist(df['SepalWidthCm'], bins=10, color='skyblue', edgecolor='black')
plt.title('Distribution of Sepal Width')
plt.xlabel('Sepal Width (cm)')
plt.ylabel('Frequency')
plt.show()

# Scatter plot: Petal length vs petal width
plt.figure(figsize=(10, 6))
sns.scatterplot(x='PetalLengthCm', y='PetalWidthCm', hue='Species', data=df, palette='deep')
plt.title('Petal Length vs Petal Width')
plt.xlabel('Petal Length (cm)')
plt.ylabel('Petal Width (cm)')
plt.legend(title='Species')
plt.show()
