import pandas as pd
import numpy as np
import sklearn
# for creating a folder
import os
# for data preprocessing and pipeline creation
from sklearn.model_selection import train_test_split
# for converting text data in to numerical representation
from sklearn.preprocessing import LabelEncoder
# for hugging face space authentication to upload files

DATASET_PATH = "tourism_project/data/tourism.csv"

df = pd.read_csv(DATASET_PATH, on_bad_lines="skip")
print("Dataset loaded successfully.")

# creating list of category columns that are not object type
cat_cols = ["CityTier","ProdTaken","NumberOfPersonVisiting","NumberOfChildrenVisiting","PreferredPropertyStar","Passport","PitchSatisfactionScore","OwnCar"]
df[cat_cols] = df[cat_cols].astype("category")

# selecting all object datatypes and converting to category
cols = df.select_dtypes(["object"])
for i in cols.columns:
    df[i] = df[i].astype("category")

# check the dataset for updated datatypes
df.info()

#check number of null records
df.isna().sum()

# replace the missing values with median income w.r.t the customer"s designation
df["MonthlyIncome"] = df.groupby(["Designation"])["MonthlyIncome"].transform(lambda x: x.fillna(x.median()))
df["Age"] = df.groupby(["Designation"])["Age"].transform(lambda x: x.fillna(x.median()))

# create list of numerical columns
missing_numerical = df.select_dtypes(include=np.number).columns.tolist()

# remove Age and MonthlyIncome as we have already treated these columns
missing_numerical.remove("MonthlyIncome")
missing_numerical.remove("Age")

# function for replacing with the Median value of the attributes
medianFiller = lambda x: x.fillna(x.median())

# apply the function
df[missing_numerical] = df[missing_numerical].apply(medianFiller,axis=0)

#create a list of categorical columns
cat_cols =  df.select_dtypes(["category"])

#get the valuecounts
for i in cat_cols.columns:
    print(cat_cols[i].value_counts())
    print("-"*50)
    print("\n")

# treating missing values in remaining categorical variables
df["TypeofContact"] = df["TypeofContact"].fillna("Self Enquiry")
df["NumberOfChildrenVisiting"] = df["NumberOfChildrenVisiting"].fillna(1.0)
df["PreferredPropertyStar"] = df["PreferredPropertyStar"].fillna(3.0)

# Treating error in Gender Column
df.Gender = df.Gender.replace("Fe Male","Female")

# verify the update
df.Gender.value_counts()

# Data Verification: Since the data has been treated for missing values, error and also converted for categorical etc.
#----------------------------------------------------------------------------------------------------------------------

# 1.summary of numerical columns
df.describe().T

# 2.summary of categorical columns
df.describe(include="category").T
df = df.drop(columns=["Unnamed: 0"], errors="ignore")

# Customer Interaction data("PitchSatisfactionScore","ProductPitched","NumberOfFollowups","DurationOfPitch") is not relevant for our analysis and we will ignore.
# Also CustomerID column is not required
#----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# split the columns in Dependent and Independent Set

# 1....Split into X (features) and y (target)
X = df.drop(["CustomerID","ProdTaken","PitchSatisfactionScore","ProductPitched","NumberOfFollowups","DurationOfPitch"],axis=1)
y = df["ProdTaken"]

# 3....Perform train-test split, use stratify to maintain the original distribution of Dependent variable as of original set
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4....creating a list of column names
feature_names = Xtrain.columns.to_list()
print("Feature Names:")
print(feature_names)

Xtrain.to_csv("Xtrain.csv",index=False)
Xtest.to_csv("Xtest.csv",index=False)
ytrain.to_csv("ytrain.csv",index=False)
ytest.to_csv("ytest.csv",index=False)
