import pandas as pd

RAW_PATH = "tourism_project/data/tourism.csv"


df = pd.read_csv(RAW_PATH)
EXPECTED_COLUMNS = [
    "CustomerID",
    "ProdTaken",
    "Age",
    "TypeofContact",
    "CityTier",
    "DurationOfPitch",
    "Occupation",
    "Gender",
    "NumberOfPersonVisiting",
    "NumberOfFollowups",
    "ProductPitched",
    "PreferredPropertyStar",
    "MaritalStatus",
    "NumberOfTrips",
    "Passport",
    "PitchSatisfactionScore",
    "OwnCar",
    "NumberOfChildrenVisiting",
    "Designation",
    "MonthlyIncome"
]

missing_columns = [
        col for col in EXPECTED_COLUMNS
        if col not in df.columns
    ]

if missing_columns:
        print(f"Missing columns: {missing_columns}")
        raise ValueError(
            f"Data validation failed. Missing columns: {missing_columns}"
        )
else:
        print("Column validation successful.")
        print("All expected columns are present.")

# Data shape
print("Data Shape:", df.shape)

# Total rows and columns
print("Number of Rows:", df.shape[0])
print("Number of Columns:", df.shape[1])

# Missing / Null values by column
print("\nMissing Values:")
print(df.isnull().sum())

# Target column preview
print("Target column preview (ProdTaken):")
print(df["ProdTaken"].describe())
