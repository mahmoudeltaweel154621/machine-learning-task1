import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer, KNNImputer

# Load Real Dataset (Titanic) 
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)

print("--- Original Dataset Preview ---")
print(df[['Name', 'Sex', 'Age', 'Embarked']].head(), "\n")

# Task1,2 Encode Categorical Column and Re-insert 
# We will encode 'Sex' (male/female)
def encode_at_position(df, column_to_encode):
    # 1. Get original position
    pos = df.columns.get_loc(column_to_encode)
    
    # 2. Perform One-Hot Encoding
    encoder = OneHotEncoder(sparse_output=False)
    encoded_array = encoder.fit_transform(df[[column_to_encode]])
    encoded_cols = encoder.get_feature_names_out([column_to_encode])
    
    # Create a temporary DataFrame for encoded data
    encoded_df = pd.DataFrame(encoded_array, columns=encoded_cols, index=df.index)
    
    # 3. Remove original and Insert at the same spot
    df_temp = df.drop(columns=[column_to_encode])
    
    # Split the dataframe and sandwich the new columns
    new_df = pd.concat([df_temp.iloc[:, :pos], encoded_df, df_temp.iloc[:, pos:]], axis=1)
    return new_df

df = encode_at_position(df, 'Sex')
print("--- After Encoding 'Sex' ---")
print(df.head(3), "\n")


# TASK 3: Analysis of Missing Values
def analyze_missing_data(df):
    total_missing = df.isnull().sum()
    percent_missing = (df.isnull().sum() / len(df)) * 100
    
    analysis = pd.DataFrame({
        'Missing Count': total_missing,
        'Percentage (%)': percent_missing
    }).sort_values(by='Percentage (%)', ascending=False)
    
    return analysis

missing_report = analyze_missing_data(df)
print("--- Missing Value Analysis ---")
print(missing_report[missing_report['Missing Count'] > 0], "\n")


# TASK 4: Imputation Logic  

# 1. Imputing 'Embarked' (Categorical)
# We add .ravel() to convert the 2D output back to 1D
emb_imputer = SimpleImputer(strategy='most_frequent')
df['Embarked'] = emb_imputer.fit_transform(df[['Embarked']]).ravel()

# 2. Imputing 'Age' (Numerical) using KNN
# This part usually works fine because we are assigning to multiple columns at once
numeric_data = df.select_dtypes(include=[np.number])
knn = KNNImputer(n_neighbors=5)
df[numeric_data.columns] = knn.fit_transform(numeric_data)

print("--- Final Check for Missing Values ---")
print(df[['Age', 'Embarked']].isnull().sum())
