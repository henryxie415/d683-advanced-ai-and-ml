import os
import pandas as pd
import kagglehub

path = kagglehub.dataset_download(
    "architsharma01/loan-approval-prediction-dataset"
)

# List files to see what's inside
print(os.listdir(path))

# Load the CSV (adjust filename if needed)
df = pd.read_csv(os.path.join(path, "loan_approval_dataset.csv"))

print(df.head())