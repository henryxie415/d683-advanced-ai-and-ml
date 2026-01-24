import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier as GBC
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import recall_score, precision_score, accuracy_score, f1_score

#reading the dataset into the variable
data = pd.read_csv('loan_approval_dataset.csv')

#copying over the dataset to avoid and direct modifications
df = data.copy()

#strip the leading space from the column names
df.columns = df.columns.str.strip()

#drop the column loan_id as it does not contribute anything meaningful to loan status
df = df.drop(columns=['loan_id'])

#checking the first 5 rowa to ensure dataset was transferred over properly
df.head()

#checking the number of columns and rows to make sure the entirety of the dataset was accounted for
df.shape

#looking at the count to see if there are any blank values
print(df.describe())


#B1 (check)
#delete duplicate values
df = df.drop_duplicates()
print(df.shape)

#delete null values
for x in df.columns:
    print("Number of Null Values in column %s = %d" % (x, df[x].isnull().sum()))

#split the data first before standardizing and dropping values
train_df, test_df = train_test_split(df, test_size=0.25, random_state=42)
x_train = train_df.drop(columns=['loan_status'])
y_train = train_df['loan_status']
x_test = test_df.drop(columns=['loan_status'])
y_test = test_df['loan_status']

#One hot encoding for education and self employed
encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
ohe_cols = ['education', 'self_employed']
encoder.fit(x_train[ohe_cols])

x_train_encoded = encoder.transform(x_train[ohe_cols])
x_test_encoded = encoder.transform(x_test[ohe_cols])

x_train_numerical = x_train.drop(columns=ohe_cols)
x_test_numerical = x_test.drop(columns=ohe_cols)

x_train_encoded_df = pd.DataFrame(x_train_encoded, columns=encoder.get_feature_names_out(ohe_cols))
x_test_encoded_df = pd.DataFrame(x_test_encoded, columns=encoder.get_feature_names_out(ohe_cols))

x_train_numerical = x_train_numerical.reset_index(drop=True)
x_test_numerical = x_test_numerical.reset_index(drop=True)

x_train_final = pd.concat([x_train_numerical, x_train_encoded_df], axis=1)
x_test_final = pd.concat([x_test_numerical, x_test_encoded_df], axis=1)

print(x_train_final.columns)
print(x_test_final.head(5))


#Drop outliers from training and test dataset (check by using the IQR method)
outlier_summary = {}
numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns

for col in numeric_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    outliers = df[(df[col] < lower) | (df[col] > upper)]
    print(f"{col}: {len(outliers)} outliers")


#B2
#instantiate the gradient boosting model
model = GBC()

#B3
#fit training data to the model
model.fit(x_train_final, y_train)
yhat = model.predict(x_test_final)


#B4
#create evaluation metrics (accuracy, precision, recall, F1)
accuracy_score(yhat, y_test, average='micro')
accuracy_score(yhat, y_test, average='macro', zero_division=np.nan)

precision_score(yhat, y_test, average='micro')
precision_score(yhat, y_test, average='macro', zero_division=np.nan)

recall_score(yhat, y_test, average='micro')
recall_score(yhat, y_test, average='macro', zero_division=np.nan)

f1_score(yhat, y_test, average='micro')
f1_score(yhat, y_test, average='macro', zero_division=np.nan)

#B5
#grid serarch cross validation method

#B6
#tune hyperparameters

#print out the final evaluation metrics