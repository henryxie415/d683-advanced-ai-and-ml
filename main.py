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
#check the shape of the data to confirm if there were any duplicate values
print(df.shape)

#delete null values by looping through the values in each column
for x in df.columns:
    print("Number of Null Values in column %s = %d" % (x, df[x].isnull().sum()))

#split the data first before standardizing and dropping values
#splitting the data 75% training to 25% real to have model understand general patterns before seeing the test data
#random state is 42 to keep numbers consistent throughout
train_df, test_df = train_test_split(df, test_size=0.25, random_state=42)

#x axis keeps everything but target variable
x_train = train_df.drop(columns=['loan_status'])
y_train = train_df['loan_status']

#y axis is only the target varaiable which is the laon status
x_test = test_df.drop(columns=['loan_status'])
y_test = test_df['loan_status']

#One hot encoding for education and self employed
#ignores any unseen categories and returns a numpy array
encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)

#choosing the columns with categorical variables to be changed to numerical variables
ohe_cols = ['education', 'self_employed']

#fit the encoder with the chosen columns
encoder.fit(x_train[ohe_cols])

#transforms the training and test data into having binary columns
x_train_encoded = encoder.transform(x_train[ohe_cols])
x_test_encoded = encoder.transform(x_test[ohe_cols])

#removes the original categorical columns to not have duplicate information
x_train_numerical = x_train.drop(columns=ohe_cols)
x_test_numerical = x_test.drop(columns=ohe_cols)

#convert the encoded arrays back to dataframes
#assign the column names to that data frame
x_train_encoded_df = pd.DataFrame(x_train_encoded, columns=encoder.get_feature_names_out(ohe_cols))
x_test_encoded_df = pd.DataFrame(x_test_encoded, columns=encoder.get_feature_names_out(ohe_cols))

#reset the indices before concatenation to preserve original row indices
#prevents the old index from becoming a new column
x_train_numerical = x_train_numerical.reset_index(drop=True)
x_test_numerical = x_test_numerical.reset_index(drop=True)

#concantenates the numeric and encoded categorical features side by side
x_train_final = pd.concat([x_train_numerical, x_train_encoded_df], axis=1)
x_test_final = pd.concat([x_test_numerical, x_test_encoded_df], axis=1)

#check to see that the columns were converted correctly and that all binary columns are present
print(x_train_final.columns)
print(x_test_final.head(5))


#Drop outliers from training and test dataset (check by using the IQR method)
#create a set for the outliers
outlier_summary = {}

#select columns that dont have strings
numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns

#create a loop that goes through the selected columns to check for outliers based on IQR
for col in numeric_cols:
    #Q1 (25th percentile) is the lower middle
    Q1 = df[col].quantile(0.25)
    #Q3 (75th percentile) is the upper midle
    Q3 = df[col].quantile(0.75)
    #IQR is the spread of the middle 50%
    IQR = Q3 - Q1
    #values below upper is unusallu small
    lower = Q1 - 1.5 * IQR
    #values above upper is unusually large
    upper = Q3 + 1.5 * IQR
    #contains the outliers if any values from the columns are lower or higher than values described
    outliers = df[(df[col] < lower) | (df[col] > upper)]
    #print to see how many outliers in each column
    print(f"{col}: {len(outliers)} outliers")


#B2 (check)
#instantiate the gradient boosting model
model = GBC()

#B3 (check)
#fit training data to the model
model.fit(x_train_final, y_train)

#have the model predict target variable based on the test data
yhat = model.predict(x_test_final)


#B4 (check)
#create evaluation metrics (accuracy, precision, recall, F1)

#tests to see the correct predictions over the total predictions
accuracy_score(y_test, yhat)

#precision takes true positives over the sum of true positive and false positives
#micro pools all classes together and influenced by majority class
precision_score(y_test, yhat, average='micro')
#macro copmutes the precision per class and then takes the average
#if the class has no predicted positives then precision would be 0/0 and return NaN
precision_score(y_test, yhat, average='macro', zero_division=np.nan)

#recall is the true positives over the sum of true positives and false negatives
#micro is dominated by majority class
recall_score(y_test, yhat, average='micro')
#macro measures how well each class is detected
recall_score(y_test, yhat, average='macro', zero_division=np.nan)

#f1 measures the balance between precision and recall
f1_score(y_test, yhat, average='micro')
f1_score(y_test, yhat, average='macro', zero_division=np.nan)

#B5
#grid serarch cross validation method
#instantiate a new classifier model
grad_boost_classifier = GBC()
#develop a hyperparameter grid to test out different combinations
hyperParameterGrid = {
    'n_estimators': [25, 50, 100],
    'max_depth': [None, 5, 10],
    'min_samples_split': [2, 5, 7],
    'min_samples_leaf': [1, 3, 5]
}
#use grid search cv to test out the differnt combinations
#cv =5 used to have a 5 fold cross validation and enough folds to get reliable performance estimate
grad_boost_grid = GridSearchCV(estimator=grad_boost_classifier, param_grid= hyperParameterGrid, cv=5)

#fit the data on the model with grid search
grad_boost_grid.fit(x_train_final, y_train)
#print out the best parameters for the model
print("Best Parameters: ", grad_boost_grid.best_params_)

#use the model to predict the target feature from the test data
yHat = grad_boost_grid.predict(x_test_final)

#tests to see the correct predictions over the total predictions
score1 = accuracy_score(y_test, yHat)
print(f'Accuracy score: ', score1)

#precision takes true positives over the sum of true positive and false positives
#micro pools all classes together and influenced by majority class
score2 = precision_score(y_test, yHat, average='micro')
print(f'Precision score (micro): ', score2)

#macro copmutes the precision per class and then takes the average
#if the class has no predicted positives then precision would be 0/0 and return NaN
score3 = precision_score(y_test, yHat, average='macro', zero_division=np.nan)
print(f'Precision score (macro): ', score3)

#recall is the true positives over the sum of true positives and false negatives
#micro is dominated by majority class
score4 = recall_score(y_test, yHat, average='micro')
print(f'Recall score (micro): ', score4)

#macro measures how well each class is detected
score5 = recall_score(y_test, yHat, average='macro', zero_division=np.nan)
print(f'Recall score (macro): ', score5)

#f1 measures the balance between precision and recall
score6 = f1_score(y_test, yHat, average='micro')
print(f'f1 score (micro): ', score6)
score7 = f1_score(y_test, yHat, average='macro', zero_division=np.nan)
print(f'f1 score (macro): ', score7)

#B6
#tune hyperparameters

#contain the best paramters in a variable
best_params = grad_boost_grid.best_params_

#tune the max depth to None based on grid search
best_params['max_depth'] = None

#tune the min_samples_leaf to 3 based on grid search
best_params['min_samples_leaf'] = 3

#tune the min_samples_split to 5 based on grid search
best_params['min_samples_split'] = 5

#tune the n_estimators to 100 based on grid search
best_params['n_estimators'] = 100

#alter the classifier model with the tuned hyper parameters
grad_boost_grid_reg1 = GBC(**best_params)

#fit the tuned model with the training data
grad_boost_grid_reg1.fit(x_train_final, y_train)

#have the trained and tuned model predict target value based on the unseen preprocessed test data
yHat = grad_boost_grid_reg1.predict(x_test_final)

#tests to see the correct predictions over the total predictions
score1 = accuracy_score(y_test, yHat)
print(f'Accuracy score: ', score1)

#precision takes true positives over the sum of true positive and false positives
#micro pools all classes together and influenced by majority class
score2 = precision_score(yHat, y_test, average='micro')
print(f'Precision score (micro): ', score2)

#macro copmutes the precision per class and then takes the average
#if the class has no predicted positives then precision would be 0/0 and return NaN
score3 = precision_score(yHat, y_test, average='macro', zero_division=np.nan)
print(f'Precision score (macro): ', score3)

#recall is the true positives over the sum of true positives and false negatives
#micro is dominated by majority class
score4 = recall_score(yHat, y_test, average='micro')
print(f'Recall score (micro): ', score4)

#macro measures how well each class is detected
score5 = recall_score(yHat, y_test, average='macro', zero_division=np.nan)
print(f'Recall score (macro): ', score5)

#f1 measures the balance between precision and recall
score6 = f1_score(yHat, y_test, average='micro')
print(f'f1 score (micro): ', score6)
score7 = f1_score(yHat, y_test, average='macro', zero_division=np.nan)
print(f'f1 score (macro): ', score7)

