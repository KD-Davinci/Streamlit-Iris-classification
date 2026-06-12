import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

#Step 1 
# read the dataset
df = pd.read_csv('iris 3.csv')

#Step 2 
# display the first 5 rows of the dataset
print (df.head())

#display columns names
print(df.columns)

#display Shape 
print(df.shape)

#display uniquie values from column variety
print(df['variety'].unique())

#step 3 - data cleaning
#check for missing values
print(df.isnull().sum())

#step 4 - data preprocessing
# replace ["Setosa": 0, "Versicolor":1, "Virginica":2]
df['target'] = df['variety'].map({'Setosa': 0, 'Versicolor': 1, 'Virginica': 2})

# decide input and output features
X = df.drop(['variety', 'target'], axis=1)
y = df['target']

#print('Input features (X):',X.columns)
#print('Output feature (y):',y.head())

#Apply standadrd Scaler.
SS = StandardScaler()
X_ss = SS.fit_transform(X)

#step 5 - Split data set
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X_ss, y, test_size=0.20, random_state=123)

#Step 6 - Apply classification alogaritm 
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score 

RFC = RandomForestClassifier()
RFC.fit(X_train, y_train)

#evaluation
print("\n\n Accuracy Score:", accuracy_score(y_test, RFC.predict(X_test)))

#Save Model and Scaler using pickle
import pickle
pickle.dump(RFC, open('model.pkl', 'wb'))
pickle.dump(SS, open('scaler.pkl', 'wb'))