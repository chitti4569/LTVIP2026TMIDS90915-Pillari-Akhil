import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')

df = pd.read_csv('dataset/measures_v2.csv')
df_test = pd.read_csv('dataset/measures_v2.csv')
print(df.head())

plt.figure(figsize=(15,6))
df['profile_id'].value_counts().sort_values().plot(kind='bar')
plt.show()

print(df.columns)

import matplotlib.pyplot as plt
import seaborn as sns
for col in df.columns:
    plt.figure(figsize=(6, 4))
    sns.histplot(df[col], kde=True, color='g')  # distplot is deprecated
    plt.axvline(df[col].mean(), color='r', linestyle='--', label='Mean')
    sns.boxplot(x=df[col], color='y')
    plt.title(f'Distribution of {col}')
    plt.legend()
    plt.show()

import matplotlib.pyplot as plt
import seaborn as sns
fig, axes = plt.subplots(2, 4, figsize=(20, 8))
sns.scatterplot(x=df['ambient'], y=df['pm'], ax=axes[0,0])
sns.scatterplot(x=df['coolant'], y=df['pm'], ax=axes[0,1])
sns.scatterplot(x=df['motor_speed'], y=df['pm'], ax=axes[0,2])
sns.scatterplot(x=df['i_d'], y=df['pm'], ax=axes[0,3])
sns.scatterplot(x=df['u_q'], y=df['pm'], ax=axes[1,0])
sns.scatterplot(x=df['u_d'], y=df['pm'], ax=axes[1,1])
sns.scatterplot(x=df['i_q'], y=df['pm'], ax=axes[1,2])
axes[1,3].axis('off')  # Empty last subplot
plt.tight_layout()
plt.show()

plt.figure(figsize=(14,7))
sns.heatmap(df.corr(), annot=True)
plt.show()

plt.figure(figsize=(20,5))
df[df['profile_id'] == 20]['stator_yoke'].plot(label='stator yoke')
df[df['profile_id'] == 20]['stator_tooth'].plot(label='stator tooth')
df[df['profile_id'] == 20]['stator_winding'].plot(label='stator winding')
plt.legend()
plt.show()

df.drop('profile_id', axis = 1, inplace=True)
df_test.drop('profile_id', axis = 1, inplace=True)

df.info()

print(df.describe())

print(df.head())

df = df.drop(['stator_yoke', 'stator_tooth', 'stator_winding', 'torque'], axis=1)

print(df.isnull().sum())

from sklearn.preprocessing import MinMaxScaler
from IPython.display import display
import pandas as pd
feature_cols = ['ambient', 'coolant', 'u_d', 'u_q', 'motor_speed', 'i_d', 'i_q']
X = df[feature_cols]
X_df_test = df_test[feature_cols]
mm = MinMaxScaler()
X = mm.fit_transform(X)
X_df_test = mm.transform(X_df_test)
y = df['pm']
y_df_test = df_test['pm']
X = pd.DataFrame(X, columns=feature_cols)
X_df_test = pd.DataFrame(X_df_test, columns=feature_cols)
y.reset_index(drop=True, inplace=True)
y_df_test.reset_index(drop=True, inplace=True)
print("Training Features (First 5 Rows)")
print(X.head())
print("\nTest Features (First 5 Rows)")
print(X_df_test.head())
print("\nTraining Target (First 5 Rows)")
print(y.head())
print("\nShapes")
print("X:", X.shape)
print("X_test:", X_df_test.shape)
print("y:", y.shape)
print("y_test:", y_df_test.shape)
display(X_df_test.head())

import joblib
joblib.dump(mm, 'transform.save')

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=3
)

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
lr = LinearRegression()
dr = DecisionTreeRegressor()
lr.fit(X_train, y_train)
dr.fit(X_train, y_train)
p1 = lr.predict(X_test)
p2 = dr.predict(X_test)

from sklearn import metrics
print(metrics.r2_score(y_test, p1))
print(metrics.r2_score(y_test, p2))

from sklearn.metrics import mean_squared_error
print(mean_squared_error(y_test, p1))

import joblib
joblib.dump(dr," model.save")
