import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv(r'C:\Users\tejas\OneDrive\Desktop\CUSTOMER CHUNK\archive (1)\WA_Fn-UseC_-Telco-Customer-Churn.csv')
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.dropna(inplace=True)

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('Customer Churn Analysis', fontsize=16)

# Chart 1 - Churn Distribution
df['Churn'].value_counts().plot(kind='bar', ax=axes[0,0], color=['green','red'])
axes[0,0].set_title('Churn Distribution')
axes[0,0].set_xlabel('Churn')
axes[0,0].set_ylabel('Count')

# Chart 2 - Churn by Contract Type
sns.countplot(data=df, x='Contract', hue='Churn', ax=axes[0,1])
axes[0,1].set_title('Churn by Contract Type')

# Chart 3 - Churn by Internet Service
sns.countplot(data=df, x='InternetService', hue='Churn', ax=axes[0,2])
axes[0,2].set_title('Churn by Internet Service')

# Chart 4 - Monthly Charges vs Churn
sns.boxplot(data=df, x='Churn', y='MonthlyCharges', ax=axes[1,0])
axes[1,0].set_title('Monthly Charges vs Churn')

# Chart 5 - Tenure vs Churn
sns.boxplot(data=df, x='Churn', y='tenure', ax=axes[1,1])
axes[1,1].set_title('Tenure vs Churn')

# Chart 6 - Churn by Payment Method
sns.countplot(data=df, x='PaymentMethod', hue='Churn', ax=axes[1,2])
axes[1,2].set_title('Churn by Payment Method')
axes[1,2].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig(r'C:\Users\tejas\OneDrive\Desktop\churn_dashboard.png')
plt.show()
print("Dashboard saved!")

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Encode categorical columns
df2 = df.copy()
le = LabelEncoder()

categorical_cols = ['gender', 'Partner', 'Dependents', 'PhoneService', 
                    'MultipleLines', 'InternetService', 'OnlineSecurity',
                    'OnlineBackup', 'DeviceProtection', 'TechSupport',
                    'StreamingTV', 'StreamingMovies', 'Contract',
                    'PaperlessBilling', 'PaymentMethod', 'Churn']

for col in categorical_cols:
    df2[col] = le.fit_transform(df2[col])

# Features and Target
X = df2.drop(['customerID', 'Churn'], axis=1)
y = df2['Churn']

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy*100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# Feature Importance Chart
import numpy as np

feature_importance = pd.Series(model.feature_importances_, index=X.columns)
feature_importance.nlargest(10).plot(kind='barh', figsize=(10,6), color='steelblue')
plt.title('Top 10 Features Influencing Churn')
plt.xlabel('Importance Score')
plt.tight_layout()
plt.savefig(r'C:\Users\tejas\OneDrive\Desktop\feature_importance.png')
plt.show()
print("Feature importance chart saved!")