import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score

# Load dataset
df = pd.read_csv("data.csv")

print("Shape before:", df.shape)

# Drop unwanted columns
df.drop(columns=['id', 'Unnamed: 32'], errors='ignore', inplace=True)

# Handle missing values (SAFE)
df.fillna(df.mean(numeric_only=True), inplace=True)

# Convert target
df['diagnosis'] = df['diagnosis'].map({'M':1, 'B':0})

print("Shape after:", df.shape)

# Features & target
X = df.drop('diagnosis', axis=1)
y = df['diagnosis']

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Model
model = LogisticRegression(max_iter=10000)
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_pred))

# Plot
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True)
plt.show()