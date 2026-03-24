# ============================================================
# 🧠 Breast Cancer Detection using Multiple ML Algorithms
# ============================================================

# -------------------------------
# 📦 Importing Required Libraries
# -------------------------------
import pandas as pd              # Data handling
import numpy as np               # Numerical operations
import matplotlib.pyplot as plt  # Visualization

# -------------------------------
# 📂 Load Dataset
# -------------------------------
# NOTE: Make sure 'data.csv' is in the same directory
dataset = pd.read_csv('data.csv')

# -------------------------------
# 📊 Dataset Overview
# -------------------------------
print("Dataset Shape:", dataset.shape)
print("\nFirst 5 Rows:\n", dataset.head())

# -------------------------------
# 🔄 Data Preprocessing
# Convert diagnosis labels:
# B (Benign) → 0
# M (Malignant) → 1
# -------------------------------
dataset['diagnosis'] = dataset['diagnosis'].map({'B': 0, 'M': 1}).astype(int)

# -------------------------------
# 🎯 Feature Selection
# X → Features (columns 2 to 31)
# Y → Target (diagnosis)
# -------------------------------
X = dataset.iloc[:, 2:32].values
y = dataset.iloc[:, 1].values

# -------------------------------
# ✂️ Train-Test Split
# 75% Training, 25% Testing
# -------------------------------
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0
)

# -------------------------------
# ⚖️ Feature Scaling
# Standardizing data improves model performance
# -------------------------------
from sklearn.preprocessing import StandardScaler

sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

# -------------------------------
# 🤖 Model Selection & Evaluation
# Using Cross-Validation Accuracy
# -------------------------------
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC

from sklearn.model_selection import cross_val_score, StratifiedKFold

# List of models
models = [
    ('Logistic Regression', LogisticRegression(solver='liblinear')),
    ('LDA', LinearDiscriminantAnalysis()),
    ('KNN', KNeighborsClassifier()),
    ('Decision Tree', DecisionTreeClassifier()),
    ('Naive Bayes', GaussianNB()),
    ('SVM', SVC(gamma='auto'))
]

results = []
model_names = []
mean_scores = []

print("\n📊 Model Accuracy Scores:\n")

# Evaluate each model
for name, model in models:
    kfold = StratifiedKFold(n_splits=10)
    cv_results = cross_val_score(model, X_train, y_train, cv=kfold, scoring='accuracy')
    
    results.append(cv_results)
    model_names.append(name)
    mean_scores.append(cv_results.mean())
    
    print(f"{name}: {cv_results.mean():.4f}")

# -------------------------------
# 📈 Visualizing Model Performance
# -------------------------------
plt.figure(figsize=(10, 5))
plt.bar(model_names, mean_scores)
plt.title('ML Algorithm Comparison')
plt.ylabel('Accuracy')
plt.xticks(rotation=20)
plt.ylim(0.90, 1.00)
plt.show()

# -------------------------------
# 🏆 Train Final Model (Best Model)
# -------------------------------
# Using SVM (usually performs best for this dataset)
final_model = SVC(gamma='auto')
final_model.fit(X_train, y_train)

# -------------------------------
# 🔮 Prediction
# -------------------------------
y_pred = final_model.predict(X_test)

# -------------------------------
# 📊 Compare Predictions vs Actual
# -------------------------------
comparison = np.concatenate(
    (y_pred.reshape(-1, 1), y_test.reshape(-1, 1)),
    axis=1
)

print("\n🔍 Predictions vs Actual:\n")
print("Predicted | Actual")
print(comparison)