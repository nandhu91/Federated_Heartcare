import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# --------------------------------------------------
# Load datasets generated from Module 1
# --------------------------------------------------
typical = pd.read_csv("typical.csv")
athletic = pd.read_csv("athletic.csv")
diver = pd.read_csv("diver.csv")

# Combine all user datasets
data = pd.concat([typical, athletic, diver], ignore_index=True)

# --------------------------------------------------
# Separate features and target
# --------------------------------------------------
X = data.drop(["target", "user_type"], axis=1)
y = data["target"]

# --------------------------------------------------
# Convert categorical columns to numeric
# (One-Hot Encoding)
# --------------------------------------------------
X = pd.get_dummies(X, drop_first=True)

# --------------------------------------------------
# Split data into training and testing sets
# --------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# --------------------------------------------------
# Train Centralized Logistic Regression Model
# --------------------------------------------------
model = LogisticRegression(max_iter=2000)
model.fit(X_train, y_train)

# --------------------------------------------------
# Evaluate Model
# --------------------------------------------------
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("✔ Centralized Model Accuracy:", round(accuracy, 4))
