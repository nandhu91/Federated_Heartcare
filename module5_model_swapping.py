import os
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# --------------------------------------------------
# Configuration
# --------------------------------------------------
MODEL_FILES = {
    "Typical": "model_typical.pkl",
    "Athletic": "model_athletic.pkl",
    "Diver": "model_diver.pkl"
}

DATA_FILES = {
    "Typical": "typical.csv",
    "Athletic": "athletic.csv",
    "Diver": "diver.csv"
}

# --------------------------------------------------
# Train and save model if not already saved
# --------------------------------------------------
def train_and_save_if_missing(user_type):
    model_file = MODEL_FILES[user_type]

    if os.path.exists(model_file):
        return

    print(f"🔧 Training model for {user_type} users...")

    data = pd.read_csv(DATA_FILES[user_type])
    X = data.drop(["target", "user_type"], axis=1)
    y = data["target"]

    # Encode categorical features
    X = pd.get_dummies(X, drop_first=True)

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train model
    model = LogisticRegression(max_iter=3000)
    model.fit(X_scaled, y)

    # Save model and scaler
    joblib.dump((model, scaler), model_file)
    print(f"✔ Saved {model_file}")

# --------------------------------------------------
# Ensure all models exist
# --------------------------------------------------
for user in MODEL_FILES:
    train_and_save_if_missing(user)

# --------------------------------------------------
# Load all models
# --------------------------------------------------
models = {
    user: joblib.load(MODEL_FILES[user])
    for user in MODEL_FILES
}

# --------------------------------------------------
# Model swapping logic
# --------------------------------------------------
current_state = "Typical"

def swap_model(new_state):
    global current_state
    if new_state in models:
        current_state = new_state
        print(f"🔁 Active model switched to: {new_state}")
    else:
        print("❌ Unknown user state")

# --------------------------------------------------
# Demonstration of dynamic model switching
# --------------------------------------------------
print("\n🚀 Model Swapping Demonstration")
swap_model("Athletic")
swap_model("Diver")

print("\n✔ Module 5 executed successfully")



