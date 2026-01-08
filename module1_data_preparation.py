import pandas as pd
import numpy as np

# Load dataset
data = pd.read_csv("heart.csv")

def simulate_users(data):
    typical = data.copy()
    athletic = data.copy()
    diver = data.copy()

    # Step 1: Identify or create heart rate column
    if "thalach" in data.columns:
        hr_col = "thalach"
    elif "max_heart_rate" in data.columns:
        hr_col = "max_heart_rate"
    elif "MaxHR" in data.columns:
        hr_col = "MaxHR"
    else:
        # ✅ Create synthetic heart rate (realistic range)
        hr_col = "synthetic_hr"
        typical[hr_col] = np.random.randint(60, 100, size=len(typical))
        athletic[hr_col] = typical[hr_col]
        diver[hr_col] = typical[hr_col]

    # Typical users
    typical["user_type"] = "Typical"

    # Athletic users – lower resting HR
    athletic[hr_col] = athletic[hr_col] - np.random.randint(5, 15, size=len(athletic))
    athletic["user_type"] = "Athletic"

    # Diver users – higher physiological variation
    diver[hr_col] = diver[hr_col] - np.random.randint(10, 20, size=len(diver))
    diver["user_type"] = "Diver"

    return typical, athletic, diver


# Generate datasets
typical, athletic, diver = simulate_users(data)

# Save outputs
typical.to_csv("typical.csv", index=False)
athletic.to_csv("athletic.csv", index=False)
diver.to_csv("diver.csv", index=False)

print("✔ Module 1 Completed: User datasets created successfully")

