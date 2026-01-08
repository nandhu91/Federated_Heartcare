import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# --------------------------------------------------
# Load client datasets (simulating distributed users)
# --------------------------------------------------
clients = {
    "Typical": pd.read_csv("typical.csv"),
    "Athletic": pd.read_csv("athletic.csv"),
    "Diver": pd.read_csv("diver.csv")
}

global_weights = None
global_bias = None

# --------------------------------------------------
# Local training function (Client-side training)
# --------------------------------------------------
def train_local_model(client_data):
    # Separate features and target
    X = client_data.drop(["target", "user_type"], axis=1)
    y = client_data["target"]

    # Convert categorical variables to numeric
    X = pd.get_dummies(X, drop_first=True)

    # Feature scaling for better convergence
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train local logistic regression model
    model = LogisticRegression(max_iter=3000)
    model.fit(X_scaled, y)

    return model.coef_, model.intercept_

# --------------------------------------------------
# Federated Learning Simulation (FedAvg)
# --------------------------------------------------
NUM_ROUNDS = 3

for round_no in range(NUM_ROUNDS):
    print(f"\n🔄 Federated Round {round_no + 1}")

    local_weights = []
    local_biases = []

    for client_name, client_data in clients.items():
        weights, bias = train_local_model(client_data)
        local_weights.append(weights)
        local_biases.append(bias)
        print(f"✔ Client {client_name} trained locally")

    # Federated averaging (server-side aggregation)
    global_weights = np.mean(local_weights, axis=0)
    global_bias = np.mean(local_biases, axis=0)

print("\n✔ Federated Learning Completed Successfully")

