🫀 Federated HeartCare

Privacy-Preserving Heart Disease Prediction Using Federated Learning

📌 Problem Statement

Heart disease is one of the leading causes of death worldwide. Early detection using machine learning can significantly reduce mortality; however, traditional centralized learning approaches require collecting sensitive patient data on a central server. This raises serious concerns related to data privacy, security breaches, and regulatory compliance. Additionally, patient health patterns and lifestyles change over time, causing concept drift, which reduces the accuracy of static prediction models.

There is a need for a secure, adaptive, and privacy-preserving system that can predict heart disease without exposing raw patient data and can dynamically adapt to changing physiological conditions.

📖 Overview

Federated HeartCare is a single-page Streamlit application designed to address these challenges by implementing Federated Learning, Concept Drift Detection, and Adaptive Model Swapping. The system trains predictive models locally across distributed user profiles (Typical, Athletic, Diver) without transferring raw data, ensuring confidentiality while maintaining high prediction accuracy.

🎯 Objectives

Preserve patient privacy through federated learning

Avoid centralized storage of sensitive health data

Detect concept drift in physiological and lifestyle patterns

Adapt predictions using user-specific models

Provide real-time, interactive heart disease risk prediction

✨ Key Features

🔐 Federated learning without raw data sharing

📈 Concept drift detection for changing health behavior

🔁 Dynamic model swapping based on user state

❤️ Interactive heart disease risk prediction

📊 Performance evaluation and visualization

🌐 Single-page Streamlit user interface

🧠 Technologies Used

Python 3.14

Streamlit

scikit-learn

pandas, numpy

matplotlib

joblib

Git & GitHub

📁 Project Structure
Federated_HeartCare/
├── app.py
├── heart.csv
├── typical.csv
├── athletic.csv
├── diver.csv
├── model_typical.pkl
├── model_athletic.pkl
├── model_diver.pkl
├── README.md
└── .gitignore

⚙️ Installation & Run
pip install streamlit pandas numpy scikit-learn matplotlib joblib
streamlit run app.py

🔄 Application Workflow

Load and preprocess the heart disease dataset

Generate distributed user profiles

Train centralized and federated models

Detect concept drift in physiological data

Swap predictive models dynamically

Predict heart disease risk using user inputs

Evaluate system performance
