import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE

# Generate synthetic data
data = {
    'borrower_id': range(100),
    'payment_history': np.random.randint(0, 36, 100), # Number of payments made
    'loan_amount': np.random.randint(1000, 10000, 100),
    'interest_rate': np.random.uniform(0.05, 0.20, 100),
    'financial_literacy_score': np.random.randint(1, 10, 100),
    'risk_aversion_score': np.random.randint(1, 10, 100),
    'overconfidence_level': np.random.uniform(0, 1, 100),
    'herding_behavior': np.random.choice([0, 1], 100), # 0: No, 1: Yes
    'defaulted': np.random.choice([0, 0, 0, 0, 1], 100, p=[0.6, 0.15, 0.15, 0.05, 0.05]) # Imbalanced classes
}

df = pd.DataFrame(data)

# Feature Engineering (example)
df['interest_payment'] = df['loan_amount'] * df['interest_rate']
df['payment_ratio'] = df['payment_history'] / (df['loan_amount'] / 1000)

# Define features (X) and target (y)
X = df[['payment_history', 'loan_amount', 'interest_rate', 'financial_literacy_score', 'risk_aversion_score', 'overconfidence_level', 'herding_behavior', 'interest_payment', 'payment_ratio']]
y = df['defaulted']

# Handle class imbalance using SMOTE
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X_resampled, y_resampled, test_size=0.3, random_state=42)

# Train a Random Forest Classifier model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = model.predict(X_test)

# Evaluate the model
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Example prediction for a new borrower
new_borrower = pd.DataFrame({
    'payment_history': [24],
    'loan_amount': [5000],
    'interest_rate': [0.10],
    'financial_literacy_score': [7],
    'risk_aversion_score': [6],
    'overconfidence_level': [0.6],
    'herding_behavior': [0],
    'interest_payment': [5000 * 0.10],
    'payment_ratio': [24 / (5000/1000)]
})

prediction = model.predict(new_borrower)
print("\nPrediction for new borrower:", prediction[0])
if prediction[0] == 1:
    print("High risk of default.")
else:
    print("Low risk of default.")