from preprocess import preprocess_pipeline

X, y, scaler = preprocess_pipeline()
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier()
model.fit(X_train, y_train)
import pickle

with open("model/model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("model/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
    features = [
    'savings_usd',
    'monthly_emi_usd',
    'credit_score',
    'expense_income_ratio',
    'savings_income_ratio',
    'emi_income_ratio',
    'has_loan_flag'
]