import pickle
import pandas as pd

def load_model():
    with open("model/model.pkl", "rb") as f:
        return pickle.load(f)

def load_scaler():
    with open("model/scaler.pkl", "rb") as f:
        return pickle.load(f)

def predict(input_data):
    model = load_model()
    scaler = load_scaler()

    df = pd.DataFrame([input_data])

    # Feature Engineering (same as preprocess)
    df['expense_income_ratio'] = df['monthly_expenses_usd'] / df['monthly_income_usd']
    df['savings_income_ratio'] = df['savings_usd'] / df['monthly_income_usd']
    df['emi_income_ratio'] = df['monthly_emi_usd'] / df['monthly_income_usd']
    df['has_loan_flag'] = (df['loan_amount_usd'] > 0).astype(int)

    # FINAL FEATURES (must match train.py)
    features = [
        'savings_usd',
        'monthly_emi_usd',
        'credit_score',
        'expense_income_ratio',
        'savings_income_ratio',
        'emi_income_ratio',
        'has_loan_flag'
    ]

    X = scaler.transform(df[features])
    prediction = model.predict(X)

    return prediction[0]


# Test
if __name__ == "__main__":
    sample_data = {
        "monthly_income_usd": 50000,
        "monthly_expenses_usd": 30000,
        "savings_usd": 10000,
        "monthly_emi_usd": 5000,
        "credit_score": 650,
        "loan_amount_usd": 20000   # IMPORTANT (needed for loan flag)
    }

    result = predict(sample_data)
    print("Predicted Risk:", result)