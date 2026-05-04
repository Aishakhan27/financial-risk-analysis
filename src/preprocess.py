import pandas as pd
def load_data():
    df = pd.read_csv("data/finance_data.csv")
    return df
def clean_data(df):
    # standardize column names
    df.columns = df.columns.str.strip().str.lower()
    # remove missing values
    df = df.dropna()
    # remove duplicates
    df = df.drop_duplicates()
    return df
def feature_engineering(df):
    # ratios
    df['expense_income_ratio'] = df['monthly_expenses_usd'] / df['monthly_income_usd']
    df['savings_income_ratio'] = df['savings_usd'] / df['monthly_income_usd']
    df['emi_income_ratio'] = df['monthly_emi_usd'] / df['monthly_income_usd']

    # loan flag
    df['has_loan_flag'] = (df['loan_amount_usd'] > 0).astype(int)

    return df
def create_target(df):
    df['risk'] = 0

    df.loc[
        (df['credit_score'] < 550) |
        (df['loan_amount_usd'] > 50000),
        'risk'
    ] = 2

    df.loc[
        (df['credit_score'] >= 550) & (df['credit_score'] < 700),
        'risk'
    ] = 1

    return df
def select_features(df):
    features = [
        'savings_usd',
        'monthly_emi_usd',
        'credit_score',
        'expense_income_ratio',
        'savings_income_ratio',
        'emi_income_ratio',
        'has_loan_flag'
    ]

    X = df[features]
    y = df['risk']

    return X, y
from sklearn.preprocessing import StandardScaler

def scale_features(X):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler
def preprocess_pipeline():
    df = load_data()
    df = clean_data(df)
    df = feature_engineering(df)
    df = create_target(df)

    X, y = select_features(df)
    X_scaled, scaler = scale_features(X)

    return X_scaled, y, scaler
if __name__ == "__main__":
    X, y, scaler = preprocess_pipeline()
    print("Processed data shape:", X.shape)