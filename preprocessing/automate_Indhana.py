import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler


def load_data(path):
    df = pd.read_csv(path)
    return df


def preprocess_data(df):

    # Drop customerID
    df = df.drop('customerID', axis=1)

    # Convert TotalCharges to numeric
    df['TotalCharges'] = pd.to_numeric(
        df['TotalCharges'],
        errors='coerce'
    )

    # Remove missing values
    df = df.dropna()

    # Remove duplicates
    df = df.drop_duplicates()

    # Encoding categorical columns
    encoder = LabelEncoder()

    categorical_cols = df.select_dtypes(
        include='object'
    ).columns

    for col in categorical_cols:
        df[col] = encoder.fit_transform(df[col])

    # Scaling numerical columns
    scaler = StandardScaler()

    numerical_cols = [
        'tenure',
        'MonthlyCharges',
        'TotalCharges'
    ]

    df[numerical_cols] = scaler.fit_transform(
        df[numerical_cols]
    )

    return df


def save_data(df, output_path):
    df.to_csv(output_path, index=False)


if __name__ == "__main__":

    input_path = 'WA_Fn-UseC_-Telco-Customer-Churn.csv'

    output_path = 'Telco_Customer_Churn_Preprocessing.csv'

    df = load_data(input_path)

    df_clean = preprocess_data(df)

    save_data(df_clean, output_path)

    print("Preprocessing selesai!")