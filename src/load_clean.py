"""Load and clean the AgriPak crop dataset."""
import pandas as pd

from paths import RAW_DATA, TARGET

CAT_COLS = ["region", "soil_type", "crop", "weather_condition"]


def load_and_clean(path=RAW_DATA):
    df = pd.read_csv(path)
    print("Rows, columns:", df.shape)
    print("Missing values:\n", df.isna().sum())

    # Impute missing values (median for numeric, mode for categorical).
    # NOTE: statistics are computed on the full file before the split.
    # The current dataset has no missing values, so this is a no-op; if
    # missing values appear later, move imputation after the split and fit
    # it on the training set only.
    for c in df.columns:
        if df[c].isna().any():
            if pd.api.types.is_numeric_dtype(df[c]):
                df[c] = df[c].fillna(df[c].median())
            else:
                df[c] = df[c].fillna(df[c].mode()[0])

    # Remove exact duplicate rows
    before = len(df)
    df = df.drop_duplicates()
    print("Duplicates removed:", before - len(df))

    # Fix data types
    for c in CAT_COLS:
        df[c] = df[c].astype("category")
    return df


if __name__ == "__main__":
    df = load_and_clean()
    print(df.dtypes)
