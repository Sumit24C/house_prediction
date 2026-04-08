import pandas as pd
import numpy as np


def convert_sqft(x):
    tokens = str(x).split('-')
    if len(tokens) == 2:
        try:
            return (float(tokens[0]) + float(tokens[1])) / 2
        except ValueError:
            return None
    try:
        return float(x)
    except (ValueError, TypeError):
        return None


def remove_price_per_sqft_outliers(df):
    result = []
    for _, subdf in df.groupby('location'):
        m  = subdf['price_per_sqft'].mean()
        sd = subdf['price_per_sqft'].std()
        filtered = subdf[
            (subdf['price_per_sqft'] >= m - sd) &
            (subdf['price_per_sqft'] <= m + sd)
        ]
        result.append(filtered)
    return pd.concat(result, ignore_index=True)


def load_and_clean_data(path):
    # ── Load ─────────────────────────────────────────────────────────────────
    if path.endswith('.csv'):
        df = pd.read_csv(path)
    elif path.endswith(('.xls', '.xlsx')):
        df = pd.read_excel(path)
    else:
        raise Exception("Unsupported file format")

    # ── Drop low-value columns ────────────────────────────────────────────────
    df = df.drop(['area_type', 'society', 'balcony', 'availability'], axis=1)
    df = df.dropna()

    # ── BHK ──────────────────────────────────────────────────────────────────
    df['bhk'] = df['size'].apply(lambda x: int(x.strip().split()[0]))
    df = df.drop('size', axis=1)

    # ── total_sqft ────────────────────────────────────────────────────────────
    df['total_sqft'] = df['total_sqft'].apply(convert_sqft)
    df = df.dropna(subset=['total_sqft'])

    # ── Location cleaning & grouping ─────────────────────────────────────────
    df['location'] = df['location'].str.strip()
    loc_counts = df['location'].value_counts()
    rare_locs  = loc_counts[loc_counts <= 10].index
    df['location'] = df['location'].where(~df['location'].isin(rare_locs), 'other')

    # ── Outlier removal (physical impossibilities) ────────────────────────────
    df = df[df['total_sqft'] / df['bhk'] >= 300]   # min 300 sqft per bedroom
    df = df[df['bath'] < df['bhk'] + 2]             # too many baths = bad data

    # ── Price per sqft outlier removal ────────────────────────────────────────
    df['price_per_sqft'] = df['price'] * 1e5 / df['total_sqft']
    df = remove_price_per_sqft_outliers(df)
    df = df.drop('price_per_sqft', axis=1)

    # ── Feature engineering ───────────────────────────────────────────────────
    df['sqft_per_bhk'] = df['total_sqft'] / df['bhk']   # quality indicator
    df['log_sqft']     = np.log1p(df['total_sqft'])      # de-skew sqft

    # ── Log-transform the target to reduce heavy right skew ───────────────────
    # Models will predict log(1 + price); we expm1() back in predict/evaluate.
    df['log_price'] = np.log1p(df['price'])

    # ── One-hot encode location ───────────────────────────────────────────────
    dummies = pd.get_dummies(df['location'])
    if 'other' in dummies.columns:
        dummies = dummies.drop('other', axis=1)   # reference category
    df = pd.concat([df.drop('location', axis=1), dummies], axis=1)

    df = df.reset_index(drop=True)
    return df