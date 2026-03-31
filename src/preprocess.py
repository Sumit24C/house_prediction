import pandas as pd
import numpy as np

def load_and_clean_data(path):
    if path.endswith('.csv'):
        df = pd.read_csv(path)
    elif path.endswith('.xls') or path.endswith('.xlsx'):
        df = pd.read_excel(path)
    else:
        raise Exception("Unsupported file format")

    # Drop unnecessary columns
    df = df.drop(['area_type','society','balcony','availability'], axis=1)

    # Drop null values
    df = df.dropna()

    # Add BHK feature
    df['bhk'] = df['size'].apply(lambda x: int(x.split(' ')[0]))

    # Convert total_sqft
    def convert_sqft(x):
        tokens = x.split('-')
        if len(tokens) == 2:
            return (float(tokens[0]) + float(tokens[1])) / 2
        try:
            return float(x)
        except:
            return None

    df['total_sqft'] = df['total_sqft'].apply(convert_sqft)
    df = df[df['total_sqft'].notnull()]

    # Price per sqft
    df['price_per_sqft'] = df['price']*100000 / df['total_sqft']

    # Location reduction
    df['location'] = df['location'].apply(lambda x: x.strip())
    location_stats = df['location'].value_counts()
    locations_less_than_10 = location_stats[location_stats <= 10]

    df['location'] = df['location'].apply(
        lambda x: 'other' if x in locations_less_than_10 else x
    )

    # Remove outliers
    df = df[~(df['total_sqft']/df['bhk'] < 300)]

    # Remove unnecessary columns
    df = df.drop(['size','price_per_sqft'], axis=1)

    # One hot encoding
    dummies = pd.get_dummies(df.location)
    df = pd.concat([df, dummies.drop('other', axis=1)], axis=1)
    df = df.drop('location', axis=1)

    return df