import pandas as pd, numpy as np

def load():
    c = pd.read_csv('clients.csv'); p = pd.read_csv('properties.csv')
    # ---- clean clients
    for col in ['client_type','gender','country','region','acquisition_purpose','loan_applied','referral_channel']:
        c[col] = c[col].astype(str).str.strip()
    c['client_type'] = c['client_type'].replace({'Company':'Corporate'})
    c = c.drop_duplicates('client_id')
    d = c['date_of_birth'].astype(str)
    dob = pd.to_datetime(d.where(d.str.contains('/')), format='%m/%d/%Y', errors='coerce')
    dob = dob.fillna(pd.to_datetime(d.where(d.str.contains('-')), format='%d-%m-%Y', errors='coerce'))
    p['transaction_date'] = pd.to_datetime(p['transaction_date'], format='%d-%m-%Y')
    ref = p['transaction_date'].max()
    c['age'] = ((ref - dob).dt.days / 365.25).round(1)
    c['age'] = c['age'].fillna(c['age'].median())
    # ---- clean properties
    p['price'] = p['sale_price'].astype(str).str.replace(r'[$,]', '', regex=True).astype(float)
    s = p[p.listing_status == 'Sold'].copy()
    s['price_per_sqft'] = s['price'] / s['floor_area_sqft']
    g = s.groupby('client_ref').agg(units_bought=('listing_id','count'),
        total_spend=('price','sum'), avg_price=('price','mean'),
        avg_sqft=('floor_area_sqft','mean'), avg_ppsf=('price_per_sqft','mean'),
        office_share=('unit_category', lambda x: (x=='Office').mean()),
        towers=('tower_number','nunique'),
        first_purchase=('transaction_date','min')).reset_index().rename(columns={'client_ref':'client_id'})
    df = c.merge(g, on='client_id', how='left')
    for col in ['units_bought','total_spend','avg_price','avg_sqft','avg_ppsf','office_share','towers']:
        df[col] = df[col].fillna(0)
    df['age_band'] = pd.cut(df['age'], [0,34,44,54,64,120], labels=['Under 35','35-44','45-54','55-64','65+'])
    return df, p
