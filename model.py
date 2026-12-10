import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.decomposition import PCA
import prep

def features(df):
    X = pd.DataFrame(index=df.index)
    X['age'] = df['age']; X['satisfaction'] = df['satisfaction_score']
    X['units_bought'] = np.log1p(df['units_bought']); X['total_spend'] = np.log1p(df['total_spend'])
    X['avg_price'] = df['avg_price']
    X['corporate'] = (df.client_type=='Corporate').astype(int)
    X['investment'] = (df.acquisition_purpose=='Investment').astype(int)
    X['loan'] = (df.loan_applied=='Yes').astype(int)
    X['international'] = (df.country!='USA').astype(int)
    for ch in ['Website','Agency','Client']: X['ref_'+ch] = (df.referral_channel==ch).astype(int)
    X['office_share'] = df['office_share']
    return X

if __name__ == '__main__':
    df, p = prep.load(); X = features(df)
    Z = StandardScaler().fit_transform(X)
    rows=[]
    for k in range(2,11):
        km = KMeans(k, n_init=20, random_state=42).fit(Z)
        ag = AgglomerativeClustering(k, linkage='ward').fit(Z)
        rows.append((k, km.inertia_, silhouette_score(Z, km.labels_), silhouette_score(Z, ag.labels_), adjusted_rand_score(km.labels_, ag.labels_)))
    print(pd.DataFrame(rows, columns=['k','inertia','sil_km','sil_hc','ari']).round(3))
