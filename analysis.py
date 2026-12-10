import json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.decomposition import PCA
import prep, model

NAVY, TEAL, ORANGE, GREY = '#14213d', '#2a9d8f', '#e76f51', '#8d99ae'
PAL = [NAVY, TEAL, ORANGE, '#e9c46a', GREY, '#6a4c93']
sns.set_theme(style='whitegrid', font_scale=0.95)
plt.rcParams['axes.spines.top'] = False; plt.rcParams['axes.spines.right'] = False
def save(name): plt.tight_layout(); plt.savefig(f'charts/{name}.png', dpi=170); plt.close()

df, p = prep.load()
R = {}
# ---------------- EDA ----------------
R['n_clients'] = len(df); R['n_listings'] = len(p)
R['sold'] = int((p.listing_status=='Sold').sum()); R['available'] = int((p.listing_status=='Available').sum())
R['date_min'] = str(p.transaction_date.min().date()); R['date_max'] = str(p.transaction_date.max().date())
R['sold_value'] = float(p.loc[p.listing_status=='Sold','price'].sum())
R['mean_price'] = float(p.loc[p.listing_status=='Sold','price'].mean())
R['age_mean'] = float(df.age.mean()); R['age_min']=float(df.age.min()); R['age_max']=float(df.age.max())
R['sat_mean'] = float(df.satisfaction_score.mean())
for col in ['client_type','acquisition_purpose','loan_applied','referral_channel','gender']:
    R['share_'+col] = (df[col].value_counts(normalize=True)*100).round(1).to_dict()
R['country_share'] = (df.country.value_counts(normalize=True)*100).round(1).head(6).to_dict()
R['region_share_usa'] = (df[df.country=='USA'].region.value_counts(normalize=True)*100).round(1).head(5).to_dict()
R['n_countries'] = int(df.country.nunique()); R['n_regions']=int(df.region.nunique())
# statistical tests
R['chi_purpose_loan_p'] = float(stats.chi2_contingency(pd.crosstab(df.acquisition_purpose, df.loan_applied))[1])
R['chi_type_purpose_p'] = float(stats.chi2_contingency(pd.crosstab(df.client_type, df.acquisition_purpose))[1])
R['kw_sat_purpose_p'] = float(stats.kruskal(*[g.satisfaction_score for _,g in df.groupby('acquisition_purpose')])[1])
R['kw_sat_channel_p'] = float(stats.kruskal(*[g.satisfaction_score for _,g in df.groupby('referral_channel')])[1])
R['corr_age_spend'] = float(df[['age','total_spend']].corr().iloc[0,1])
R['corr_age_sat'] = float(df[['age','satisfaction_score']].corr().iloc[0,1])

fig, ax = plt.subplots(1,3, figsize=(11,3.4))
sns.histplot(df.age, bins=24, color=NAVY, ax=ax[0]); ax[0].set_title('Client age'); ax[0].set_xlabel('Age (years)')
sns.countplot(x='satisfaction_score', data=df, color=TEAL, ax=ax[1]); ax[1].set_title('Satisfaction score'); ax[1].set_xlabel('Score (1-5)')
sns.histplot(df.total_spend/1e6, bins=30, color=ORANGE, ax=ax[2]); ax[2].set_title('Total spend per client'); ax[2].set_xlabel('USD millions')
save('eda_distributions')
fig, ax = plt.subplots(1,4, figsize=(12,3.2))
for a,col,t in zip(ax,['acquisition_purpose','loan_applied','referral_channel','client_type'],['Purpose','Loan applied','Referral channel','Client type']):
    v=df[col].value_counts(); a.bar(v.index, v.values, color=PAL[:len(v)]); a.set_title(t); a.tick_params(axis='x', labelsize=8)
save('eda_categories')
top = df.country.value_counts().head(8)
fig, ax = plt.subplots(1,2, figsize=(10,3.4))
ax[0].barh(top.index[::-1], top.values[::-1], color=NAVY); ax[0].set_title('Clients by country (top 8)')
r = df[df.country=='USA'].region.value_counts().head(8); ax[1].barh(r.index[::-1], r.values[::-1], color=TEAL); ax[1].set_title('US clients by state (top 8)')
save('eda_geo')
# property side
s = p[p.listing_status=='Sold'].copy(); s['period']=s.transaction_date.dt.strftime('%b %Y')
m = s.groupby('period').agg(units=('listing_id','count'), value=('price','sum'), avg=('price','mean')).reindex(['Jan 2024','Jan 2025'])
R['period'] = m.round(0).to_dict('index')
fig, ax = plt.subplots(1,2, figsize=(8,3.2)); ax[0].bar(m.index, m.units, color=[NAVY,TEAL]); ax[0].set_title('Units sold'); ax[1].bar(m.index, m.value/1e6, color=[NAVY,TEAL]); ax[1].set_title('Sales value (USD m)')
save('eda_monthly')
cat = s.groupby('unit_category').agg(n=('listing_id','count'), avg=('price','mean'), area=('floor_area_sqft','mean')).round(0)
cat['ppsf'] = s.groupby('unit_category').apply(lambda x: x.price.sum()/x.floor_area_sqft.sum()).round(0)
R['category'] = cat.to_dict('index')
twr = p.groupby('tower_number').agg(listed=('listing_id','count'), sold=('listing_status', lambda x:(x=='Sold').sum()))
twr['sell_through'] = (twr.sold/twr.listed*100).round(1); R['tower_sell_through_min']=float(twr.sell_through.min()); R['tower_sell_through_max']=float(twr.sell_through.max())
R['tower_best']=int(twr.sell_through.idxmax()); R['tower_worst']=int(twr.sell_through.idxmin())
fig, ax = plt.subplots(figsize=(8,3.2)); ax.bar(twr.index.astype(str), twr.sell_through, color=TEAL); ax.set_title('Sell-through by tower (%)'); ax.set_xlabel('Tower')
save('eda_towers')

# ---------------- modelling ----------------
X = model.features(df).drop(columns=['ref_Website','ref_Agency','ref_Client','office_share'])
Z = StandardScaler().fit_transform(X)
ks = list(range(2,11)); inertia=[]; sk=[]; sh=[]
for k in ks:
    km = KMeans(k, n_init=20, random_state=42).fit(Z); inertia.append(km.inertia_); sk.append(silhouette_score(Z, km.labels_))
    sh.append(silhouette_score(Z, AgglomerativeClustering(k, linkage='ward').fit_predict(Z)))
R['elbow'] = dict(zip(ks, [round(v) for v in inertia])); R['sil_km']=dict(zip(ks,[round(v,3) for v in sk])); R['sil_hc']=dict(zip(ks,[round(v,3) for v in sh]))
fig, ax = plt.subplots(1,2, figsize=(10,3.3))
ax[0].plot(ks, inertia, marker='o', color=NAVY); ax[0].axvline(4, ls='--', color=ORANGE); ax[0].set_title('Elbow method (K-Means inertia)'); ax[0].set_xlabel('k')
ax[1].plot(ks, sk, marker='o', color=TEAL, label='K-Means'); ax[1].plot(ks, sh, marker='s', color=ORANGE, label='Hierarchical (Ward)'); ax[1].axvline(4, ls='--', color=GREY); ax[1].set_title('Silhouette score'); ax[1].set_xlabel('k'); ax[1].legend()
save('model_selection')
K = 4
km = KMeans(K, n_init=50, random_state=42).fit(Z); df['cluster_raw'] = km.labels_
hc = AgglomerativeClustering(K, linkage='ward').fit(Z); df['hc_raw'] = hc.labels_
R['sil_final']=float(silhouette_score(Z, km.labels_)); R['ari_km_hc_k4']=float(adjusted_rand_score(km.labels_, hc.labels_))
R['ari_km_hc_k5']=float(adjusted_rand_score(KMeans(5,n_init=50,random_state=42).fit_predict(Z), AgglomerativeClustering(5).fit_predict(Z)))
# stability across seeds
base = km.labels_; R['stability_ari'] = float(np.mean([adjusted_rand_score(base, KMeans(K, n_init=1, random_state=s).fit_predict(Z)) for s in range(20)]))
# dendrogram on a sample
samp = np.random.RandomState(1).choice(len(Z), 250, replace=False)
fig, ax = plt.subplots(figsize=(9,3.4)); dendrogram(linkage(Z[samp], 'ward'), truncate_mode='lastp', p=24, no_labels=True, color_threshold=0, above_threshold_color=NAVY, ax=ax)
ax.set_title('Hierarchical clustering dendrogram (random sample of 250 clients)'); ax.set_ylabel('Ward distance'); save('dendrogram')

# name segments from their data profile
prof = df.groupby('cluster_raw').agg(corp=('client_type', lambda x:(x=='Corporate').mean()), intl=('country', lambda x:(x!='USA').mean()), spend=('total_spend','mean'))
names = {}
names[prof.corp.idxmax()] = 'Corporate Buyers'
rest = prof.drop(index=prof.corp.idxmax())
names[rest.intl.idxmax()] = 'International Buyers'
rest2 = rest.drop(index=rest.intl.idxmax())
names[rest2.spend.idxmax()] = 'US High-Spend Buyers'
names[rest2.spend.idxmin()] = 'US Mainstream Buyers'
order = ['US High-Spend Buyers','US Mainstream Buyers','International Buyers','Corporate Buyers']
df['segment'] = df.cluster_raw.map(names)
R['segment_sizes'] = df.segment.value_counts().reindex(order).to_dict()
seg = df.groupby('segment').agg(clients=('client_id','count'), age=('age','mean'), satisfaction=('satisfaction_score','mean'), units=('units_bought','mean'),
    spend=('total_spend','mean'), avg_price=('avg_price','mean'),
    investment=('acquisition_purpose', lambda x:(x=='Investment').mean()*100), loan=('loan_applied', lambda x:(x=='Yes').mean()*100),
    corporate=('client_type', lambda x:(x=='Corporate').mean()*100), international=('country', lambda x:(x!='USA').mean()*100)).reindex(order)
seg['share'] = seg.clients/seg.clients.sum()*100
R['segments'] = seg.round(2).to_dict('index')
ch = pd.crosstab(df.segment, df.referral_channel, normalize='index').reindex(order)*100; R['segment_channel'] = ch.round(1).to_dict('index')
R['segment_top_region'] = {s: (df[(df.segment==s)&(df.country=='USA')].region.value_counts(normalize=True).head(3)*100).round(1).to_dict() for s in order}
R['segment_top_country'] = {s: (df[df.segment==s].country.value_counts(normalize=True).head(3)*100).round(1).to_dict() for s in order}
cmap = dict(zip(order, [NAVY, TEAL, '#e9c46a', ORANGE]))
# charts
pc = PCA(2, random_state=1).fit(Z); P2 = pc.transform(Z); R['pca_var'] = [round(float(v)*100,1) for v in pc.explained_variance_ratio_]
fig, ax = plt.subplots(figsize=(6.4,4.4))
for sname in order:
    mk = df.segment==sname; ax.scatter(P2[mk,0], P2[mk,1], s=9, alpha=.55, color=cmap[sname], label=sname)
ax.set_xlabel(f'PC1 ({R["pca_var"][0]}%)'); ax.set_ylabel(f'PC2 ({R["pca_var"][1]}%)'); ax.set_title('Buyer segments in PCA space'); ax.legend(markerscale=2.5, fontsize=8)
save('pca_segments')
fig, ax = plt.subplots(figsize=(6,3.4)); ax.bar(order, seg.clients, color=[cmap[o] for o in order]); ax.set_title('Clients per segment'); ax.tick_params(axis='x', labelsize=8, rotation=12)
for i,v in enumerate(seg.clients): ax.text(i, v+10, f'{int(v)}', ha='center', fontsize=9)
save('segment_sizes')
hm = ((seg[['age','satisfaction','units','spend','avg_price','investment','loan','corporate','international']]) - df[['age','satisfaction_score','units_bought','total_spend','avg_price']].mean().tolist()+[0]*0 if False else None)
cols = ['age','satisfaction','units','spend','avg_price','investment','loan','corporate','international']
zs = (seg[cols]-seg[cols].mean())/seg[cols].std(ddof=0)
fig, ax = plt.subplots(figsize=(8,3.2)); ann=seg[cols].copy(); ann['spend']=ann['spend']/1e6; ann['avg_price']=ann['avg_price']/1e3
sns.heatmap(zs, annot=ann.round(1), fmt='', cmap='RdBu_r', center=0, cbar=False, ax=ax, annot_kws={'size':8})
ax.set_title('Segment profile (colour = relative; spend in USD m, avg_price in USD k)'); ax.set_ylabel(''); ax.set_xlabel(''); save('segment_heatmap')
fig, ax = plt.subplots(figsize=(7,3.4)); ch.plot(kind='bar', stacked=True, color=[NAVY,TEAL,ORANGE], ax=ax); ax.set_title('Referral channel mix by segment (%)'); ax.set_xlabel(''); ax.legend(fontsize=8); plt.xticks(rotation=12, fontsize=8); save('segment_channel')
fig, ax = plt.subplots(figsize=(6.4,3.6)); sns.boxplot(x='segment', y=df.total_spend/1e6, data=df, order=order, palette=[cmap[o] for o in order], ax=ax); ax.set_ylabel('Total spend (USD m)'); ax.set_xlabel(''); ax.set_title('Spend by segment'); plt.xticks(rotation=12, fontsize=8); save('segment_spend')

df.drop(columns=['cluster_raw','hc_raw']).to_csv('clients_segmented.csv', index=False)
p.to_csv('properties_clean.csv', index=False)
json.dump(R, open('results.json','w'), indent=1, default=float)
print(json.dumps({k:R[k] for k in ['sil_final','ari_km_hc_k4','ari_km_hc_k5','stability_ari','segment_sizes','pca_var']}, indent=1))
print(seg.round(1).T)
