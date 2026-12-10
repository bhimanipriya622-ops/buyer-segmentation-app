import pandas as pd, plotly.express as px, streamlit as st
from pathlib import Path

st.set_page_config(page_title="Buyer Segmentation | Real Estate Intelligence", layout="wide")
NAVY, TEAL, ORANGE, GOLD = "#14213d", "#2a9d8f", "#e76f51", "#e9c46a"

@st.cache_data
def load():
    return pd.read_csv(Path(__file__).parent / "clients_segmented.csv")

df = load()
ORDER = sorted(df.segment.unique(), key=lambda n: (n.split()[0] != "Senior", n))
COLORS = dict(zip(ORDER, [NAVY, TEAL, GOLD, ORANGE]))

st.title("Buyer Segmentation & Investment Profiling")
st.caption("K-Means (k=4) on 2,000 clients using one-hot encoded client type, region, purpose, referral channel and country plus scaled age and satisfaction.")

with st.sidebar:
    st.header("Filters")
    def pick(label, col):
        opts = sorted(df[col].unique())
        return st.multiselect(label, opts, default=opts)
    countries = pick("Country", "country")
    regions = pick("Region", "region")
    purposes = pick("Acquisition purpose", "acquisition_purpose")
    types = pick("Client type", "client_type")

f = df[df.country.isin(countries) & df.region.isin(regions) & df.acquisition_purpose.isin(purposes) & df.client_type.isin(types)]
if f.empty:
    st.warning("No clients match these filters.")
    st.stop()

k1, k2, k3, k4 = st.columns(4)
k1.metric("Clients", f"{len(f):,}")
k2.metric("Avg spend", f"${f.total_spend.mean()/1e6:.2f}M")
k3.metric("Investment share", f"{(f.acquisition_purpose=='Investment').mean():.0%}")
k4.metric("Loan share", f"{(f.loan_applied=='Yes').mean():.0%}")

t1, t2, t3, t4 = st.tabs(["Buyer Segmentation Overview", "Investor Behavior", "Geographic Buyer Analysis", "Segment Insights"])

with t1:
    c1, c2 = st.columns(2)
    cnt = f.segment.value_counts().reindex(ORDER).dropna().reset_index()
    cnt.columns = ["segment", "clients"]
    c1.plotly_chart(px.pie(cnt, names="segment", values="clients", hole=.45, color="segment", color_discrete_map=COLORS, title="Cluster distribution"), width='stretch')
    c2.plotly_chart(px.bar(cnt, x="segment", y="clients", color="segment", color_discrete_map=COLORS, title="Clients per segment").update_layout(showlegend=False, xaxis_title=""), width='stretch')
    st.plotly_chart(px.scatter(f, x="age", y=f.total_spend/1e6, color="segment", color_discrete_map=COLORS, opacity=.6,
        labels={"y": "Total spend (USD m)", "age": "Age"}, title="Age vs total spend by segment"), width='stretch')

with t2:
    c1, c2 = st.columns(2)
    p = f.groupby(["segment", "acquisition_purpose"]).size().reset_index(name="clients")
    c1.plotly_chart(px.bar(p, x="segment", y="clients", color="acquisition_purpose", barmode="group", category_orders={"segment": ORDER}, title="Purpose by segment"), width='stretch')
    l = f.groupby("segment").apply(lambda x: (x.loan_applied == "Yes").mean()*100).reindex(ORDER).dropna().reset_index(name="loan_pct")
    c2.plotly_chart(px.bar(l, x="segment", y="loan_pct", color="segment", color_discrete_map=COLORS, title="Loan uptake (%)").update_layout(showlegend=False, xaxis_title=""), width='stretch')
    c3, c4 = st.columns(2)
    c3.plotly_chart(px.box(f, x="segment", y=f.total_spend/1e6, color="segment", color_discrete_map=COLORS, category_orders={"segment": ORDER}, labels={"y": "USD m"}, title="Total spend").update_layout(showlegend=False, xaxis_title=""), width='stretch')
    ch = f.groupby(["segment", "referral_channel"]).size().reset_index(name="clients")
    c4.plotly_chart(px.bar(ch, x="segment", y="clients", color="referral_channel", barmode="relative", category_orders={"segment": ORDER}, title="Referral channel mix"), width='stretch')

with t3:
    c1, c2 = st.columns(2)
    g = f.groupby(["country", "segment"]).size().reset_index(name="clients")
    c1.plotly_chart(px.choropleth(f.groupby("country").size().reset_index(name="clients"), locations="country", locationmode="country names", color="clients", color_continuous_scale="Teal", title="Clients by country"), width='stretch')
    top = f.country.value_counts().head(10).index
    c2.plotly_chart(px.bar(g[g.country.isin(top)], x="country", y="clients", color="segment", color_discrete_map=COLORS, title="Segments by country (top 10)"), width='stretch')
    r = f.groupby(["region", "segment"]).size().reset_index(name="clients")
    topr = f.region.value_counts().head(15).index
    st.plotly_chart(px.bar(r[r.region.isin(topr)], x="clients", y="region", color="segment", color_discrete_map=COLORS, orientation="h", title="Segments by region (top 15)").update_yaxes(categoryorder="total ascending"), width='stretch')

with t4:
    s = f.groupby("segment").agg(clients=("client_id", "count"), avg_age=("age", "mean"), satisfaction=("satisfaction_score", "mean"),
        units=("units_bought", "mean"), avg_spend=("total_spend", "mean"), avg_unit_price=("avg_price", "mean"),
        investment_pct=("acquisition_purpose", lambda x: (x == "Investment").mean()*100),
        loan_pct=("loan_applied", lambda x: (x == "Yes").mean()*100),
        international_pct=("country", lambda x: (x != "USA").mean()*100)).reindex(ORDER).dropna(how="all").round(2)
    st.subheader("Descriptive statistics per cluster")
    st.dataframe(s, width='stretch')
    pick_seg = st.selectbox("Segment detail", s.index)
    st.dataframe(f[f.segment == pick_seg][["age", "satisfaction_score", "units_bought", "total_spend", "avg_price"]].describe().round(2), width='stretch')
    st.download_button("Download filtered data (CSV)", f.to_csv(index=False), "filtered_clients.csv", "text/csv")
    st.info("Silhouette ≈ 0.13: segments overlap and are best read as tendencies, not hard groups.")
