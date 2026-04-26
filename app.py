import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Football Transfer Analyser", page_icon="⚽", layout="wide")

model = joblib.load('transfer_model.pkl')
le_position = joblib.load('label_encoder.pkl')
le_foot = joblib.load('label_encoder_foot.pkl')



transfers = pd.read_csv('https://raw.githubusercontent.com/davidcariboo/player-scores/main/data/transfers.csv')
players = pd.read_csv('https://raw.githubusercontent.com/davidcariboo/player-scores/main/data/players.csv')

# header
st.title("⚽ Football Transfer Market Analyser")
st.caption("Built using 55,000+ real transfers from Transfermarkt | ML powered")

# top stats row
col1, col2, col3 = st.columns(3)
col1.metric("Total Transfers", f"{len(transfers):,}")
col2.metric("Players in Database", f"{len(players):,}")
col3.metric("Avg Market Value", f"€{players['market_value_in_eur'].mean():,.0f}")

st.divider()

tab1, tab2, tab3 = st.tabs(["🔍 Search Player", "📊 Recent Transfers", "🤖 Predict Value"])

with tab1:
    st.subheader("Search Player")
    search = st.text_input("Enter player name")
    if search:
        result = players[players['name'].str.contains(search, case=False, na=False)]
        if not result.empty:
            st.dataframe(result[['name', 'position', 'current_club_name', 'market_value_in_eur', 'date_of_birth']].head(10))
        else:
            st.warning("Player not found")

with tab2:
    st.subheader("Most Recent Transfers")
    recent = transfers.dropna(subset=['market_value_in_eur'])
    recent = recent.sort_values('transfer_date', ascending=False)
    st.dataframe(recent[['player_name', 'from_club_name', 'to_club_name', 'market_value_in_eur', 'transfer_season']].head(20))

    st.subheader("Top 10 Most Valuable Players")
    top10 = players.nlargest(10, 'market_value_in_eur')[['name', 'market_value_in_eur']]
    st.bar_chart(top10.set_index('name'))

with tab3:
    st.subheader("Predict Market Value")
    col1, col2 = st.columns(2)
    with col1:
        age = st.slider("Player Age", min_value=15, max_value=40, value=23)
        position = st.selectbox("Position", ["Defender", "Midfield", "Attack", "Goalkeeper"])
    with col2:
        height = st.slider("Height (cm)", min_value=155, max_value=210, value=180)
        foot = st.selectbox("Preferred Foot", ["right", "left", "both"])

    if st.button("🔮 Predict Market Value"):
        position_encoded = le_position.transform([position])[0]
        foot_encoded = le_foot.transform([foot])[0]
        sample = pd.DataFrame({
            'age': [age],
            'position_encoded': [position_encoded],
            'height_in_cm': [height],
            'foot_encoded': [foot_encoded]
        })
        predicted_value = model.predict(sample)[0]
        st.success(f"💰 Predicted Market Value: €{predicted_value:,.0f}")
        st.info(f"That's approximately ₹{predicted_value * 90:,.0f} INR")
