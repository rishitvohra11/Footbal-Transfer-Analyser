import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import LabelEncoder
import joblib

# load data
transfers = pd.read_csv('data/transfers.csv')
players = pd.read_csv('data/players.csv')

# filter 2015 onwards
transfers = transfers[transfers['transfer_season'] >= '2015']

# drop missing market values
transfers = transfers.dropna(subset=['market_value_in_eur'])

# merge player info into transfers
df = transfers.merge(
    players[['player_id', 'position', 'country_of_citizenship', 'date_of_birth', 'height_in_cm', 'foot', 'highest_market_value_in_eur']],
    on='player_id', how='left'
)

# calculate age
df['date_of_birth'] = pd.to_datetime(df['date_of_birth'])
df['age'] = (pd.Timestamp.now() - df['date_of_birth']).dt.days // 365

# drop missing values
df = df.dropna(subset=['position', 'age', 'height_in_cm', 'foot'])

# encode text columns to numbers
le_position = LabelEncoder()
le_foot = LabelEncoder()
df['position_encoded'] = le_position.fit_transform(df['position'])
df['foot_encoded'] = le_foot.fit_transform(df['foot'])

# features and target
X = df[['age', 'position_encoded', 'height_in_cm', 'foot_encoded']]
y = df['market_value_in_eur']

# 80% train 20% test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# train model
model = GradientBoostingRegressor(n_estimators=200, learning_rate=0.1, max_depth=4)
model.fit(X_train, y_train)

# evaluate
predictions = model.predict(X_test)
mae = mean_absolute_error(y_test, predictions)
print(f"Mean Absolute Error: €{mae:,.0f}")

# test prediction
sample = pd.DataFrame({
    'age': [23],
    'position_encoded': [le_position.transform(['Midfield'])[0]],
    'height_in_cm': [180],
    'foot_encoded': [le_foot.transform(['right'])[0]]
})
predicted_value = model.predict(sample)
print(f"Predicted value for 23yr old Midfielder 180cm right foot: €{predicted_value[0]:,.0f}")

# save everything
joblib.dump(model, 'models/transfer_model.pkl')
joblib.dump(le_position, 'models/label_encoder.pkl')
joblib.dump(le_foot, 'models/label_encoder_foot.pkl')
print("Model saved!")