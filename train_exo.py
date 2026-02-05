import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import pickle

# 1. FETCH DATA
df = pd.read_csv('exoplanet_data.csv')

# 2. FEATURES & TARGET
X = df[['Flux_Variation', 'Orbital_Period', 'Planet_Radius', 'Star_Temp']]
y = df['Label']

# 3. TRAIN RANDOM FOREST CLASSIFIER
# We use 200 trees for high-precision scientific voting
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X, y)

# 4. SAVE THE "TELESCOPE" BRAIN
with open('exoplanet_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("🔭 NASA Intelligence Core Trained!")