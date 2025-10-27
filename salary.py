# salary.py
# Train and save salary prediction model

import pandas as pd
from sklearn.linear_model import LinearRegression
import pickle

# ------------------------------
# 1️⃣ Load dataset
# ------------------------------
data = {
    'experience': [1.1,1.3,1.5,2.0,2.2,2.9,3.0,3.2,3.3,3.7,3.9,4.0,4.1,4.5,4.9,5.1,
                   5.3,5.9,6.0,6.8,7.1,7.9,8.2,8.7,9.0,9.5,9.6,9.9,10.3,10.5],
    'test_score': [8,7,9,9,8,6,7,10,9,7,8,9,6,10,9,10,8,9,7,10,9,8,10,9,10,10,8,9,10,9],
    'interview_score': [9,7,8,6,8,10,9,7,6,10,9,10,7,9,8,10,9,9,8,9,10,9,10,10,9,10,9,10,10,9],
    'salary': [39000,37000,45000,48000,52000,57000,59000,60000,58000,64000,67000,
               71000,57000,75000,73000,81000,80000,84000,77000,90000,92000,94000,
               96000,98000,99000,103000,101000,105000,108000,107000]
}

df = pd.DataFrame(data)

# ------------------------------
# 2️⃣ Split features & target
# ------------------------------
X = df[['experience', 'test_score', 'interview_score']]
y = df['salary']

# ------------------------------
# 3️⃣ Train Linear Regression model
# ------------------------------
model = LinearRegression()
model.fit(X, y)

# ------------------------------
# 4️⃣ Save model as pickle file
# ------------------------------
with open("model.pkl", "wb") as file:
    pickle.dump(model, file)

print("✅ Model trained and saved as 'model.pkl'")
