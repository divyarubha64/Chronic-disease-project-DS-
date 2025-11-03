# =======================
# Chronic Disease Analysis + Logistic Regression
# =======================

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import os

# 1️⃣ Data load pannunga
data = pd.read_excel(r"C:\Users\hp\Downloads\chronic_disease_data.xlsx")

# 2️⃣ Info & summary check pannunga
print(data.info())
print(data.describe())

# 3️⃣ EDA plots
# Disease count
plt.figure(figsize=(6,4))
sns.countplot(x="Disease", data=data)
plt.title("Number of Patients With and Without Disease")
plt.show()

# Disease trend over years
trend = data.groupby("Year")["Disease"].value_counts().unstack().fillna(0)
trend.plot(kind="line", marker="o", figsize=(8,5))
plt.title("Chronic Disease Trend Over Years")
plt.ylabel("Number of Patients")
plt.grid(True)
plt.show()

# Age distribution
plt.figure(figsize=(6,4))
sns.histplot(data["Age"], bins=20, kde=True)
plt.title("Age Distribution of Patients")
plt.xlabel("Age")
plt.show()

# Blood Pressure vs. Disease
plt.figure(figsize=(6,4))
sns.boxplot(x="Disease", y="BloodPressure", data=data)
plt.title("Blood Pressure by Disease Status")
plt.show()

# Correlation heatmap
numeric_cols = ["Age","BMI","BloodPressure","Cholesterol"]
corr = data[numeric_cols].corr()
plt.figure(figsize=(6,4))
sns.heatmap(corr, annot=True, cmap="coolwarm")
plt.title("Correlation Matrix")
plt.show()

# 4️⃣ Machine learning part
# Encode categorical variables
data_encoded = data.copy()
data_encoded["Gender"] = data_encoded["Gender"].map({"Male":0, "Female":1})
data_encoded["Smoking"] = data_encoded["Smoking"].map({"Yes":1, "No":0})
data_encoded["Exercise"] = data_encoded["Exercise"].map({"Yes":1, "No":0})
data_encoded["Disease"] = data_encoded["Disease"].map({"Yes":1, "No":0})

# Features & target
X = data_encoded[["Age","Gender","BMI","Smoking","Exercise","BloodPressure","Cholesterol"]]
y = data_encoded["Disease"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Logistic Regression model
model = LogisticRegression(max_iter=500)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy & classification report
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Add predictions back to original dataset
data["Predicted_Disease"] = model.predict(X)

# 5️⃣ Save to Excel (Downloads folder la direct save pannudhu)
save_path = r"C:\Users\hp\Downloads\chronic_disease_results.xlsx"
data.to_excel(save_path, index=False)
print(f"Predictions saved to {save_path}")

# 6️⃣ Ensure file saved nu check pannudhu
if os.path.exists(save_path):
    print("✅ File saved successfully!")
    # Automatically open folder
    os.startfile(os.path.dirname(save_path))
else:
    print("⚠️ File not found – check path.")
