# 📊 Customer Churn Prediction using Artificial Neural Network (ANN)

## 🔍 Project Overview
Customer churn occurs when a customer stops using a company’s service.  
In this project, we build an **end-to-end machine learning system** using an  
**Artificial Neural Network (ANN)** to predict whether a telecom customer will churn.

🎯 **Goal:**  
Help businesses identify **high-risk customers early** so they can take proactive
retention actions.

---

## 📁 Dataset Information
- **Dataset:** Telco Customer Churn Dataset  
- **Total Records:** 7,043 customers  
- **Target Variable:** `Churn`
  - `1` → Customer churned  
  - `0` → Customer did not churn  

### 🔑 Key Features
- **Customer Demographics:** gender, senior citizen, partner, dependents  
- **Account Info:** tenure, contract type, payment method  
- **Service Usage:** internet service, tech support, streaming services  
- **Billing Info:** monthly charges, total charges  

---

## 🧹 Step 1: Data Cleaning & Preprocessing
The following preprocessing steps were applied:

- Removed `customerID` (not predictive)
- Converted `TotalCharges` from string to numeric
- Removed rows with missing `TotalCharges`
- Converted binary values (`Yes/No`) → `1/0`
- Fixed values like `No internet service` → `No`
- Applied **One-Hot Encoding** to categorical features
- Scaled numerical features using **StandardScaler**

✅ **Result:** Clean, fully numerical dataset ready for modeling

---

## 📊 Step 2: Exploratory Data Analysis (EDA)
Key insights from data exploration:

- Dataset is **imbalanced**
  - ~73% Non-churn
  - ~27% Churn
- Higher churn observed among customers with:
  - Short tenure
  - Month-to-month contracts
  - High monthly charges

---

## 🧠 Step 3: Model Building (ANN)
An **Artificial Neural Network** was built using **TensorFlow / Keras**.

### 🏗️ Model Architecture
- Input Layer
- Dense layers: **32 → 16 → 8**
- **ReLU** activation
- **Dropout layers** to reduce overfitting
- Output layer with **Sigmoid** activation

### 🤔 Why ANN?
- Captures non-linear relationships
- Handles high-dimensional data well
- Suitable for binary classification problems

---

## ⚖️ Step 4: Handling Class Imbalance
Since churn cases are fewer, **Class Weighting** was applied.

✔️ This improves **churn recall**, ensuring churned customers are not ignored.

---

## 🎯 Step 5: Threshold Tuning
Instead of using the default `0.5` threshold, we tested:

- `0.3`
- `0.4`
- `0.5`

📌 Final threshold chosen based on **business needs**, prioritizing churn recall  
(because missing a churned customer is more costly).

---

## 📈 Step 6: Model Evaluation
Model performance was evaluated using:

- Confusion Matrix
- Precision, Recall, F1-Score
- ROC-AUC Curve
- Precision-Recall Curve

### 📌 Final Model Performance (Approx.)
- **Accuracy:** ~75–80%
- **Churn Recall:** ~75%
- **ROC-AUC:** Good class separation

✅ Model performs well for real-world churn prediction scenarios.

---

## 🧪 Step 7: Overfitting Check
- Training & validation loss curves are stable
- No major overfitting observed
- Dropout layers + Early Stopping improved generalization

---

## 🔍 Step 8: Feature Importance
**Permutation Importance** was used to understand feature impact.

### 🔑 Most Important Features
- Contract type
- Tenure
- Monthly charges
- Tech support availability
- Internet service type

✔️ Helps explain *why* customers churn.

---

## 💾 Step 9: Model Saving
All necessary artifacts were saved:

- 📦 Trained ANN model → `ann_customer_churn_model.h5`
- 📊 Scaler → `scaler.pkl`
- 🧾 Feature list → `model_features.pkl`

These can be used for:
- Deployment
- Future predictions
- Model retraining

---

## ✅ Final Conclusion
- Built a **complete end-to-end churn prediction system**
- Used ANN with class balancing for better churn detection
- Optimized decision threshold for business use-cases
- Model is **beginner-friendly, explainable, and practical**

🚀 This project demonstrates a **real-world machine learning pipeline**  
—from raw data to a production-ready model.

---

## 🛠️ Technologies Used
- Python
- Pandas, NumPy
- Scikit-learn
- TensorFlow / Keras
- Matplotlib

---

## 🚀 Future Improvements
- Try advanced models (XGBoost, LightGBM)
- Deploy model using Flask / FastAPI
- Add customer-level explanations using SHAP
