# Logistics ETA Prediction System (Machine Learning)

A robust machine learning pipeline designed to predict the Estimated Time of Arrival (ETA) for logistics and supply chain management using **LightGBM**.

## 🚀 Project Overview
Accurate ETA prediction is crucial for modern logistics and transport efficiency. This project processes complex delivery datasets, implements automated feature engineering, and trains a high-performance regression model to optimize delivery time estimations.

## 🛠️ Tech Stack & Libraries
* **Language:** Python
* **Data Processing & Analysis:** Pandas, NumPy
* **Machine Learning:** LightGBM Regressor, Scikit-Learn
* **Environment:** Google Colab / Jupyter Notebook

## 📂 Repository Structure
```text
nhom2/
├── train_cleaned.csv        # Preprocessed training dataset
├── test_cleaned.csv         # Preprocessed testing dataset
├── lgbm_eta_model.pkl       # Saved trained LightGBM model
├── submission_result.csv    # Final generated ETA predictions
└── main.ipynb               # Pipeline and model implementation

📊 Technical Highlights & Performance
Data Preprocessing: Automated cleaning, missing value handling (via vectorized ffill/bfill), and datetime feature extraction (hour, day of week).

Modeling: Utilized LightGBM Regressor configured with optimized hyperparameters for rapid execution and high predictive accuracy.

Evaluation: Achieved low error metrics (RMSE, MAE ~8.64s) during testing.

⚙️ How to Run
Clone the repository:
1 git clone [https://github.com/dinhthanhthien10-bit/ETA-LOGISTICS.git](https://github.com/dinhthanhthien10-bit/ETA-LOGISTICS.git)

2 Open the project in Google Colab or your local Python environment.

3 Run the script or notebook to execute preprocessing, training, and inference.

Developed by Đinh Thanh Thiên
