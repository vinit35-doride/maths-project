# Customer Purchase Prediction Using Classification Algorithms

A Python machine learning mini-project that predicts customer purchasing behavior (`0` = Not Purchased, `1` = Purchased) based on demographic and income data by comparing **Logistic Regression**, **K-Nearest Neighbors (KNN)**, and **Random Forest** classifiers.

## Dataset
- **Source:** [Kaggle Social Network Ads Dataset](https://www.kaggle.com/datasets/rakeshrau/social-network-ads)
- **File:** `Social_Network_Ads.csv` (`400` customer records, `5` columns: `User ID`, `Gender`, `Age`, `EstimatedSalary`, `Purchased`).
- **Note:** Because `Social_Network_Ads.csv` is ~11 KB, it is included directly in this repository for immediate execution.

## Workflow & Results
1. **Preprocessing & Encoding:** Dropped the non-predictive `User ID` column and encoded `Gender` (`Male = 1`, `Female = 0`).
2. **Splitting & Scaling:** Applied a stratified **80/20** train-test split (`320` training / `80` testing samples) and standardized features using `StandardScaler`.
3. **Model Performance:**
   - **Random Forest (`n_estimators=100`):** `92.50%` accuracy
   - **K-Nearest Neighbors (`k=5`):** `91.25%` accuracy
   - **Logistic Regression:** `83.75%` accuracy

## Sample Output
![Model Accuracy Comparison and Confusion Matrix](purchase_prediction_results.png)

## Project Structure
```text
customer-purchase-prediction/
├── customer_purchase_prediction.py
├── Social_Network_Ads.csv
├── purchase_prediction_results.png
├── requirements.txt
├── .gitignore
└── README.md
```

## How to Run
```bash
pip install -r requirements.txt
python customer_purchase_prediction.py
```