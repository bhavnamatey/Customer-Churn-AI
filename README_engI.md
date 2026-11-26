# Customer Churn Prediction & Retention AI

## Project Overview
This project uses Machine Learning to predict which customers are likely to leave a company.

## Project Files
- `app.py` – Main website code.
- `requirements.txt` – Required Python libraries.
- `data/` – Dataset folder.
- `README.md` – Project documentation.

## Step 1: Download Dataset
1. Visit https://www.kaggle.com/datasets/blastchar/telco-customer-churn
2. Log in to Kaggle.
3. Download the dataset.
4. Extract the ZIP file.
5. Find `WA_Fn-UseC_-Telco-Customer-Churn.csv`.

## Step 2: Open Project
1. Open VS Code.
2. Select File → Open Folder.
3. Open your `Customer_Churn_AI_Complete` folder.

## Step 3: Upload Dataset
1. Run the website.
2. Click Upload Customer CSV File at the top.
3. Select your downloaded CSV file.

## Step 4: Install Libraries

```bash
python -m pip install -r requirements.txt
```

## Step 5: Run Website

```bash
python -m streamlit run app.py
```

Open: http://localhost:8501

## Step 6: Use the Website
1. Upload the CSV dataset.
2. View the customer dashboard.
3. Check model performance.
4. Explore analytics charts.
5. Enter customer details.
6. Click Predict Customer Churn.
7. View churn probability and risk level.
8. Read retention recommendations.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Random Forest
- Streamlit
- Plotly

## Project Purpose
To predict customer churn and help businesses improve customer retention using Machine Learning.

Note: Predictions are estimates, not guaranteed outcomes.