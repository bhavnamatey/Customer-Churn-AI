# Customer Churn Prediction & Retention AI

A beginner-friendly Streamlit project that trains a Random Forest model on the Telco Customer Churn CSV dataset.

## 1. Download the dataset
Download the Telco Customer Churn dataset from:
https://www.kaggle.com/datasets/blastchar/telco-customer-churn

Extract the ZIP file. The CSV is usually named:
`WA_Fn-UseC_-Telco-Customer-Churn.csv`

You can either:
- upload the CSV inside the website, or
- put it inside the `data` folder with the exact filename above.

## 2. Open the project in VS Code
Open the `Customer_Churn_AI` folder.

## 3. Create and activate a virtual environment (recommended)
Windows PowerShell:
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

## 4. Install libraries
```powershell
pip install -r requirements.txt
```

## 5. Run the website
```powershell
python -m streamlit run app.py
```

Streamlit will show a local website address, usually http://localhost:8501.

## Website features
- Dataset upload and preview
- Customer count and churn rate
- Random Forest model training
- Accuracy, precision and recall
- Churn distribution chart and confusion matrix
- Customer-level churn prediction
- Basic retention recommendations

## Important
This is an educational portfolio project. Model scores depend on the dataset and test split. Do not use this demo as the only basis for real business decisions.
