# 💊 MediStock AI
### Intelligent Medicine Expiry Tracking & Pharmacy Inventory Management System

MediStock AI is a machine-learning-powered pharmacy inventory management system designed to help pharmacies manage medicine stock, monitor expiry dates, forecast future demand, and make smarter restocking decisions.

The system combines machine learning, data analytics, and inventory management into a single web-based application.

## ✨ Key Features

- **Medicine Inventory Management:** Add, update, delete, and manage medicine records and batches.
- **Medicine Demand Forecasting:** Predict medicine demand for the next 7 and 30 days using historical sales data.
- **Expiry Risk Prediction:** Identify medicine batches at risk of remaining unsold before their expiry dates.
- **Stockout Prediction:** Predict potential medicine shortages based on current stock, sales patterns, and supplier delivery times.
- **Unusual Sales Detection:** Identify abnormal sales patterns using KNN-based distance detection.
- **Similar Medicine Analysis:** Discover medicines with similar sales patterns using PCA and KNN.
- **Supplier Management:** Maintain supplier records and manage purchasing information.
- **Analytics Dashboard:** View inventory insights, sales trends, and ML-generated predictions.

## 🧠 Machine Learning Algorithms

The project implements and compares multiple machine learning algorithms for different prediction tasks.

| ML Task | Algorithms |
|---|---|
| Demand Forecasting | Linear Regression, Bagging Regressor, ANN |
| Expiry Risk Classification | Decision Tree, Bagging, SVM, KNN, Naive Bayes |
| Stockout Prediction | Decision Tree, Bagging, SVM, KNN, Naive Bayes |
| Unusual Sales Detection | KNN-based Distance Detection |
| Similar Medicine Analysis | PCA + KNN |

Models are trained and evaluated before the selected models are saved for application use.

## 🛠️ Technology Stack

**Programming Language:** Python

**Machine Learning & Data Processing:**
- Scikit-learn
- Pandas
- NumPy
- Joblib

**Backend:**
- Flask

**Database:**
- MySQL

**Frontend:**
- HTML
- Bootstrap
- Chart.js

## 🏗️ Project Architecture

```text
MediStock-AI/
│
├── app/
│   ├── templates/
│   └── ml_predictions.py
│
├── database/
│   ├── schema.sql
│   └── setup_db.py
│
├── dataset/
│   ├── generate_data.py
│   └── check_dataset.py
│
├── ml/
│   ├── features.py
│   └── train.py
│
├── models/
│
├── docs/
│   └── viva.md
│
├── config.py
├── requirements.txt
├── run.py
└── README.md
```

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/MediStock-AI.git
cd MediStock-AI
```

### 2. Create a Virtual Environment

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**Linux / macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure MySQL

- Start your MySQL server or XAMPP.
- Configure your database credentials using environment variables.

**PowerShell:**
```powershell
$env:DB_PASSWORD="your_mysql_password"
```

### 5. Generate the Dataset

```bash
python dataset/generate_data.py
```

### 6. Train the Machine Learning Models

```bash
python ml/train.py
```

### 7. Initialize the Database

```bash
python database/setup_db.py
```

**Note:** The database setup script resets the database. Run it only when initializing the project.

### 8. Run the Application

```bash
python run.py
```

Open your browser and visit:

`http://127.0.0.1:5000`

Default login credentials:

- Username: `admin`
- Password: `admin123`

Change the default credentials before using the application beyond local testing.

## 📊 Dataset

MediStock AI uses a synthetically generated pharmacy dataset created through Python.

The simulated dataset includes:
- Medicine information and categories
- Supplier records
- Medicine batches and expiry dates
- Historical sales transactions
- Purchase and delivery records
- Inventory and stock movement information

This dataset provides the historical information required to train and evaluate the machine learning models.

**Note:** The dataset is simulated and does not contain real patient or pharmacy records.

## 🎯 Project Objectives

1. Reduce medicine wastage caused by expiry.
2. Improve pharmacy inventory management.
3. Forecast medicine demand using historical sales.
4. Minimize unexpected stock shortages.
5. Support data-driven pharmacy management decisions.

## 🚀 Future Enhancements

- Barcode and QR-code scanning.
- Automated low-stock notifications.
- Email alerts for approaching expiry dates.
- Real-time supplier integration.
- Advanced forecasting with larger real-world datasets.
- Cloud deployment and multi-pharmacy support.

## 👩‍💻 Project Information

**Project Name:** MediStock AI

**Category:** Machine Learning / Pharmacy Management

**Type:** Academic Machine Learning Project

**Primary Language:** Python

---

*Building smarter inventory management through machine learning.*