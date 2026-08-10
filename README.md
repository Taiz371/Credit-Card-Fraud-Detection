# Credit Card Fraud Detection

A machine learning project that detects potentially fraudulent credit card transactions using Python and scikit-learn. The project includes a Jupyter Notebook for data analysis and model development, along with a Streamlit web application for making predictions.

> **Disclaimer:** This project is for educational and demonstration purposes only. It is not a financial security system and should not be used as the sole basis for real-world financial decisions.

## Project Overview

In this project, I:

1. Loaded and explored a credit card transaction dataset.
2. Checked the distribution of legitimate and fraudulent transactions.
3. Prepared the data for machine learning.
4. Addressed class imbalance using undersampling.
5. Split the data into training and testing sets.
6. Trained a Logistic Regression classifier.
7. Evaluated the model on test data.
8. Built a Streamlit application for prediction.

## Technologies Used

- Python
- Jupyter Notebook
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Git & GitHub

## Project Structure

```text
Credit-Card-Fraud-Detection/
├── Credit Card Fraud.ipynb
├── app.py
├── creditcard.csv
├── requirements.txt
├── .gitignore
└── README.md
```

## Machine Learning Model

The project uses **Logistic Regression** for binary classification.

Because fraudulent transactions are much less common than legitimate transactions, the notebook uses **undersampling** to create a more balanced training dataset.

The notebook reports approximately:

- **Training Accuracy:** 95.43%
- **Testing Accuracy:** 92.89%

These results are based on the data split and preprocessing used in the notebook. Model performance can vary with different data splits and preprocessing methods.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Taiz371/Credit-Card-Fraud-Detection.git
cd Credit-Card-Fraud-Detection
```

### 2. Create a virtual environment

For Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## Run the Jupyter Notebook

Start Jupyter Notebook:

```bash
jupyter notebook
```

Then open:

```text
Credit Card Fraud.ipynb
```


## Run the Streamlit Application

Run:

```bash
streamlit run app.py
```

Streamlit will provide a local URL, usually:

```text
http://localhost:8501
```

Open that address in your browser to use the application.

## GitHub Workflow

After making changes to the project:

```bash
git add .
git commit -m "Update credit card fraud detection project"
git push
```

## Future Improvements

- Add cross-validation.
- Include precision, recall, F1-score, and ROC-AUC.
- Compare Logistic Regression with other classification algorithms.
- Improve handling of class imbalance.
- Add better input validation to the Streamlit application.
- Improve the user interface.
- Add automated tests.
- Add model explainability.

## Author

TAIZ UDDIN
