# 🚀 FRAUD DETECTION SYSTEM 

## 📌 Problem

Financial systems contain a large number of transactions, where only a very small portion are fraudulent.  
This creates an **imbalanced dataset problem**, making fraud detection challenging.

The goal of this project is:

> To build a machine learning model that can predict whether a transaction is **fraudulent or normal**.

---

## 📊 Dataset

The dataset includes financial transaction records with:

- Features such as:
  - Transaction amount
  - Time-based features
  - Anonymized variables
- Target:
  - `0 → Normal transaction`
  - `1 → Fraud transaction`

⚠️ The dataset is highly **imbalanced**, meaning fraud cases are rare.

---

## 🤖 Model

This project uses a **Binary Classification Neural Network**.

### Model Details

- Framework: TensorFlow / Keras
- Activation Function: `Sigmoid`
- Loss Function: `Binary Crossentropy`
- Optimizer: `Adam`

### Pipeline

1. Data Loading (`data_loader.py`)
2. Exploratory Data Analysis / Visualization (`visualization.py`)
3. Preprocessing (`preprocessing.py`)
4. Model Building (`model.py`)
5. Training (`trainer.py`)
6. Evaluation (`evaluator.py`)
7. Metrics Calculation (`utils/metrics.py`)
8. Main (`main.py`)

---

## 📈 Results

### Confusion Matrix

```text
[[56760 104]
[   13   85]]
```

### Interpretation:

- **True Negatives (56760):** Correctly identified normal transactions  
- **False Positives (104):** Normal transactions incorrectly flagged as fraud  
- **False Negatives (13):** Fraud transactions missed by the model  
- **True Positives (85):** Correctly detected fraud transactions  

---

### 🔹 Performance Metrics

| Metric    | Value |
|-----------|-------|
| Precision | 0.57  |
| Recall    | 0.85  |
| F1 Score  | 0.68  |
| ROC-AUC   | 0.96  |

---

### 🔍 Detailed Analysis

#### Precision (0.57)
Measures how many predicted frauds are actually fraud. Moderate value indicates some false alarms.

#### Recall (0.85)
Measures how many actual frauds are detected. High value shows strong fraud detection capability.

#### F1 Score (0.68)
Represents balance between precision and recall.

#### ROC-AUC (0.96)
Indicates excellent class separation capability.

---

## 📉 Graphical Analysis

### 🔹 Loss Curve
![Loss Curve](assets/loss_curve.png)

- Training and validation loss decrease consistently over epochs
- The gap between training and validation loss remains small
- This indicates that the model generalizes well to unseen data
- No significant overfitting is observed during training

### 🔹 Accuracy Curve
![Accuracy Curve](assets/accuracy_curve.png)
- Accuracy increases rapidly and converges to a high value
- Training and validation accuracy follow a similar trend
- This indicates consistent model performance across datasets
- However, accuracy alone is not a reliable metric due to class imbalance 

### 🔹 ROC Curve
![ROC Curve](assets/roc_curve.png)

- Accuracy increases rapidly and converges to a high value
- Training and validation accuracy follow a similar trend
- This indicates consistent model performance across datasets
- However, accuracy alone is not a reliable metric due to class imbalance

---

## ⚡ Fraud Risk Score System

Instead of only classification, the model produces a **continuous risk score**:

```python
risk_score = model.predict(transaction)
```

### Example Output:

```text
Transaction 1
Risk Score: 0.92 → Fraud Detected

Transaction 2
Risk Score: 0.03 → Normal
```

### Interpretation:

- 0.0 → Low risk  
- 1.0 → High risk  
- Enables real-time risk-based decision systems  

---

## 🧩 Project Structure

```text
fraud-ai-system/
│
├── data/
│   └── creditcard.csv
│
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── visualization.py
│   ├── model.py
│   ├── trainer.py
│   └── evaluator.py
│
├── utils/
│   └── metrics.py
│
├── main.py
│
├── requirements.txt
│
└── README.md
```

---

## 🚀 How to Run

```bash
python main.py
```

---

## 💡 Future Improvements

```markdown
- Handle class imbalance:
  - SMOTE
  - Class weighting

- Threshold optimization

- Precision-Recall curve analysis

- Model comparison:
  - Random Forest
  - XGBoost

- Hyperparameter tuning
```

---

## 🎯 Conclusion

This project successfully demonstrates:

- End-to-end fraud detection pipeline
- Handling of imbalanced data
- Use of multiple evaluation metrics
- Risk score-based prediction system

> The model achieves high recall and strong AUC performance, making it a solid baseline for real-world fraud detection systems.