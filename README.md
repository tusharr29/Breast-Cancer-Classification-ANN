# 🩺 Breast Cancer Classification Using Artificial Neural Network (ANN)

An end-to-end Machine Learning and Deep Learning project that uses an Artificial Neural Network (ANN) to classify breast cancer tumors as **Malignant** or **Benign** based on diagnostic features.

## 🚀 Live Application

**Try the application here:**

🔗 https://breast-cancer-classification-ann.streamlit.app/

Users can enter tumor diagnostic measurements or upload a CSV file to obtain predictions through the deployed ANN model.

## 📌 Project Overview

Breast cancer is one of the most common types of cancer worldwide. Early identification and accurate classification of tumors are important areas of medical research.

This project implements an Artificial Neural Network (ANN) using TensorFlow and Keras to classify tumors into two categories:

- **Malignant (0):** Cancerous tumor.
- **Benign (1):** Non-cancerous tumor.

The model is trained using the Breast Cancer Wisconsin Diagnostic dataset available through Scikit-learn.

## 🎯 Project Objectives

- Build a binary classification model using an Artificial Neural Network.
- Understand and implement neural network architecture.
- Apply feature scaling to improve model performance.
- Develop an interactive prediction interface using Streamlit.
- Deploy the trained model as a web application.
- Enable individual predictions and CSV-based batch predictions.

## 📊 Dataset Information

The project uses the Breast Cancer Wisconsin Diagnostic dataset.

| Dataset Property | Description |
|---|---|
| Total Samples | 569 |
| Total Features | 30 |
| Target Classes | 2 |
| Malignant | 0 |
| Benign | 1 |
| Source | Scikit-learn |

The dataset contains numerical diagnostic measurements such as:

- Mean radius
- Mean texture
- Mean perimeter
- Mean area
- Mean smoothness
- Mean compactness
- Mean concavity
- Mean symmetry
- Worst radius
- Worst texture
- Worst perimeter
- Worst area

## 🧠 ANN Model Architecture

The Artificial Neural Network is designed with the following architecture:

| Layer | Configuration |
|---|---|
| Input Layer | 30 Features |
| Hidden Layer 1 | 64 Neurons, ReLU |
| Dropout Layer | 0.2 |
| Hidden Layer 2 | 32 Neurons, ReLU |
| Output Layer | 1 Neuron, Sigmoid |

### Activation Functions

- **ReLU:** Introduces non-linearity in hidden layers.
- **Sigmoid:** Produces a probability between 0 and 1 for binary classification.

### Model Workflow

1. Load the Breast Cancer dataset.
2. Separate features and target labels.
3. Split the data into training and testing sets.
4. Apply StandardScaler for feature normalization.
5. Build and train the ANN model.
6. Evaluate model performance.
7. Save the trained model and scaler.
8. Integrate the model into Streamlit.
9. Deploy the application.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Programming Language |
| NumPy | Numerical Computing |
| Pandas | Data Manipulation |
| Scikit-learn | Dataset, preprocessing and evaluation |
| TensorFlow | Deep Learning Framework |
| Keras | ANN Model Development |
| Joblib | Saving and Loading Scaler |
| Streamlit | Web Application |
| Git & GitHub | Version Control |
| Streamlit Community Cloud | Deployment |

## 📂 Project Structure

```text
Breast-Cancer-Classification-ANN/
│
├── app.py
├── requirements.txt
├── README.md
│
├── artifacts/
│   ├── breast_cancer_ann.keras
│   └── standard_scaler.joblib
│
└── .gitignore
```

## 💻 Run Locally

### 1. Clone the Repository

```bash
git clone https://github.com/tusharr29/Breast-Cancer-Classification-ANN.git
```

### 2. Navigate to the Project Directory

```bash
cd Breast-Cancer-Classification-ANN
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Environment

**macOS / Linux**

```bash
source .venv/bin/activate
```

**Windows**

```bash
.venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit Application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

## 🌐 Application Features

- Interactive tumor classification.
- Individual prediction using diagnostic feature inputs.
- CSV file upload for batch predictions.
- ANN-based probability predictions.
- User-friendly Streamlit interface.
- Real-time prediction results.

## 🔮 Future Improvements

- Hyperparameter tuning and ANN optimization.
- Comparison with traditional ML classification algorithms.
- Model explainability using SHAP.
- Improved visual analytics and prediction dashboards.
- Model performance monitoring.

## ⚠️ Disclaimer

This project is developed for educational and learning purposes only. The model is not clinically validated and must not be used for medical diagnosis, screening, treatment decisions, or patient care. Always consult qualified healthcare professionals for medical advice.

## 👨‍💻 Author

**Tushar Deshmukh**

- GitHub: [@tusharr29](https://github.com/tusharr29)
- LinkedIn: [Tushar Deshmukh](https://www.linkedin.com/in/deshmukh-tushar/)

---

⭐ If you find this project useful, consider giving the repository a star!
