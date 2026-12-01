
# Intelligent Mixer AI
## AI-Powered Industrial Sensor Monitoring & Predictive Maintenance

### 1. Project Overview
Intelligent Mixer AI is a machine learning prototype designed to
identify potential industrial equipment anomalies using sensor data.

The project demonstrates how machine learning can support
condition monitoring and predictive maintenance.

The dataset contains synthetic industrial sensor readings.

### 2. Project Objectives
- Analyze industrial sensor data.
- Identify abnormal equipment behavior.
- Build machine learning anomaly detection models.
- Compare different classification algorithms.
- Explain model predictions using SHAP.
- Develop an interactive Streamlit dashboard.

### 3. Dataset
Source: Hugging Face
Dataset: Petsteb/industrial-sensor-anomaly-data

Dataset size: 50,000 records
Number of columns: 22

Target variable: is_anomaly

Classes:
- 0: Normal
- 1: Anomaly

### 4. Technologies Used
- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Random Forest
- Logistic Regression
- HistGradientBoosting
- SHAP
- Streamlit
- Google Colab

### 5. Machine Learning Workflow
1. Dataset collection
2. Exploratory Data Analysis
3. Data cleaning and preprocessing
4. Feature engineering
5. Chronological train-validation-test split
6. Model training
7. Model comparison
8. Hyperparameter and threshold experiments
9. SHAP explainability
10. Model saving and deployment prototype

### 6. Final Model
Selected experimental candidate: Random Forest V5

Validation threshold: 0.40

Final chronological holdout results:

| Metric | Score |
|---|---:|
| Accuracy | 93.28% |
| Precision | 29.03% |
| Recall | 7.41% |
| F1 Score | 11.81% |
| ROC-AUC | 56.35% |

### 7. Dashboard
The Streamlit application provides:
- Equipment sensor inputs
- Anomaly prediction
- Anomaly probability
- Sensor readings visualization
- Prediction history
- CSV export

### 8. Limitations
- Dataset is synthetic, not real factory data.
- Test recall is low, meaning many anomalies are missed.
- The prototype has not been validated on actual industrial equipment.
- Predictions should not be used for real-world safety or maintenance decisions.

### 9. Future Improvements
- Test on real industrial sensor datasets.
- Improve anomaly recall.
- Investigate time-series anomaly detection.
- Add real-time sensor streaming.
- Implement equipment-specific monitoring.
- Improve dashboard reporting and alerts.

### 10. Project Structure

Intelligent_Mixer_AI/
    app.py
    Intelligent_Mixer_AI.ipynb
    README.md
    models/
        intelligent_mixer_rf_v5.pkl
        intelligent_mixer_preprocessor_v5.pkl
        model_config_v5.pkl
    reports/

---
Developed as an experimental AI and predictive maintenance prototype.

## Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/nikitasingam/Intelligent-Mixer-AI.git
cd Intelligent-Mixer-AI
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Streamlit dashboard

```bash
streamlit run app.py
```

### 4. Use the application

- Enter industrial equipment sensor readings.
- Select the equipment ID and operating mode.
- Click **Analyze Equipment**.
- View the anomaly prediction and probability.

**Note:** The trained model files must be available in the `models/` directory before running the dashboard. This prototype uses synthetic industrial sensor data and is not validated for real-world industrial decisions.

