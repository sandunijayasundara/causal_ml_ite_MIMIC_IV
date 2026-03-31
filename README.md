# Causal ML Drug Recommender System

A personalized drug recommendation system using **Causal Machine Learning** to estimate Individualized Treatment Effects (ITEs) for patient-specific drug effectiveness predictions.

## 📋 Overview

This system implements the methodology from ["Causal machine learning for assessing the effectiveness of off-label use of amiodarone in new-onset atrial fibrillation"](https://doi.org/10.1101/2025.06.25.25330260) to:

- **Predict personalized drug effectiveness** using ITEs
- **Identify treatment effect heterogeneity** across patient populations  
- **Provide explainable recommendations** based on causal inference
- **Enable real-world clinical decision support** through an interactive dashboard

## 🔬 Technical Approach

### Causal ML Methodology (R-Learner)

The system uses the **R-learner** (Nie & Wager, 2021) for robust ITE estimation:

```
Stage 1: Propensity Score Modeling
  → Estimate P(Treatment=1|X) using Random Forest
  
Stage 2: Outcome Modeling  
  → Estimate E[Y|X] to capture baseline outcomes
  
Stage 3: Residualization
  → Create orthogonal features by removing confounding
  
Stage 4: Causal Forest
  → Estimate heterogeneous treatment effects on residuals
```

## 📦 Installation

### Prerequisites
- Python 3.8+
- pip or conda

### Setup

1. **Navigate to project directory:**
```bash
cd causal_ml_ai_community_demo
```

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

3. **Verify data files:**
```bash
ls input/drugsComTrain_raw.csv
ls input/drugsComTest_raw.csv
```

## 🚀 Quick Start

### Step 1: Train the Causal ML Models

```bash
cd src
python train_pipeline.py
```

This will:
- Load training data from `input/drugsComTrain_raw.csv`
- Train R-learner models for top 30 drugs
- Save models to `models/causal_drug_recommender.pkl`
- Generate test predictions in `data/test_recommendations.json`

### Step 2: Launch the Interactive Dashboard

```bash
streamlit run app.py
```

The dashboard will open at `http://localhost:8501`

## 📊 Dashboard Features

### 1. **Dashboard Overview** 📊
- Global statistics on drugs and reviews
- Recommendation distribution
- Drug efficacy comparison
- ITE distribution analysis

### 2. **Drug Analysis** 🔍
- Individual drug efficacy metrics
- Associated medical conditions
- Sample patient predictions
- Approval rates and ratings

### 3. **Patient Prediction** 👤
- Input patient characteristics
- Select drug and condition
- Get personalized ITE score
- Receive treatment recommendation

### 4. **Model Performance** 📈
- Methodology explanation
- Prediction statistics
- Distribution analysis
- Interpretation guide

### 5. **About** ℹ️
- System overview
- Technical details
- Data sources
- Disclaimer

## 📈 Understanding ITEs

### Individualized Treatment Effects (ITE)

The ITE represents the **predicted change in patient outcome** if they receive the treatment (drug) versus not receiving it.

### Interpretation

| ITE Score | Meaning | Recommendation |
|-----------|---------|-----------------|
| ITE > +10% | Strong positive effect | ✅ Recommended |
| -10% < ITE ≤ +10% | Minimal/uncertain effect | ⚠️ Neutral |
| ITE ≤ -10% | Negative effect | ❌ Not Recommended |

## 🔧 Project Structure

```
causal_ml_ai_community_demo/
├── input/
│   ├── drugsComTrain_raw.csv      # Training data (161K reviews)
│   └── drugsComTest_raw.csv       # Test data (32K reviews)
├── src/
│   ├── causal_drug_recommender.py # Core ML model
│   ├── train_pipeline.py          # Training pipeline
│   ├── app.py                     # Streamlit dashboard
│   └── drug_recommender.py        # (Original file)
├── models/
│   ├── causal_drug_recommender.pkl    # Trained models
│   └── drug_efficacy_baseline.json    # Drug statistics
├── data/
│   └── test_recommendations.json  # Pre-computed recommendations
├── requirements.txt               # Dependencies
└── README.md                      # This file
```

## 📊 Data Format

### Input Data (drugsComTrain_raw.csv)

```csv
uniqueID,drugName,condition,review,rating,date,usefulCount
163740,Mirtazapine,Depression,"I've tried a few antidepressants...",10,28-Feb-12,22
206473,Mesalamine,"Crohn's Disease, Maintenance","My son has Crohn's...",8,17-May-09,17
```

## 🎯 Use Cases

### 1. Clinical Decision Support
- Healthcare providers can use ITE predictions to support treatment decisions
- Personalized drug selection based on patient characteristics

### 2. Drug Development
- Identify patient subgroups most likely to benefit
- Support clinical trial design for targeted populations

### 3. Patient Education
- Explain individualized effectiveness using ITEs
- Visualization of expected treatment outcomes

## 📚 References

1. **Core Methodology:**
   - Nie, X., & Wager, S. (2021). Quasi-oracle estimation of heterogeneous treatment effects. *Biometrika*, 108(2), 299-319.

2. **Application Paper:**
   - Schallmoser, S., et al. (2025). Causal machine learning for assessing the effectiveness of off-label use of amiodarone in new-onset atrial fibrillation. medRxiv. https://doi.org/10.1101/2025.06.25.25330260

## ⚖️ Disclaimer

**This system is for research and educational purposes only.**

⚠️ **Important:**
- Not intended as medical advice
- Always consult licensed healthcare professionals
- Individual outcomes may vary significantly
- Predictions based on historical data

---

**Version:** 1.0.0