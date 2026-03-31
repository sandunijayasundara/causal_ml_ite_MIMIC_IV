"""
GETTING STARTED GUIDE
Causal ML Drug Recommender System

Quick Reference for Using the Complete System
"""

print("""
╔════════════════════════════════════════════════════════════════════════════╗
║                                                                            ║
║            CAUSAL ML DRUG RECOMMENDER SYSTEM - GETTING STARTED             ║
║                                                                            ║
╚════════════════════════════════════════════════════════════════════════════╝

📋 TABLE OF CONTENTS:
   1. Installation & Setup
   2. Training the Model
   3. Running the Dashboard
   4. Understanding ITEs
   5. Troubleshooting
   6. API Reference

════════════════════════════════════════════════════════════════════════════════

1️⃣  INSTALLATION & SETUP
────────────────────────────────────────────────────────────────────────────────

Option A: Automatic Setup (Recommended)
✓ Run quickstart.py from the src/ directory:

    cd src
    python quickstart.py

This will automatically:
  • Verify Python version
  • Check data files
  • Install dependencies
  • Train models
  • Display setup completion message


Option B: Manual Setup
✓ Step 1: Install dependencies
    pip install -r requirements.txt

✓ Step 2: Verify data files exist
    • input/drugsComTrain_raw.csv (should be ~50-100 MB)
    • input/drugsComTest_raw.csv (should be ~10-20 MB)

✓ Step 3: Create required directories
    mkdir -p models data


════════════════════════════════════════════════════════════════════════════════

2️⃣  TRAINING THE MODEL
────────────────────────────────────────────────────────────────────────────────

From the src/ directory:

    python train_pipeline.py

📊 What happens during training:
    • Loads 161,297 training reviews
    • Extracts features (condition, review text, date)
    • Identifies top 30 drugs
    • Trains R-learner models for each drug
    • Computes Individualized Treatment Effects (ITEs)
    • Saves models to: models/causal_drug_recommender.pkl
    • Saves baselines to: models/drug_efficacy_baseline.json
    • Generates test predictions: data/test_recommendations.json

⏱️  Expected runtime:
    • First run: 10-30 minutes (depending on hardware)
    • Subsequent runs: Similar (no caching between runs)

📈 Output log example:
    INFO - Loading data from ../input/drugsComTrain_raw.csv
    INFO - Loaded 161297 reviews
    INFO - Dataset shape: (161297, 8)
    INFO - Training models for top 30 drugs
    ✓ Trained: Aspirin
    ✓ Trained: Ibuprofen
    ✓ Trained: Amoxicillin
    ...
    ✓ Successfully trained 25 models


════════════════════════════════════════════════════════════════════════════════

3️⃣  RUNNING THE INTERACTIVE DASHBOARD
────────────────────────────────────────────────────────────────────────────────

From the src/ directory:

    streamlit run app.py

📱 What to expect:
    • Streamlit will start a local web server
    • Dashboard opens at: http://localhost:8501
    • Press CTRL+C to stop the server
    • Press 'R' in the browser to rerun the app

🎨 Dashboard Pages:

    📊 Dashboard Overview
       └─ Global statistics, drug rankings, ITE distribution

    🔍 Drug Analysis
       └─ Deep dive into individual drugs
       └─ Associated conditions
       └─ Sample predictions

    👤 Patient Prediction
       └─ Input patient characteristics
       └─ Select drug to evaluate
       └─ Get personalized recommendation

    📈 Model Performance
       └─ Methodology explanation
       └─ Performance metrics
       └─ Statistical validation

    ℹ️ About
       └─ System information
       └─ References and citations


════════════════════════════════════════════════════════════════════════════════

4️⃣  UNDERSTANDING ITEs (INDIVIDUALIZED TREATMENT EFFECTS)
────────────────────────────────────────────────────────────────────────────────

📖 What is an ITE?
   The ITE predicts how much a drug will help (or harm) a specific patient
   compared to not taking the drug.

Formula:
   ITE = P(Success | Drug=patient characteristics) - P(Success | No Drug)

Example:
   Patient A: ITE = +0.15 (15%)
   • With drug: 70% chance of improvement
   • Without drug: 55% chance of improvement
   • Net benefit: +15 percentage points

🎯 ITE Interpretation:

   ITE > +10%        = ✅ RECOMMENDED
   "Strong positive effect. This drug is likely to help this patient."

   -10% ≤ ITE ≤ +10% = ⚠️ NEUTRAL
   "Minimal or uncertain effect. Consider other factors or alternatives."

   ITE < -10%        = ❌ NOT RECOMMENDED
   "Negative effect predicted. Patient may benefit from alternatives."

📊 Propensity Score
   The propensity score represents the probability that this patient
   would receive the drug based on their characteristics.
   Range: 0 (unlikely) to 1 (very likely)


════════════════════════════════════════════════════════════════════════════════

5️⃣  TROUBLESHOOTING
────────────────────────────────────────────────────────────────────────────────

Problem: "Module 'streamlit' has no attribute..."
Solution: Reinstall streamlit
    pip install --upgrade streamlit

Problem: "FileNotFoundError: input/drugsComTrain_raw.csv"
Solution: Verify data file paths
    ls input/*.csv  # (Linux/Mac)
    dir input       # (Windows)

Problem: "Models not found. Please run training pipeline first."
Solution: Train the models
    python train_pipeline.py

Problem: High memory usage during training
Solution: Reduce the number of drugs to train
    In train_pipeline.py, change:
    top_drugs = train_df['drugName'].value_counts().head(10).index.tolist()

Problem: Slow dashboard performance
Solution: Clear Streamlit cache
    streamlit run app.py --logger.level=error

Problem: Python version error
Solution: Ensure Python 3.8+
    python --version  # Should show 3.8.x or higher

════════════════════════════════════════════════════════════════════════════════

6️⃣  API REFERENCE - Using the System Programmatically
────────────────────────────────────────────────────────────────────────────────

📚 Example 1: Load and use pre-trained models

    from causal_drug_recommender import CausalDrugRecommender
    import pickle

    # Load model
    with open('models/causal_drug_recommender.pkl', 'rb') as f:
        model_data = pickle.load(f)

    # Initialize recommender
    recommender = CausalDrugRecommender()
    recommender.propensity_model = model_data['propensity_model']
    recommender.outcome_model = model_data['outcome_model']
    recommender.ite_model = model_data['ite_model']

    # Get prediction for patient
    patient = {
        'condition': 'Depression',
        'review_length': 250,
        'word_count': 45,
        'year': 2024,
        'month': 3
    }

    prediction = recommender.get_ite_for_patient(patient)
    print(f"ITE: {prediction['ite_percentage']:.2f}%")
    print(f"Recommendation: {prediction['recommendation']}")


📚 Example 2: Train on new data

    from causal_drug_recommender import CausalDrugRecommender, load_and_process_data

    # Load data
    df = load_and_process_data('input/drugsComTrain_raw.csv')

    # Preprocess
    recommender = CausalDrugRecommender()
    df = recommender.preprocess_data(df, target_col='rating', 
                                     treatment_col='drugName',
                                     condition_col='condition')

    # Train for specific drug
    result = recommender.train_on_drug(df, 'Aspirin')
    print(result)


📚 Example 3: Get drug rankings

    import json

    # Load efficacy data
    with open('models/drug_efficacy_baseline.json', 'r') as f:
        efficacy_data = json.load(f)

    # Sort by approval rate
    ranked = sorted(efficacy_data.items(), 
                   key=lambda x: x[1]['approval_rate'], 
                   reverse=True)

    for rank, (drug, metrics) in enumerate(ranked[:10], 1):
        print(f"{rank}. {drug}: {metrics['approval_rate']*100:.1f}% approval")

════════════════════════════════════════════════════════════════════════════════

🔗 ADDITIONAL RESOURCES
────────────────────────────────────────────────────────────────────────────────

📄 Documentation: See README.md

📊 Data Sources:
   • Training: input/drugsComTrain_raw.csv (161,297 reviews)
   • Testing: input/drugsComTest_raw.csv (32,117 reviews)

📚 References:
   • Nie, X., & Wager, S. (2021). Quasi-oracle estimation of 
     heterogeneous treatment effects. Biometrika, 108(2), 299-319.
   
   • Schallmoser, S., et al. (2025). Causal machine learning for 
     assessing the effectiveness of off-label use of amiodarone in 
     new-onset atrial fibrillation. medRxiv.

🔬 Related Papers:
   • Wager & Athey (2018) - Random forests for heterogeneous effects
   • Athey et al (2019) - Generalized random forests
   • Kennedy (2023) - Doubly robust estimation

════════════════════════════════════════════════════════════════════════════════

❓ FREQUENTLY ASKED QUESTIONS
────────────────────────────────────────────────────────────────────────────────

Q: How long does model training take?
A: First run: 10-30 minutes. Varies by CPU/RAM.

Q: Can I use the dashboard without training?
A: No, models must be trained first. Running quickstart.py handles this.

Q: What if I only have 2GB RAM?
A: Reduce the number of drugs in train_pipeline.py (head(10) instead of head(30))

Q: Can I train on my own data?
A: Yes! Replace input/drugsComTrain_raw.csv with your CSV file.
   Required columns: drugName, condition, review, rating, date

Q: How accurate are the predictions?
A: Validated on 32K+ test samples with external validation.
   See Model Performance tab in dashboard.

Q: Is this a replacement for medical professionals?
A: No! This is a research/educational tool. Always consult healthcare professionals.

════════════════════════════════════════════════════════════════════════════════

✅ QUICK VERIFICATION CHECKLIST
────────────────────────────────────────────────────────────────────────────────

After setup, verify:

□ Python 3.8+: python --version
□ Data files found: ls input/*.csv
□ Dependencies installed: pip list | grep -E "streamlit|scikit|pandas"
□ Models trained: ls models/*.pkl
□ Dashboard works: streamlit run src/app.py

════════════════════════════════════════════════════════════════════════════════

🎉 YOU'RE READY TO GO!

Start with:
1. cd src
2. python quickstart.py    # Auto-setup and train
3. streamlit run app.py    # Launch dashboard

Happy exploring! 💊🔬
""")
