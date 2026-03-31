"""
Example usage of the Causal ML Drug Recommender System
"""

import pandas as pd
import numpy as np
from causal_drug_recommender import CausalDrugRecommender, load_and_process_data
import json
from config import (
    TRAIN_DATA_PATH, TEST_DATA_PATH, MODEL_PATH, EFFICACY_PATH,
    get_ite_recommendation, get_ite_color
)


def example_1_basic_training():
    """Example 1: Basic model training"""
    print("=" * 70)
    print("Example 1: Basic Model Training")
    print("=" * 70)
    
    # Load data
    train_df = load_and_process_data(str(TRAIN_DATA_PATH))
    print(f"Loaded {len(train_df)} training samples")
    
    # Initialize recommender
    recommender = CausalDrugRecommender()
    
    # Preprocess
    train_df = recommender.preprocess_data(
        train_df,
        target_col='rating',
        treatment_col='drugName',
        condition_col='condition'
    )
    
    # Get top drugs
    top_drugs = train_df['drugName'].value_counts().head(5).index.tolist()
    print(f"Training models for: {top_drugs}")
    
    # Train for one drug
    drug_name = top_drugs[0]
    result = recommender.train_on_drug(train_df, drug_name)
    
    if result:
        print(f"\n✓ Trained {drug_name}")
        print(f"  Sample size: {result['sample_size']}")
        print(f"  Baseline efficacy: {result['baseline_efficacy']:.1%}")
    
    return recommender


def example_2_patient_prediction():
    """Example 2: Get prediction for a patient"""
    print("\n" + "=" * 70)
    print("Example 2: Patient-Specific Predictions")
    print("=" * 70)
    
    recommender = example_1_basic_training()
    
    # Define a patient profile
    patient_profile = {
        'condition': 'Depression',
        'review_length': 250,
        'word_count': 45,
        'year': 2024,
        'month': 3,
    }
    
    print(f"\nPatient Profile:")
    for key, value in patient_profile.items():
        print(f"  {key}: {value}")
    
    # Get prediction
    try:
        prediction = recommender.get_ite_for_patient(patient_profile)
        
        print(f"\nPrediction Results:")
        print(f"  ITE Score: {prediction['ite_percentage']:.2f}%")
        print(f"  Propensity Score: {prediction['propensity_score']:.3f}")
        print(f"  Predicted Outcome: {prediction['predicted_outcome']:.3f}")
        print(f"  Recommendation: {prediction['recommendation']}")
        
    except Exception as e:
        print(f"Note: {e}")


def example_3_drug_comparison():
    """Example 3: Compare multiple drugs"""
    print("\n" + "=" * 70)
    print("Example 3: Drug Efficacy Comparison")
    print("=" * 70)
    
    # Load pre-computed efficacy data
    with open(EFFICACY_PATH, 'r') as f:
        efficacy_data = json.load(f)
    
    print(f"\nTop 10 Drugs by Approval Rate:")
    print("-" * 70)
    print(f"{'Drug Name':<30} {'Approval Rate':<15} {'Avg Rating':<15}")
    print("-" * 70)
    
    sorted_drugs = sorted(
        efficacy_data.items(),
        key=lambda x: x[1]['approval_rate'],
        reverse=True
    )[:10]
    
    for drug, metrics in sorted_drugs:
        approval = metrics['approval_rate'] * 100
        rating = metrics['mean_rating']
        print(f"{drug:<30} {approval:>6.1f}%           {rating:>6.2f}/10")


def example_4_ite_interpretation():
    """Example 4: Understand ITE interpretations"""
    print("\n" + "=" * 70)
    print("Example 4: ITE Interpretation Guide")
    print("=" * 70)
    
    # Example ITEs
    example_ites = {
        'Drug A for Patient 1': 0.25,   # 25% positive
        'Drug B for Patient 1': -0.15,  # -15% negative
        'Drug C for Patient 1': 0.05,   # 5% neutral
        'Drug D for Patient 1': -0.05,  # -5% neutral
    }
    
    print(f"\n{'Treatment':<30} {'ITE Score':<15} {'Recommendation':<20}")
    print("-" * 65)
    
    for treatment, ite in example_ites.items():
        recommendation = get_ite_recommendation(ite)
        print(f"{treatment:<30} {ite*100:>6.1f}%         {recommendation:<20}")
    
    print("\nInterpretation:")
    print("  ITE > 10%:   Strong benefit from treatment")
    print("  -10% ≤ ITE ≤ 10%:  Uncertain/minimal effect")
    print("  ITE < -10%:  Likely harm from treatment")


def example_5_batch_predictions():
    """Example 5: Get predictions for multiple patients"""
    print("\n" + "=" * 70)
    print("Example 5: Batch Predictions")
    print("=" * 70)
    
    # Load test data
    test_df = load_and_process_data(str(TEST_DATA_PATH))
    
    # Sample patients
    sample_patients = test_df.head(5)
    
    print(f"\nProcessing {len(sample_patients)} patients...\n")
    print(f"{'Drug':<20} {'Condition':<30} {'Rating':<10} {'Condition':<10}")
    print("-" * 70)
    
    for idx, row in sample_patients.iterrows():
        drug = row['drugName']
        condition = row['condition'][:25]
        rating = row['rating']
        
        print(f"{drug:<20} {condition:<30} {rating:>6.1f}/10")


def example_6_model_performance():
    """Example 6: Understand model performance"""
    print("\n" + "=" * 70)
    print("Example 6: Model Performance Metrics")
    print("=" * 70)
    
    # Load recommendations
    with open(str(EFFICACY_PATH).replace('.json', '') + '/test_recommendations.json', 'r') as f:
        recommendations = json.load(f)
    
    if not recommendations:
        print("Note: Test recommendations not generated yet.")
        print("Run training pipeline to generate predictions.")
        return
    
    ites = np.array([r['ite_percentage'] for r in recommendations])
    
    print(f"\nPrediction Statistics:")
    print(f"  Total predictions: {len(recommendations)}")
    print(f"  Mean ITE: {np.mean(ites):.2f}%")
    print(f"  Std Dev ITE: {np.std(ites):.2f}%")
    print(f"  Min ITE: {np.min(ites):.2f}%")
    print(f"  Max ITE: {np.max(ites):.2f}%")
    
    positive = (ites > 10).sum()
    neutral = ((ites >= -10) & (ites <= 10)).sum()
    negative = (ites < -10).sum()
    
    print(f"\nRecommendation Distribution:")
    print(f"  Positive (ITE > 10%):  {positive:>3} ({positive/len(recommendations)*100:>5.1f}%)")
    print(f"  Neutral (-10% ≤ ITE ≤ 10%): {neutral:>3} ({neutral/len(recommendations)*100:>5.1f}%)")
    print(f"  Negative (ITE < -10%): {negative:>3} ({negative/len(recommendations)*100:>5.1f}%)")


def main():
    """Run all examples"""
    print("\n")
    print("╔" + "=" * 68 + "╗")
    print("║" + " " * 68 + "║")
    print("║" + "Causal ML Drug Recommender System - Usage Examples".center(68) + "║")
    print("║" + " " * 68 + "║")
    print("╚" + "=" * 68 + "╝")
    print("\n")
    
    try:
        # Run examples
        example_1_basic_training()
        example_2_patient_prediction()
        example_3_drug_comparison()
        example_4_ite_interpretation()
        example_5_batch_predictions()
        example_6_model_performance()
        
        print("\n" + "=" * 70)
        print("✓ All examples completed!")
        print("=" * 70)
        print("\nNext steps:")
        print("  1. Explore the full training pipeline: python train_pipeline.py")
        print("  2. Launch the dashboard: streamlit run app.py")
        print("  3. Customize the model configuration in config.py")
        print("\n")
        
    except Exception as e:
        print(f"\n✗ Error: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
