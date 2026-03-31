"""
Training pipeline for Causal ML Drug Recommender
"""

import pandas as pd
import numpy as np
import logging
from causal_drug_recommender import CausalDrugRecommender, load_and_process_data
import warnings
import json
from pathlib import Path
import os

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def train_drug_models(train_path: str, output_dir: str = '../models'):
    """
    Train causal ML models for all drugs in the dataset
    """
    # Load training data
    train_df = load_and_process_data(train_path)
    
    logger.info(f"Dataset shape: {train_df.shape}")
    logger.info(f"Columns: {train_df.columns.tolist()}")
    logger.info(f"Unique drugs: {train_df['drugName'].nunique()}")
    logger.info(f"Average rating: {train_df['rating'].mean():.2f}")
    
    # Initialize recommender
    recommender = CausalDrugRecommender()
    
    # Preprocess data
    train_df = recommender.preprocess_data(
        train_df, 
        target_col='rating',
        treatment_col='drugName',
        condition_col='condition'
    )
    
    # Train models for top drugs
    top_drugs = train_df['drugName'].value_counts().head(30).index.tolist()
    logger.info(f"Training models for top {len(top_drugs)} drugs")
    
    training_results = []
    for drug in top_drugs:
        result = recommender.train_on_drug(train_df, drug)
        if result:
            training_results.append(result)
            logger.info(f"✓ Trained: {drug}")
        else:
            logger.warning(f"✗ Failed: {drug}")
    
    # Save models
    os.makedirs(output_dir, exist_ok=True)
    recommender.save_model(f'{output_dir}/causal_drug_recommender.pkl')
    
    # Save efficacy baseline
    efficacy_file = f'{output_dir}/drug_efficacy_baseline.json'
    with open(efficacy_file, 'w') as f:
        # Convert to JSON-serializable format
        efficacy_data = {}
        for drug, metrics in recommender.drug_efficacy_baseline.items():
            efficacy_data[drug] = {
                'mean_rating': float(metrics['mean_rating']),
                'approval_rate': float(metrics['approval_rate']),
                'sample_size': int(metrics['sample_size']),
                'conditions': metrics['conditions']
            }
        json.dump(efficacy_data, f, indent=2)
    
    logger.info(f"Successfully trained {len(training_results)} models")
    return recommender, training_results


def generate_test_recommendations(recommender, test_path: str, output_path: str = '../data/test_recommendations.json'):
    """
    Generate recommendations for test set
    """
    test_df = load_and_process_data(test_path)
    
    logger.info(f"Generating recommendations for {len(test_df)} test samples")
    
    recommendations = []
    
    for idx, row in test_df.head(100).iterrows():  # Sample for demo
        try:
            drug = row['drugName']
            if drug not in recommender.drug_efficacy_baseline:
                continue
            
            patient_profile = {
                'condition': row['condition'],
                'review_length': len(str(row['review'])),
                'word_count': len(str(row['review']).split()),
                'year': pd.to_datetime(row['date'], errors='coerce').year if 'date' in row else 2024,
                'month': pd.to_datetime(row['date'], errors='coerce').month if 'date' in row else 1,
            }
            
            # Train quick model for this specific drug
            temp_recommender = CausalDrugRecommender()
            temp_recommender.feature_encoders = recommender.feature_encoders
            temp_recommender.propensity_model = recommender.propensity_model
            temp_recommender.outcome_model = recommender.outcome_model
            temp_recommender.ite_model = recommender.ite_model
            temp_recommender.drug_efficacy_baseline = recommender.drug_efficacy_baseline
            
            rec = temp_recommender.get_ite_for_patient(patient_profile)
            
            recommendations.append({
                'drug': drug,
                'condition': row['condition'],
                'actual_rating': float(row['rating']),
                'ite': rec['ite'],
                'ite_percentage': rec['ite_percentage'],
                'recommendation': rec['recommendation'],
                'propensity_score': rec['propensity_score'],
                'predicted_outcome': rec['predicted_outcome']
            })
        except Exception as e:
            logger.debug(f"Skipped sample {idx}: {str(e)}")
            continue
    
    # Save recommendations
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(recommendations, f, indent=2)
    
    logger.info(f"Generated {len(recommendations)} test recommendations")
    return recommendations


if __name__ == '__main__':
    # Paths
    train_data_path = '../input/drugsComTrain_raw.csv'
    test_data_path = '../input/drugsComTest_raw.csv'
    
    try:
        # Train models
        logger.info("="*60)
        logger.info("TRAINING CAUSAL ML DRUG RECOMMENDER")
        logger.info("="*60)
        recommender, results = train_drug_models(train_data_path)
        
        # Generate test recommendations
        logger.info("="*60)
        logger.info("GENERATING TEST RECOMMENDATIONS")
        logger.info("="*60)
        recommendations = generate_test_recommendations(recommender, test_data_path)
        
        logger.info("="*60)
        logger.info("TRAINING COMPLETE")
        logger.info("="*60)
        
    except Exception as e:
        logger.error(f"Training pipeline failed: {str(e)}", exc_info=True)
