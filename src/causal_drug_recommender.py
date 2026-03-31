"""
Causal Machine Learning-based Drug Recommender System
Implements R-learner for Individualized Treatment Effects (ITEs)
Based on methodology from the provided research paper
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import warnings
import logging
from typing import Tuple, Dict, List
import pickle
import json

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CausalDrugRecommender:
    """
    Causal ML model for personalized drug effectiveness prediction using ITEs
    """
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.propensity_model = None
        self.outcome_model_treated = None
        self.outcome_model_control = None
        self.ite_model = None
        self.feature_encoders = {}
        self.scaler = StandardScaler()
        self.feature_names = None
        self.drug_efficacy_baseline = {}
        
    def preprocess_data(self, df: pd.DataFrame, target_col='rating', 
                       treatment_col='drug_name', condition_col='condition') -> pd.DataFrame:
        """
        Preprocess drug review data for causal ML analysis
        """
        logger.info("Preprocessing drug review data...")
        
        df = df.copy()
        
        # Create binary outcome: rating >= 7 (effective) vs < 7 (ineffective)
        df['treatment_outcome'] = (df[target_col] >= 7).astype(int)
        
        # Create treatment indicator (1 if specific drug, 0 for control)
        # For simplicity, we compare high-rated vs low-rated reviews for each drug
        drug_list = df[treatment_col].unique()
        
        # Encode categorical features
        categorical_cols = [condition_col, 'drug_name']
        for col in categorical_cols:
            if col in df.columns:
                if col not in self.feature_encoders:
                    le = LabelEncoder()
                    df[f'{col}_encoded'] = le.fit_transform(df[col].astype(str))
                    self.feature_encoders[col] = le
                else:
                    df[f'{col}_encoded'] = self.feature_encoders[col].transform(
                        df[col].astype(str)
                    )
        
        # Extract features from text review (basic NLP)
        df['review_length'] = df['review'].fillna('').str.len()
        df['word_count'] = df['review'].fillna('').str.split().str.len()
        
        # Time-based features
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
        df['year'] = df['date'].dt.year
        df['month'] = df['date'].dt.month
        
        return df
    
    def prepare_features_and_treatment(self, df: pd.DataFrame, 
                                      drug_name: str = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Prepare feature matrix, treatment indicator, and outcomes
        For a specific drug, treatment=1 if that drug, 0 otherwise
        """
        feature_cols = ['condition_encoded', 'review_length', 'word_count', 'year', 'month']
        feature_cols = [col for col in feature_cols if col in df.columns]
        
        X = df[feature_cols].fillna(0).values
        
        if drug_name:
            # Treatment: 1 if current drug, 0 otherwise
            T = (df['drug_name'] == drug_name).astype(int).values
        else:
            T = df['treatment'].values if 'treatment' in df.columns else np.zeros(len(df))
        
        y = df['treatment_outcome'].values
        
        self.feature_names = feature_cols
        
        return X, T, y
    
    def fit_r_learner(self, X: np.ndarray, T: np.ndarray, y: np.ndarray):
        """
        Fit R-learner (Robinson's Orthogonal Learning) for ITE estimation
        Based on Nie & Wager (2021)
        """
        logger.info("Training R-learner model...")
        
        # Stage 1: Fit propensity score model e(X) = P(T=1|X)
        self.propensity_model = RandomForestClassifier(
            n_estimators=100, max_depth=10, random_state=self.random_state
        )
        self.propensity_model.fit(X, T)
        propensity_scores = self.propensity_model.predict_proba(X)[:, 1]
        
        # Stage 2: Fit outcome models m(X) = E[Y|X]
        self.outcome_model = RandomForestRegressor(
            n_estimators=100, max_depth=10, random_state=self.random_state
        )
        self.outcome_model.fit(X, y)
        outcome_pred = self.outcome_model.predict(X)
        
        # Stage 3: Compute residuals
        T_residuals = T - propensity_scores
        y_residuals = y - outcome_pred
        
        # Stage 4: Fit final ITE model using residuals
        self.ite_model = RandomForestRegressor(
            n_estimators=100, max_depth=8, random_state=self.random_state
        )
        self.ite_model.fit(X, y_residuals * T_residuals)
        
        logger.info("R-learner training completed")
    
    def predict_ite(self, X: np.ndarray) -> np.ndarray:
        """
        Predict Individualized Treatment Effects for new patients
        Positive ITE means treatment is beneficial
        """
        if self.ite_model is None:
            raise ValueError("Model not trained yet. Call fit_r_learner first.")
        
        ites = self.ite_model.predict(X)
        return ites
    
    def train_on_drug(self, df: pd.DataFrame, drug_name: str):
        """
        Train causal model for a specific drug
        """
        logger.info(f"Training model for drug: {drug_name}")
        
        # Filter data for this drug
        drug_data = df[df['drug_name'] == drug_name].copy()
        
        if len(drug_data) < 50:
            logger.warning(f"Insufficient data for {drug_name}. Skipping.")
            return None
        
        # Prepare features
        X, T, y = self.prepare_features_and_treatment(drug_data, drug_name=None)
        
        # Create synthetic control group for comparison
        # Compare high-rated (treatment) vs low-rated (control)
        treatment_group = (drug_data['rating'] >= 7).astype(int)
        
        if treatment_group.sum() < 10 or (1 - treatment_group).sum() < 10:
            logger.warning(f"Insufficient treatment/control split for {drug_name}")
            return None
        
        # Fit model
        try:
            self.fit_r_learner(X, treatment_group.values, y)
            
            # Calculate baseline efficacy
            self.drug_efficacy_baseline[drug_name] = {
                'mean_rating': drug_data['rating'].mean(),
                'approval_rate': (drug_data['rating'] >= 7).mean(),
                'sample_size': len(drug_data),
                'conditions': drug_data['condition'].unique().tolist()[:5]
            }
            
            return {
                'drug': drug_name,
                'model_trained': True,
                'sample_size': len(drug_data),
                'baseline_efficacy': self.drug_efficacy_baseline[drug_name]['approval_rate']
            }
        except Exception as e:
            logger.error(f"Error training model for {drug_name}: {str(e)}")
            return None
    
    def get_ite_for_patient(self, patient_features: Dict) -> Dict:
        """
        Get personalized treatment effect (ITE) for a patient
        """
        if self.ite_model is None:
            raise ValueError("Model not trained. Call train_on_drug first.")
        
        # Convert patient features to model format
        feature_values = []
        for feat in self.feature_names:
            if 'condition' in feat:
                condition_encoded = self.feature_encoders.get('condition', LabelEncoder()).transform(
                    [patient_features.get('condition', 'Unknown')]
                )[0]
                feature_values.append(condition_encoded)
            elif feat == 'review_length':
                feature_values.append(patient_features.get('review_length', 100))
            elif feat == 'word_count':
                feature_values.append(patient_features.get('word_count', 20))
            elif feat == 'year':
                feature_values.append(patient_features.get('year', 2024))
            elif feat == 'month':
                feature_values.append(patient_features.get('month', 1))
        
        X_patient = np.array([feature_values])
        ite = self.predict_ite(X_patient)[0]
        
        # Get propensity score and outcome predictions
        propensity = self.propensity_model.predict_proba(X_patient)[0, 1]
        outcome_pred = self.outcome_model.predict(X_patient)[0]
        
        return {
            'ite': float(ite),
            'ite_percentage': float(ite * 100),
            'propensity_score': float(propensity),
            'predicted_outcome': float(outcome_pred),
            'recommendation': 'Recommended' if ite > 0.1 else ('Neutral' if ite > -0.1 else 'Not Recommended')
        }
    
    def get_drug_ranking(self, drugs_dict: Dict[str, Dict]) -> List[Dict]:
        """
        Rank drugs by baseline efficacy and ITE
        """
        rankings = []
        for drug, metrics in drugs_dict.items():
            ranking_score = (
                metrics.get('approval_rate', 0) * 0.7 +  # 70% weight on approval
                metrics.get('mean_rating', 0) / 10 * 0.3  # 30% weight on rating
            )
            rankings.append({
                'drug': drug,
                'ranking_score': ranking_score,
                'approval_rate': metrics.get('approval_rate', 0),
                'mean_rating': metrics.get('mean_rating', 0),
                'sample_size': metrics.get('sample_size', 0)
            })
        
        return sorted(rankings, key=lambda x: x['ranking_score'], reverse=True)
    
    def save_model(self, filepath: str):
        """Save model to disk"""
        model_dict = {
            'propensity_model': self.propensity_model,
            'outcome_model': self.outcome_model,
            'ite_model': self.ite_model,
            'feature_encoders': self.feature_encoders,
            'feature_names': self.feature_names,
            'drug_efficacy_baseline': self.drug_efficacy_baseline
        }
        with open(filepath, 'wb') as f:
            pickle.dump(model_dict, f)
        logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load model from disk"""
        with open(filepath, 'rb') as f:
            model_dict = pickle.load(f)
        self.propensity_model = model_dict['propensity_model']
        self.outcome_model = model_dict['outcome_model']
        self.ite_model = model_dict['ite_model']
        self.feature_encoders = model_dict['feature_encoders']
        self.feature_names = model_dict['feature_names']
        self.drug_efficacy_baseline = model_dict['drug_efficacy_baseline']
        logger.info(f"Model loaded from {filepath}")


def load_and_process_data(filepath: str) -> pd.DataFrame:
    """Load drug review data"""
    logger.info(f"Loading data from {filepath}")
    df = pd.read_csv(filepath)
    logger.info(f"Loaded {len(df)} reviews")
    return df


if __name__ == '__main__':
    # Example usage
    print("Causal Drug Recommender System initialized")
