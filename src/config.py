"""
Configuration and utility functions for the Causal ML Drug Recommender
"""

import os
from pathlib import Path
from typing import Dict, Any
import json
import logging

logger = logging.getLogger(__name__)

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / 'input'
MODELS_DIR = PROJECT_ROOT / 'models'
OUTPUT_DIR = PROJECT_ROOT / 'data'

# Create directories if they don't exist
MODELS_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# Data paths
TRAIN_DATA_PATH = DATA_DIR / 'drugsComTrain_raw.csv'
TEST_DATA_PATH = DATA_DIR / 'drugsComTest_raw.csv'

# Model paths
MODEL_PATH = MODELS_DIR / 'causal_drug_recommender.pkl'
EFFICACY_PATH = MODELS_DIR / 'drug_efficacy_baseline.json'
RECOMMENDATIONS_PATH = OUTPUT_DIR / 'test_recommendations.json'

# Model configuration
MODEL_CONFIG = {
    'random_state': 42,
    'n_estimators_propensity': 100,
    'max_depth_propensity': 10,
    'n_estimators_outcome': 100,
    'max_depth_outcome': 10,
    'n_estimators_ite': 100,
    'max_depth_ite': 8,
    'top_drugs_to_train': 30,
    'min_samples_per_drug': 50,
}

# Feature configuration
FEATURE_CONFIG = {
    'numeric_features': ['review_length', 'word_count', 'year', 'month'],
    'categorical_features': ['condition_encoded', 'drug_name_encoded'],
    'target_outcome': 'treatment_outcome',
    'treatment_indicator': 'treatment',
    'rating_threshold': 7,  # Rating >= 7 is considered effective
}

# Dashboard configuration
DASHBOARD_CONFIG = {
    'page_width': 'wide',
    'sidebar_state': 'expanded',
    'top_drugs_to_display': 15,
    'sample_predictions_per_drug': 5,
    'plot_height': 400,
}

# ITE interpretation thresholds
ITE_THRESHOLDS = {
    'positive': 0.10,  # > 10% is positive
    'negative': -0.10,  # < -10% is negative
    'neutral_lower': -0.10,
    'neutral_upper': 0.10,
}

# Recommendation labels
RECOMMENDATION_LABELS = {
    'positive': 'Recommended',
    'neutral': 'Neutral',
    'negative': 'Not Recommended'
}

# Logging configuration
LOGGING_CONFIG = {
    'level': 'INFO',
    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    'date_format': '%Y-%m-%d %H:%M:%S'
}


def get_ite_recommendation(ite_value: float) -> str:
    """
    Get recommendation label based on ITE value
    
    Args:
        ite_value: ITE score (as decimal, e.g., 0.15 for 15%)
    
    Returns:
        Recommendation label
    """
    if ite_value > ITE_THRESHOLDS['positive']:
        return RECOMMENDATION_LABELS['positive']
    elif ite_value < ITE_THRESHOLDS['negative']:
        return RECOMMENDATION_LABELS['negative']
    else:
        return RECOMMENDATION_LABELS['neutral']


def get_ite_color(ite_value: float) -> str:
    """
    Get color code for ITE visualization
    
    Args:
        ite_value: ITE score (as decimal)
    
    Returns:
        Hex color code
    """
    if ite_value > ITE_THRESHOLDS['positive']:
        return '#28a745'  # Green
    elif ite_value < ITE_THRESHOLDS['negative']:
        return '#dc3545'  # Red
    else:
        return '#ffc107'  # Yellow


def validate_data_paths() -> bool:
    """Validate that required data files exist"""
    required = [TRAIN_DATA_PATH, TEST_DATA_PATH]
    for path in required:
        if not path.exists():
            logger.error(f"Missing data file: {path}")
            return False
    return True


def validate_model_paths() -> bool:
    """Check if trained models exist"""
    return MODEL_PATH.exists() and EFFICACY_PATH.exists()


def load_config(config_file: str = None) -> Dict[str, Any]:
    """
    Load configuration from JSON file
    
    Args:
        config_file: Path to configuration file (optional)
    
    Returns:
        Configuration dictionary
    """
    config = {
        'model': MODEL_CONFIG,
        'features': FEATURE_CONFIG,
        'dashboard': DASHBOARD_CONFIG,
        'ite_thresholds': ITE_THRESHOLDS,
        'recommendations': RECOMMENDATION_LABELS,
        'logging': LOGGING_CONFIG,
    }
    
    if config_file and Path(config_file).exists():
        try:
            with open(config_file, 'r') as f:
                user_config = json.load(f)
            config.update(user_config)
            logger.info(f"Loaded configuration from {config_file}")
        except Exception as e:
            logger.warning(f"Failed to load config file: {e}")
    
    return config


def setup_logging() -> logging.Logger:
    """Configure logging"""
    logging.basicConfig(
        level=LOGGING_CONFIG['level'],
        format=LOGGING_CONFIG['format'],
        datefmt=LOGGING_CONFIG['date_format']
    )
    return logging.getLogger(__name__)


# Initialize logging
logger = setup_logging()

if __name__ == '__main__':
    print("Configuration Module")
    print(f"Project Root: {PROJECT_ROOT}")
    print(f"Train Data: {TRAIN_DATA_PATH.exists() and '✓' or '✗'} {TRAIN_DATA_PATH}")
    print(f"Test Data: {TEST_DATA_PATH.exists() and '✓' or '✗'} {TEST_DATA_PATH}")
    print(f"Models Dir: {MODELS_DIR}")
    print(f"Output Dir: {OUTPUT_DIR}")
