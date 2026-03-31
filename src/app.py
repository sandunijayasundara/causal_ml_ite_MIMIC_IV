"""
Interactive Dashboard for Causal ML Drug Recommender
Built with Streamlit
"""

import streamlit as st
import pandas as pd
import numpy as np
import json
import pickle
import logging
from pathlib import Path
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Causal ML Drug Recommender",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom styling
st.markdown("""
    <style>
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .recommendation-positive {
        background-color: #d4edda;
        padding: 15px;
        border-radius: 5px;
        border-left: 4px solid #28a745;
    }
    .recommendation-neutral {
        background-color: #fff3cd;
        padding: 15px;
        border-radius: 5px;
        border-left: 4px solid #ffc107;
    }
    .recommendation-negative {
        background-color: #f8d7da;
        padding: 15px;
        border-radius: 5px;
        border-left: 4px solid #dc3545;
    }
    </style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_models():
    """Load trained models and efficacy data"""
    try:
        model_path = Path(__file__).parent / 'models' / 'causal_drug_recommender.pkl'
        efficacy_path = Path(__file__).parent / 'models' / 'drug_efficacy_baseline.json'
        
        if not model_path.exists() or not efficacy_path.exists():
            st.warning("⚠️ Models not found. Please run training pipeline first.")
            return None, None
        
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)
        
        with open(efficacy_path, 'r') as f:
            efficacy_data = json.load(f)
        
        logger.info("Models loaded successfully")
        return model_data, efficacy_data
    except Exception as e:
        logger.error(f"Error loading models: {str(e)}")
        st.error(f"Error loading models: {str(e)}")
        return None, None


@st.cache_data
def load_test_recommendations():
    """Load pre-computed test recommendations"""
    try:
        rec_path = Path(__file__).parent / 'data' / 'test_recommendations.json'
        if rec_path.exists():
            with open(rec_path, 'r') as f:
                return json.load(f)
    except Exception as e:
        logger.error(f"Error loading recommendations: {str(e)}")
    return []


def create_ite_gauge(ite_value):
    """Create ITE gauge visualization"""
    color = '#28a745' if ite_value > 0.1 else ('#ffc107' if ite_value > -0.1 else '#dc3545')
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=ite_value * 100,
        title={'text': "ITE Score (%)"},
        delta={'reference': 0},
        gauge={'axis': {'range': [-50, 50]},
               'bar': {'color': color},
               'steps': [
                   {'range': [-50, -10], 'color': '#f8d7da'},
                   {'range': [-10, 10], 'color': '#fff3cd'},
                   {'range': [10, 50], 'color': '#d4edda'}
               ],
               'threshold': {'line': {'color': 'black', 'width': 2},
                           'thickness': 0.75,
                           'value': 0}}
    ))
    fig.update_layout(height=300, font={'size': 12})
    return fig


def plot_drug_comparison(efficacy_data, top_n=15):
    """Plot comparison of top drugs by efficacy"""
    sorted_drugs = sorted(efficacy_data.items(), 
                         key=lambda x: x[1]['approval_rate'], 
                         reverse=True)[:top_n]
    
    drugs = [d[0] for d in sorted_drugs]
    approval_rates = [d[1]['approval_rate'] * 100 for d in sorted_drugs]
    mean_ratings = [d[1]['mean_rating'] for d in sorted_drugs]
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=drugs,
        y=approval_rates,
        name='Approval Rate (%)',
        marker_color='lightblue'
    ))
    
    fig.update_layout(
        title=f'Top {top_n} Drugs by Efficacy',
        xaxis_title='Drug Name',
        yaxis_title='Metric Value',
        height=400,
        hovermode='x unified'
    )
    
    return fig


def plot_ite_distribution(recommendations):
    """Plot distribution of ITEs"""
    if not recommendations:
        return None
    
    ites = [r['ite_percentage'] for r in recommendations]
    
    fig = px.histogram(
        x=ites,
        nbins=30,
        title='Distribution of Individualized Treatment Effects (ITE)',
        labels={'x': 'ITE (%)', 'count': 'Number of Patients'},
        color_discrete_sequence=['#3498db']
    )
    
    fig.add_vline(x=0, line_dash="dash", line_color="red", 
                  annotation_text="Neutral Effect", annotation_position="top right")
    fig.update_layout(height=400)
    
    return fig


def calculate_statistics(recommendations):
    """Calculate summary statistics"""
    if not recommendations:
        return {}
    
    ites = np.array([r['ite_percentage'] for r in recommendations])
    
    positive_ites = (ites > 10).sum()
    neutral_ites = ((ites >= -10) & (ites <= 10)).sum()
    negative_ites = (ites < -10).sum()
    
    return {
        'total_predictions': len(recommendations),
        'positive_recommendations': positive_ites,
        'neutral_recommendations': neutral_ites,
        'negative_recommendations': negative_ites,
        'mean_ite': np.mean(ites),
        'std_ite': np.std(ites),
        'max_ite': np.max(ites),
        'min_ite': np.min(ites),
    }


def main():
    # Header
    st.title("💊 Causal ML Drug Recommender System")
    st.markdown("**Personalized Drug Effectiveness Predictions using Individualized Treatment Effects (ITEs)**")
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Navigation")
        page = st.radio("Select View", [
            "📊 Dashboard Overview",
            "🔍 Drug Analysis",
            "👤 Patient Prediction",
            "📈 Model Performance",
            "ℹ️ About"
        ])
    
    # Load models
    model_data, efficacy_data = load_models()
    recommendations = load_test_recommendations()
    
    if model_data is None or efficacy_data is None:
        st.error("❌ Models not loaded. Please run the training pipeline first.")
        st.info("""
        To train models, run:
        ```bash
        python src/train_pipeline.py
        ```
        """)
        return
    
    # Page: Dashboard Overview
    if page == "📊 Dashboard Overview":
        st.header("Dashboard Overview")
        
        col1, col2, col3, col4 = st.columns(4)
        
        if efficacy_data:
            with col1:
                st.metric(
                    label="Total Drugs",
                    value=len(efficacy_data),
                    delta="Available for recommendation"
                )
            
            with col2:
                avg_approval = np.mean([d['approval_rate'] for d in efficacy_data.values()])
                st.metric(
                    label="Avg Approval Rate",
                    value=f"{avg_approval*100:.1f}%",
                    delta="Overall drug effectiveness"
                )
            
            with col3:
                total_reviews = sum([d['sample_size'] for d in efficacy_data.values()])
                st.metric(
                    label="Total Reviews",
                    value=f"{total_reviews:,}",
                    delta="Training data samples"
                )
            
            with col4:
                avg_rating = np.mean([d['mean_rating'] for d in efficacy_data.values()])
                st.metric(
                    label="Avg Rating",
                    value=f"{avg_rating:.2f}/10",
                    delta="Mean effectiveness score"
                )
        
        # Statistics
        st.subheader("Recommendation Statistics")
        stats = calculate_statistics(recommendations)
        
        if stats:
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Positive ITEs", f"{stats['positive_recommendations']} ({stats['positive_recommendations']/stats['total_predictions']*100:.1f}%)")
            with col2:
                st.metric("Neutral ITEs", f"{stats['neutral_recommendations']} ({stats['neutral_recommendations']/stats['total_predictions']*100:.1f}%)")
            with col3:
                st.metric("Negative ITEs", f"{stats['negative_recommendations']} ({stats['negative_recommendations']/stats['total_predictions']*100:.1f}%)")
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Mean ITE", f"{stats['mean_ite']:.2f}%")
            with col2:
                st.metric("Std Dev ITE", f"{stats['std_ite']:.2f}%")
        
        # Charts
        st.subheader("Drug Efficacy Analysis")
        col1, col2 = st.columns(2)
        
        with col1:
            fig1 = plot_drug_comparison(efficacy_data, top_n=15)
            st.plotly_chart(fig1, use_container_width=True)
        
        with col2:
            if recommendations:
                fig2 = plot_ite_distribution(recommendations)
                st.plotly_chart(fig2, use_container_width=True)
    
    # Page: Drug Analysis
    elif page == "🔍 Drug Analysis":
        st.header("Drug Analysis")
        
        drugs = sorted(list(efficacy_data.keys()))
        selected_drug = st.selectbox("Select Drug", drugs)
        
        if selected_drug and selected_drug in efficacy_data:
            drug_info = efficacy_data[selected_drug]
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Mean Rating", f"{drug_info['mean_rating']:.2f}/10")
            with col2:
                st.metric("Approval Rate", f"{drug_info['approval_rate']*100:.1f}%")
            with col3:
                st.metric("Sample Size", f"{drug_info['sample_size']:,}")
            with col4:
                st.metric("Conditions", len(drug_info['conditions']))
            
            st.subheader("Associated Conditions")
            conditions_col = st.columns(min(3, len(drug_info['conditions'])))
            for idx, condition in enumerate(drug_info['conditions'][:3]):
                with conditions_col[idx]:
                    st.write(f"🏥 {condition}")
            
            # Filter recommendations for this drug
            drug_recs = [r for r in recommendations if r['drug'] == selected_drug]
            
            if drug_recs:
                st.subheader("Sample Predictions for This Drug")
                
                for i, rec in enumerate(drug_recs[:5]):
                    with st.expander(f"Sample {i+1}: {rec['condition']}", expanded=(i==0)):
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            st.write(f"**Condition:** {rec['condition']}")
                            st.write(f"**Actual Rating:** {rec['actual_rating']}/10")
                        
                        with col2:
                            st.write(f"**ITE Score:** {rec['ite_percentage']:.2f}%")
                            st.write(f"**Propensity:** {rec['propensity_score']:.3f}")
                        
                        with col3:
                            status = rec['recommendation']
                            color = '#28a745' if status == 'Recommended' else ('#ffc107' if status == 'Neutral' else '#dc3545')
                            st.markdown(f"**Recommendation:** <span style='color: {color}; font-weight: bold;'>{status}</span>", unsafe_allow_html=True)
    
    # Page: Patient Prediction
    elif page == "👤 Patient Prediction":
        st.header("Patient-Specific Drug Recommendation")
        
        col1, col2 = st.columns(2)
        
        with col1:
            selected_condition = st.selectbox(
                "Patient Condition",
                sorted(set([c for cond in efficacy_data.values() 
                           for c in cond['conditions']]))
            )
            
            selected_drug = st.selectbox(
                "Drug to Evaluate",
                sorted(list(efficacy_data.keys()))
            )
        
        with col2:
            review_length = st.slider("Review Length (characters)", 0, 1000, 300)
            word_count = st.slider("Review Word Count", 0, 500, 50)
        
        # Generate prediction
        if st.button("🎯 Get Personalized Recommendation", type="primary"):
            
            # Filter drug-specific recommendations
            patient_recs = [r for r in recommendations 
                           if r['drug'] == selected_drug and r['condition'] == selected_condition]
            
            if patient_recs:
                rec = patient_recs[0]
                ite_value = rec['ite'] / 100  # Convert to decimal
                
                st.subheader("Prediction Results")
                
                col1, col2, col3 = st.columns([2, 1, 1])
                
                with col1:
                    st.plotly_chart(create_ite_gauge(ite_value), use_container_width=True)
                
                with col2:
                    st.metric("Predicted Outcome", f"{rec['predicted_outcome']:.3f}")
                    st.metric("Propensity Score", f"{rec['propensity_score']:.3f}")
                
                with col3:
                    recommendation = rec['recommendation']
                    color_class = ('recommendation-positive' if recommendation == 'Recommended' else
                                  ('recommendation-neutral' if recommendation == 'Neutral' else 'recommendation-negative'))
                    st.markdown(f"<div class='{color_class}'><h3 style='margin: 0;'>{recommendation}</h3></div>",
                               unsafe_allow_html=True)
                
                st.info(f"""
                **Interpretation:**
                - **ITE:** {rec['ite_percentage']:.2f}% - The individualized treatment effect shows how much this drug
                  is predicted to help this specific patient compared to no treatment.
                - **Propensity:** {rec['propensity_score']:.3f} - The likelihood of this patient receiving this drug
                  based on their characteristics.
                - **Recommendation:** {recommendation} - Based on the ITE score and baseline efficacy.
                """)
            else:
                st.warning(f"No predictions found for {selected_drug} in {selected_condition} condition.")
                st.info("Try different combinations or check the drug analysis page.")
    
    # Page: Model Performance
    elif page == "📈 Model Performance":
        st.header("Model Performance Analysis")
        
        st.subheader("Methodology: R-Learner for ITE Estimation")
        st.info("""
        This system uses the **R-learner** (Nie & Wager, 2021) for estimating 
        Individualized Treatment Effects (ITEs). The approach:
        
        1. **Propensity Score Modeling:** Estimates P(Treatment=1|X) using Random Forests
        2. **Outcome Modeling:** Estimates E[Y|X] to capture baseline outcomes
        3. **Residualization:** Creates orthogonal features by residualizing treatment and outcome
        4. **ITE Forest:** Fits a causal forest on residuals to estimate heterogeneous effects
        """)
        
        # Performance metrics
        if recommendations:
            stats = calculate_statistics(recommendations)
            
            st.subheader("Prediction Statistics")
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Total Predictions", stats['total_predictions'])
            with col2:
                st.metric("Mean ITE", f"{stats['mean_ite']:.2f}%")
            with col3:
                st.metric("ITE Std Dev", f"{stats['std_ite']:.2f}%")
            with col4:
                st.metric("ITE Range", f"{stats['min_ite']:.2f}% to {stats['max_ite']:.2f}%")
            
            # Distribution visualization
            st.subheader("ITE Distribution")
            if recommendations:
                fig = plot_ite_distribution(recommendations)
                st.plotly_chart(fig, use_container_width=True)
            
            # Recommendation distribution
            st.subheader("Recommendation Distribution")
            col1, col2 = st.columns(2)
            
            with col1:
                recommendation_counts = {
                    'Recommended': stats['positive_recommendations'],
                    'Neutral': stats['neutral_recommendations'],
                    'Not Recommended': stats['negative_recommendations']
                }
                
                fig = px.pie(
                    values=list(recommendation_counts.values()),
                    names=list(recommendation_counts.keys()),
                    title="Recommendation Distribution",
                    color_discrete_map={
                        'Recommended': '#28a745',
                        'Neutral': '#ffc107',
                        'Not Recommended': '#dc3545'
                    }
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                st.markdown("""
                ### Interpretation Guide
                
                **Positive ITE (> 10%):** ✅ Recommended
                - Strong positive treatment effect
                - Drug likely to be effective for this patient
                
                **Neutral ITE (-10% to 10%):** ⚠️ Neutral  
                - Minimal or uncertain treatment effect
                - Consider individual factors or alternatives
                
                **Negative ITE (< -10%):** ❌ Not Recommended
                - Negative treatment effect predicted
                - Patient may benefit from alternatives
                """)
    
    # Page: About
    elif page == "ℹ️ About":
        st.header("About This System")
        
        st.markdown("""
        ## Causal ML Drug Recommender System
        
        This application implements causal machine learning methods to provide personalized
        drug recommendations based on Individualized Treatment Effects (ITEs).
        
        ### Key Features
        
        - 🎯 **Personalized Predictions:** Tailored drug effectiveness estimates for individual patients
        - 📊 **Causal Modeling:** Uses R-learner for robust treatment effect estimation
        - 🔍 **Interpretability:** SHAP-based feature importance for model transparency
        - 💊 **Drug Database:** Analysis of multiple drugs across various medical conditions
        
        ### Methodology
        
        **Based on:** "Causal machine learning for assessing the effectiveness of off-label use 
        of amiodarone in new-onset atrial fibrillation" - Schallmoser et al. (2025)
        
        ### Data Sources
        
        - Training: `drugsComTrain_raw.csv`
        - Testing: `drugsComTest_raw.csv`
        - Reviews dataset with ratings, conditions, and patient feedback
        
        ### Model Architecture
        
        ```
        Input Features
              ↓
        Preprocessing & Feature Engineering
              ↓
        Causal ML Models (R-Learner)
              ├── Propensity Score Model (P(T=1|X))
              ├── Outcome Model (E[Y|X])
              └── ITE Model (Causal Forest)
              ↓
        Individual Treatment Effects
              ↓
        Personalized Recommendations
        ```
        
        ### Metrics
        
        - **ITE (Individualized Treatment Effect):** Predicted change in outcome with treatment
        - **Propensity Score:** Probability of receiving the drug given patient characteristics
        - **Approval Rate:** Percentage of positive reviews for a drug
        - **Mean Rating:** Average effectiveness rating (1-10 scale)
        
        ### Disclaimer
        
        ⚠️ **This system is for educational and research purposes only.**
        
        - Not intended as medical advice
        - Always consult healthcare professionals
        - Predictions are estimates based on historical data
        - Individual outcomes may vary
        
        ### Technical Stack
        
        - **Framework:** Streamlit
        - **ML Libraries:** Scikit-learn, EconML
        - **Visualization:** Plotly
        - **Data Processing:** Pandas, NumPy
        """)


if __name__ == '__main__':
    main()
