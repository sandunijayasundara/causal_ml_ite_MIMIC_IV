"""
Causal DAG (Directed Acyclic Graph) for Drug Recommendation System
Visualizes the causal structure underlying the R-learner model
"""

import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np


def create_causal_dag():
    """
    Create and visualize the Causal DAG for the drug recommendation system
    
    DAG Structure:
    X (Patient Characteristics) → T (Treatment/Drug)
    X (Patient Characteristics) → Y (Outcome/Effectiveness)
    T (Treatment/Drug) → Y (Outcome/Effectiveness)
    
    Where:
    - X: Patient characteristics, medical history, demographics
    - T: Drug treatment received (binary: 1 = receive drug, 0 = control)
    - Y: Patient outcome (binary: 1 = effective, 0 = not effective)
    """
    
    # Create directed graph
    dag = nx.DiGraph()
    
    # Add nodes
    dag.add_nodes_from(['X', 'T', 'Y'])
    
    # Add edges (causal relationships)
    dag.add_edges_from([
        ('X', 'T'),  # Confounding: patient characteristics affect treatment selection
        ('X', 'Y'),  # Confounding: patient characteristics affect outcome directly
        ('T', 'Y'),  # Treatment effect: drug affects outcome
    ])
    
    return dag


def visualize_simple_dag():
    """Create a simple, clean DAG visualization"""
    
    fig, ax = plt.subplots(1, 1, figsize=(12, 6))
    
    # Node positions
    pos = {
        'X': (0, 1),
        'T': (1, 2),
        'Y': (2, 1)
    }
    
    # Node colors and labels
    node_colors = {
        'X': '#FF6B6B',  # Red - Confounders
        'T': '#4ECDC4',  # Teal - Treatment
        'Y': '#95E1D3'   # Green - Outcome
    }
    
    node_labels = {
        'X': 'X\nPatient\nCharacteristics',
        'T': 'T\nDrug\nTreatment',
        'Y': 'Y\nPatient\nOutcome'
    }
    
    # Draw nodes
    for node in ['X', 'T', 'Y']:
        circle = plt.Circle(pos[node], 0.25, color=node_colors[node], ec='black', linewidth=2, zorder=3)
        ax.add_patch(circle)
        ax.text(pos[node][0], pos[node][1], node_labels[node], 
               ha='center', va='center', fontsize=11, fontweight='bold', zorder=4)
    
    # Draw edges
    edges_info = [
        (('X', 'T'), 'Confounding\n(affects treatment\nselection)', '#FF6B6B'),
        (('X', 'Y'), 'Confounding\n(affects outcome\ndirectly)', '#FF6B6B'),
        (('T', 'Y'), 'Treatment Effect\n(causal effect)', '#4ECDC4'),
    ]
    
    for (start, end), label, color in edges_info:
        start_pos = pos[start]
        end_pos = pos[end]
        
        # Calculate arrow position
        dx = end_pos[0] - start_pos[0]
        dy = end_pos[1] - start_pos[1]
        
        # Create arrow
        arrow = FancyArrowPatch(
            start_pos, end_pos,
            arrowstyle='->', mutation_scale=25, 
            linewidth=2.5, color=color, zorder=2,
            connectionstyle="arc3,rad=0.1"
        )
        ax.add_patch(arrow)
        
        # Add label
        mid_x = (start_pos[0] + end_pos[0]) / 2 + 0.1
        mid_y = (start_pos[1] + end_pos[1]) / 2 + 0.3
        ax.text(mid_x, mid_y, label, fontsize=9, 
               bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
    
    ax.set_xlim(-0.8, 2.8)
    ax.set_ylim(0.2, 2.8)
    ax.set_aspect('equal')
    ax.axis('off')
    
    plt.title('Causal DAG: Drug Recommendation System\n(Structural Causal Model)', 
             fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    return fig


def visualize_dag_with_explanation():
    """Create DAG with detailed explanation"""
    
    fig = plt.figure(figsize=(14, 10))
    
    # Create grid for layout
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)
    ax_dag = fig.add_subplot(gs[0, :])
    ax_text1 = fig.add_subplot(gs[1, 0])
    ax_text2 = fig.add_subplot(gs[1, 1])
    
    # Draw DAG
    pos = {
        'X': (0.2, 0.7),
        'T': (0.5, 0.9),
        'Y': (0.8, 0.7)
    }
    
    node_colors = {
        'X': '#FF6B6B',
        'T': '#4ECDC4',
        'Y': '#95E1D3'
    }
    
    # Draw on ax_dag
    for node in ['X', 'T', 'Y']:
        circle = plt.Circle(pos[node], 0.06, color=node_colors[node], 
                           ec='black', linewidth=2, zorder=3, transform=ax_dag.transAxes)
        ax_dag.add_patch(circle)
    
    # Draw edges
    edges = [('X', 'T', '#FF6B6B'), ('X', 'Y', '#FF6B6B'), ('T', 'Y', '#4ECDC4')]
    
    for start, end, color in edges:
        x_start, y_start = pos[start]
        x_end, y_end = pos[end]
        
        arrow = FancyArrowPatch(
            (x_start, y_start), (x_end, y_end),
            arrowstyle='->', mutation_scale=20,
            linewidth=2, color=color, zorder=2,
            transform=ax_dag.transAxes,
            connectionstyle="arc3,rad=0.1"
        )
        ax_dag.add_patch(arrow)
    
    # Add labels
    ax_dag.text(0.2, 0.55, 'X\nConfounders', ha='center', fontsize=11, fontweight='bold', transform=ax_dag.transAxes)
    ax_dag.text(0.5, 0.98, 'T\nTreatment', ha='center', fontsize=11, fontweight='bold', transform=ax_dag.transAxes)
    ax_dag.text(0.8, 0.55, 'Y\nOutcome', ha='center', fontsize=11, fontweight='bold', transform=ax_dag.transAxes)
    
    ax_dag.set_xlim(0, 1)
    ax_dag.set_ylim(0, 1)
    ax_dag.axis('off')
    ax_dag.set_title('Causal DAG Structure', fontsize=12, fontweight='bold')
    
    # Add explanations
    ax_text1.axis('off')
    explanation1 = """
CAUSAL RELATIONSHIPS:

1. X → T (Confounding)
   Patient characteristics influence 
   which treatment they receive
   
2. X → Y (Confounding)
   Patient characteristics directly
   affect treatment outcome
   
3. T → Y (Causal Effect)
   Treatment causally affects outcome
   This is what we want to estimate!
    """
    ax_text1.text(0.05, 0.95, explanation1, transform=ax_text1.transAxes,
                 fontsize=10, verticalalignment='top', family='monospace',
                 bbox=dict(boxstyle='round', facecolor='#FFE5E5', alpha=0.8))
    
    ax_text2.axis('off')
    explanation2 = """
R-LEARNER SOLUTION:

The R-learner addresses confounding:

1. PROPENSITY SCORE: e(X) = P(T=1|X)
   Learn treatment assignment model
   
2. OUTCOME MODEL: m(X) = E[Y|X]
   Learn baseline outcome model
   
3. RESIDUALIZATION: Remove confounding
   T_resid = T - e(X)
   Y_resid = Y - m(X)
   
4. ITE ESTIMATION: 
   Fit causal forest on residuals
   Estimate individual effects
    """
    ax_text2.text(0.05, 0.95, explanation2, transform=ax_text2.transAxes,
                 fontsize=10, verticalalignment='top', family='monospace',
                 bbox=dict(boxstyle='round', facecolor='#E5F5F3', alpha=0.8))
    
    plt.suptitle('Causal ML: Drug Recommendation System Architecture', 
                fontsize=14, fontweight='bold', y=0.98)
    
    return fig


def visualize_dag_mermaid():
    """Generate Mermaid diagram code for DAG"""
    
    mermaid_code = """
    graph LR
        X["<b>X: Patient Characteristics</b><br/>- Condition<br/>- Demographics<br/>- Medical History<br/>- Review Features"]
        T["<b>T: Drug Treatment</b><br/>- Received Drug<br/>- Binary: 1/0"]
        Y["<b>Y: Outcome</b><br/>- Effectiveness<br/>- Rating ≥ 7<br/>- Binary: 1/0"]
        
        X -->|Confounding<br/>affects treatment<br/>selection| T
        X -->|Confounding<br/>affects outcome<br/>directly| Y
        T -->|Causal Effect<br/>what we estimate| Y
        
        style X fill:#FF6B6B,stroke:#000,color:#fff
        style T fill:#4ECDC4,stroke:#000,color:#000
        style Y fill:#95E1D3,stroke:#000,color:#000
    """
    
    return mermaid_code


def create_detailed_dag_explanation():
    """Create comprehensive DAG documentation"""
    
    explanation = """
╔════════════════════════════════════════════════════════════════════════════╗
║           CAUSAL DAG FOR DRUG RECOMMENDATION SYSTEM                        ║
║        (Directed Acyclic Graph - Structural Causal Model)                  ║
╚════════════════════════════════════════════════════════════════════════════╝

THE DAG STRUCTURE:
═════════════════════════════════════════════════════════════════════════════

                    X (Confounders)
                   /   \\
                  /     \\
                 ↓       ↓
                T(2)    Y(3)
                 \\      /
                  \\    /
                   ↓  ↓
                [Causal Effect]


NODES:
═════════════════════════════════════════════════════════════════════════════

✓ X - Patient Characteristics (Confounders)
  • Medical condition
  • Demographics (age, gender)
  • Review text features (length, word count)
  • Temporal features (year, month)
  • Medical history
  
  These are PRE-TREATMENT variables that affect BOTH treatment selection
  and outcome

✓ T - Drug Treatment (Binary)
  • 1 = Patient receives the drug
  • 0 = Patient doesn't receive the drug
  
  This is the INTERVENTION we want to evaluate

✓ Y - Patient Outcome (Binary)
  • 1 = Effective (rating ≥ 7/10)
  • 0 = Not effective (rating < 7/10)
  
  This is what we want to PREDICT


EDGES (Causal Relationships):
═════════════════════════════════════════════════════════════════════════════

1. X → T (CONFOUNDING BIAS)
   ────────────────────────────────────────────────────────────────────────
   Patient characteristics affect which drug they receive
   
   Example: Patients with severe conditions are more likely to receive
            stronger drugs, creating selection bias
   
   Why it matters: If we ignore X, we'll confound treatment effect with
                  patient severity effects

2. X → Y (DIRECT EFFECT)
   ────────────────────────────────────────────────────────────────────────
   Patient characteristics directly affect treatment outcome
   
   Example: Younger patients may recover better regardless of treatment
            due to natural immune response
   
   Why it matters: X influences Y both directly AND through T,
                  creating confounding

3. T → Y (CAUSAL EFFECT - TARGET)
   ────────────────────────────────────────────────────────────────────────
   Drug treatment causally affects patient outcome
   
   Example: Taking the drug increases probability of recovery
   
   Why it matters: This is the TREATMENT EFFECT we want to estimate!
                  It's what goes into ITE (Individualized Treatment Effect)


THE CONFOUNDING PROBLEM:
═════════════════════════════════════════════════════════════════════════════

Without controlling for X, we observe:
   
   Observed Association: T -obs-> Y
   = Direct Effect (T→Y) + Confounding Bias (T←X→Y)
   
   This MIXES treatment effect with confounder effects!
   
   Solution: R-LEARNER uses residualization to remove confounding
   

THE R-LEARNER SOLUTION:
═════════════════════════════════════════════════════════════════════════════

Stage 1: Learn Propensity Score
   e(X) = P(T=1|X)
   → Understand treatment assignment mechanism
   → Identify balanced covariates
   
Stage 2: Learn Outcome Model  
   m(X) = E[Y|X]
   → Predict baseline outcome without treatment
   → Remove direct effect of X on Y
   
Stage 3: Residualization
   T_resid = T - e(X)        ← Treatment residual
   Y_resid = Y - m(X)        ← Outcome residual
   → Remove confounding by X
   
Stage 4: Causal Forest
   ITE(X) = CausalForest(X, Y_resid, T_resid)
   → Estimate heterogeneous treatment effects
   → Personalized effectiveness predictions


MATHEMATICAL FORMULATION:
═════════════════════════════════════════════════════════════════════════════

R-Learner minimizes:
   
   Σᵢ [Yᵢ - m̂(Xᵢ) - τ(Xᵢ)(Tᵢ - ê(Xᵢ))]²
   
   Where:
   • Yᵢ = outcome for patient i
   • m̂(Xᵢ) = predicted baseline outcome
   • τ(Xᵢ) = Individual Treatment Effect (ITE) [TARGET]
   • Tᵢ = treatment indicator
   • ê(Xᵢ) = propensity score


IDENTIFYING ASSUMPTIONS:
═════════════════════════════════════════════════════════════════════════════

1. UNCONFOUNDEDNESS
   No unmeasured confounders: │No U→T, U→Y
   → All confounders in X captured
   
2. OVERLAP (POSITIVITY)
   0 < P(T=1|X) < 1
   → All patients have chance of getting any treatment
   
3. SUTVA
   No interference between patients
   → One patient's treatment doesn't affect another's outcome
   
4. CONSISTENCY
   Treatment well-defined
   → No hidden versions of treatment


INTUITION:
═════════════════════════════════════════════════════════════════════════════

Think of it like a clinical trial:

Traditional Randomized Trial:
   → Randomly assign T (breaks X→T link)
   → Compare outcomes
   ✓ Clean causal effect, but expensive

Observational Study with R-Learner:
   → Use existing data (not randomized)
   → Learn treatment & outcome models
   → Remove confounding statistically
   → Estimate ITE
   ✓ Cheaper, but requires careful assumptions


EXAMPLE APPLICATION - DRUG RECOMMENDATION:
═════════════════════════════════════════════════════════════════════════════

Patient with Depression considering Aspirin:

X (Confounders):
  • Condition: Depression
  • Age: 45 years
  • Prior treatments: 3
  
T (Treatment):
  • Receives Aspirin? Maybe

Y (Outcome):
  • Will rating be ≥7? Unknown

R-Learner Estimation:

1. P(T=1|X) = 0.45  (45% chance of receiving this drug)
2. E[Y|X] = 0.55     (55% baseline success rate)
3. Residuals computed, confounding removed
4. ITE(X) = +0.12    (12% improvement from this drug)

Interpretation:
   "This drug is predicted to be 12% more effective for THIS specific
    patient than for an average patient, after accounting for their
    medical characteristics."


HETEROGENEOUS EFFECTS:
═════════════════════════════════════════════════════════════════════════════

Different patients may benefit differently:

Patient A: ITE = +25%  ✅ Strong benefit
Patient B: ITE = +5%   ⚠️ Mild benefit  
Patient C: ITE = -10%  ❌ Potential harm

→ Personalized medicine!
→ Target treatment to who benefits most
→ Avoid harm in others


IMPLEMENTATION IN R-LEARNER:
═════════════════════════════════════════════════════════════════════════════

class CausalDrugRecommender:
    
    def fit_r_learner(X, T, y):
        # Stage 1
        e_model = RandomForestClassifier().fit(X, T)  # P(T=1|X)
        
        # Stage 2
        m_model = RandomForestRegressor().fit(X, y)    # E[Y|X]
        
        # Stage 3
        T_resid = T - e_model.predict_proba(X)[:,1]
        y_resid = y - m_model.predict(X)
        
        # Stage 4  
        tau_model = CausalForest().fit(X, y_resid, T_resid)
        
        return tau_model  # Estimates ITE


VALIDATION:
═════════════════════════════════════════════════════════════════════════════

R-Learner validates:
✓ Cross-validation for stability
✓ External validation on test set
✓ Effect score analysis
✓ Concordance checking
✓ Robustness to model misspecification


═════════════════════════════════════════════════════════════════════════════
See causal_drug_recommender.py for implementation details
═════════════════════════════════════════════════════════════════════════════
"""
    
    return explanation


if __name__ == '__main__':
    import os
    
    print(create_detailed_dag_explanation())
    
    # Save visualizations
    print("\n" + "="*80)
    print("Generating DAG Visualizations...")
    print("="*80 + "\n")
    
    # Simple DAG
    fig1 = visualize_simple_dag()
    output_path1 = os.path.join(os.path.dirname(__file__), '../', 'causal_dag_simple.png')
    fig1.savefig(output_path1, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_path1}")
    
    # DAG with explanation
    fig2 = visualize_dag_with_explanation()
    output_path2 = os.path.join(os.path.dirname(__file__), '../', 'causal_dag_detailed.png')
    fig2.savefig(output_path2, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_path2}")
    
    # Mermaid diagram
    mermaid = visualize_dag_mermaid()
    output_path3 = os.path.join(os.path.dirname(__file__), '../', 'causal_dag_mermaid.txt')
    with open(output_path3, 'w') as f:
        f.write(mermaid)
    print(f"✓ Saved: {output_path3}")
    
    print("\n✓ All DAG visualizations generated successfully!")
