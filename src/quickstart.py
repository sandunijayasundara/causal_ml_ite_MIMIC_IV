"""
Quick Start Guide - Run this to set up the complete system
"""

import os
import sys
import subprocess
from pathlib import Path

def main():
    print("=" * 70)
    print("Causal ML Drug Recommender System - Quick Setup")
    print("=" * 70)
    print()
    
    # Check Python version
    print("✓ Checking Python version...")
    if sys.version_info < (3, 8):
        print("✗ Python 3.8+ required")
        sys.exit(1)
    print(f"  Using Python {sys.version.split()[0]}")
    print()
    
    # Check data files
    print("✓ Checking data files...")
    required_files = [
        '../input/drugsComTrain_raw.csv',
        '../input/drugsComTest_raw.csv'
    ]
    
    for file in required_files:
        if not Path(file).exists():
            print(f"✗ Missing: {file}")
            sys.exit(1)
        else:
            file_size = Path(file).stat().st_size / (1024**2)
            print(f"  ✓ {file} ({file_size:.1f} MB)")
    print()
    
    # Create directories
    print("✓ Creating directories...")
    dirs = ['../models', '../data']
    for d in dirs:
        Path(d).mkdir(exist_ok=True)
        print(f"  ✓ {d}/")
    print()
    
    # Install dependencies
    print("✓ Installing dependencies...")
    try:
        subprocess.run(
            [sys.executable, '-m', 'pip', 'install', '-q', '-r', '../requirements.txt'],
            check=True,
            capture_output=True
        )
        print("  ✓ Dependencies installed")
    except subprocess.CalledProcessError:
        print("✗ Failed to install dependencies")
        sys.exit(1)
    print()
    
    # Train models
    print("=" * 70)
    print("Training Causal ML Models - This may take 5-30 minutes...")
    print("=" * 70)
    print()
    
    try:
        subprocess.run(
            [sys.executable, 'train_pipeline.py'],
            check=True
        )
        print()
        print("✓ Model training completed!")
    except subprocess.CalledProcessError:
        print("✗ Model training failed")
        sys.exit(1)
    print()
    
    # Ready for dashboard
    print("=" * 70)
    print("✓ Setup Complete!")
    print("=" * 70)
    print()
    print("To launch the interactive dashboard, run:")
    print()
    print("  streamlit run app.py")
    print()
    print("The dashboard will open at: http://localhost:8501")
    print()
    print("Features available:")
    print("  📊 Dashboard Overview    - Global statistics and trends")
    print("  🔍 Drug Analysis         - Individual drug details")
    print("  👤 Patient Prediction    - Personalized recommendations")
    print("  📈 Model Performance     - Statistical analysis")
    print("  ℹ️  About                 - System information")
    print()


if __name__ == '__main__':
    main()
