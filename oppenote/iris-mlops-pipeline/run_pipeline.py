#!/usr/bin/env python3
"""
Complete MLOps Pipeline: Git + DVC + Feast + MLflow
"""
import subprocess
import sys
import os
from pathlib import Path

def run(cmd, desc, allow_fail=False):
    """Execute command"""
    print(f"\n{'='*70}")
    print(f"🔄 {desc}")
    print(f"{'='*70}")
    result = subprocess.run(cmd, shell=True)
    
    if result.returncode != 0 and not allow_fail:
        print(f"❌ Error: {desc}")
        sys.exit(1)
    print(f"✅ Done: {desc}")
    return result.returncode == 0

def main():
    print("""
    ╔══════════════════════════════════════════════════════════════╗
    ║            IRIS MLOps PIPELINE - FULL DEMONSTRATION          ║
    ║                                                              ║
    ║  🔧 Vertex AI | GCS | Git | DVC | Feast | MLflow           ║
    ╚══════════════════════════════════════════════════════════════╝
    """)
    
    # Step 1: Create datasets
    print("\n" + "="*70)
    print("STEP 1: DATA PREPARATION")
    print("="*70)
    run("python3 create_datasets.py", "Creating iris datasets")
    
    # Step 2: DVC tracking
    print("\n" + "="*70)
    print("STEP 2: DATA VERSION CONTROL (DVC)")
    print("="*70)
    
    if not Path('data/raw/iris_train.csv.dvc').exists():
        run("dvc add data/raw/iris_train.csv", "Tracking train data")
    if not Path('data/raw/iris_test.csv.dvc').exists():
        run("dvc add data/raw/iris_test.csv", "Tracking test data")
    
    run("git add data/raw/*.dvc data/raw/.gitignore", "Staging DVC files", True)
    run("git commit -m 'Track data with DVC' || true", "Committing", True)
    run("dvc push", "Pushing to GCS")
    
    # Step 3: Feast setup
    print("\n" + "="*70)
    print("STEP 3: FEATURE STORE (FEAST)")
    print("="*70)
    run("bash setup_feast.sh", "Setting up Feast")
    
    # Step 4: Train model
    print("\n" + "="*70)
    print("STEP 4: MODEL TRAINING (MLFLOW)")
    print("="*70)
    run("python3 train_model.py", "Training model")
    
    # Step 5: Predictions
    print("\n" + "="*70)
    print("STEP 5: INFERENCE")
    print("="*70)
    run("python3 predict.py", "Making predictions")
    
    # Step 6: Git commit
    print("\n" + "="*70)
    print("STEP 6: VERSION CONTROL (GIT)")
    print("="*70)
    run("git add -A", "Staging changes", True)
    run("git commit -m 'Pipeline run complete' || true", "Committing", True)
    
    print("""
    
    ╔══════════════════════════════════════════════════════════════╗
    ║                ✅ PIPELINE COMPLETED SUCCESSFULLY             ║
    ╚══════════════════════════════════════════════════════════════╝
    
    📊 Results:
       ├─ Data: Versioned in GCS (DVC)
       ├─ Features: Feast (SQLite)
       ├─ Models: MLflow tracking
       └─ Predictions: data/processed/predictions.csv
    
    🔍 Next Steps:
       ├─ MLflow UI: mlflow ui --host 0.0.0.0 --port 5000
       ├─ View predictions: cat data/processed/predictions.csv
       └─ Pull data: dvc pull
    
    🎉 All tools integrated successfully!
    """)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n⚠️  Interrupted")
        sys.exit(1)

