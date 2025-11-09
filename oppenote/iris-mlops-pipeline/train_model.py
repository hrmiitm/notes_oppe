"""
Train iris classification model with Feast + MLflow
"""
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
from feast import FeatureStore
import os
import warnings
warnings.filterwarnings('ignore')

# MLflow configuration
from mlflow import MlflowClient
mlflow.set_tracking_uri("http://127.0.0.1:8100")
client = MlflowClient(mlflow.get_tracking_uri())
mlflow.set_experiment("iris-classification-pipeline")

def load_features_from_feast(customer_ids, timestamps):
    """Load features from Feast using actual timestamps"""
    store = FeatureStore(repo_path="./feature_repo")
    
    # Create entity dataframe with actual timestamps
    entity_df = pd.DataFrame({
        "customer_id": customer_ids,
        "event_timestamp": timestamps
    })
    
    print(f"   Entity DF timestamp dtype: {entity_df['event_timestamp'].dtype}")
    
    # Get historical features
    feature_df = store.get_historical_features(
        entity_df=entity_df,
        features=[
            "iris_features:sepal length (cm)",
            "iris_features:sepal width (cm)",
            "iris_features:petal length (cm)",
            "iris_features:petal width (cm)",
            "iris_features:species",
        ],
    ).to_df()
    
    return feature_df

def train_model():
    """Train model with MLflow tracking"""
    
    print("🚀 Starting Training Pipeline\n")
    
    with mlflow.start_run(run_name="iris_random_forest") as run:
        
        # Load raw data to get customer IDs and timestamps
        print("📊 Loading training data...")
        df_raw = pd.read_parquet('data/raw/iris_train.parquet')
        print(f"   Raw data shape: {df_raw.shape}")
        print(f"   Timestamp dtype: {df_raw['event_timestamp'].dtype}")
        
        # Get features from Feast
        print("\n🗄️  Fetching features from Feast...")
        train_df = load_features_from_feast(
            customer_ids=df_raw['customer_id'].tolist(),
            timestamps=df_raw['event_timestamp'].tolist()
        )
        print(f"   Features retrieved: {train_df.shape}")
        
        # Prepare features and target
        feature_cols = [
            "sepal length (cm)", 
            "sepal width (cm)", 
            "petal length (cm)", 
            "petal width (cm)"
        ]
        X_train = train_df[feature_cols].values
        y_train = train_df['species'].values
        
        # Encode labels
        le = LabelEncoder()
        y_train_encoded = le.fit_transform(y_train)
        
        print(f"\n🔧 Training Random Forest...")
        print(f"   Samples: {len(X_train)}")
        print(f"   Classes: {le.classes_}")
        
        # Model parameters
        n_estimators = 100
        max_depth = 5
        
        # Log parameters
        mlflow.log_param("model_type", "RandomForestClassifier")
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_param("num_samples", len(X_train))
        mlflow.log_param("num_features", len(feature_cols))
        mlflow.log_param("feature_store", "Feast")
        mlflow.log_param("version_control", "DVC+Git")
        
        # Train model
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42
        )
        model.fit(X_train, y_train_encoded)
        
        # Evaluate
        y_pred = model.predict(X_train)
        accuracy = accuracy_score(y_train_encoded, y_pred)
        
        # Log metrics
        mlflow.log_metric("train_accuracy", accuracy)
        print(f"\n✅ Training Accuracy: {accuracy:.4f}")
        
        # Classification report
        report = classification_report(
            y_train_encoded, 
            y_pred, 
            target_names=le.classes_,
            zero_division=0
        )
        print(f"\n📈 Classification Report:")
        print(report)
        
        # Save artifacts
        with open("classification_report.txt", "w") as f:
            f.write(report)
        mlflow.log_artifact("classification_report.txt")
        os.remove("classification_report.txt")
        
        # Log model
        mlflow.sklearn.log_model(
            model, 
            "model",
            registered_model_name="iris-random-forest"
        )
        
        # Save model locally
        os.makedirs("models", exist_ok=True)
        import joblib
        model_path = f"models/iris_model_{run.info.run_id[:8]}.pkl"
        joblib.dump({
            "model": model, 
            "label_encoder": le,
            "feature_names": feature_cols
        }, model_path)
        
        print(f"\n💾 Model saved: {model_path}")
        print(f"🔗 MLflow Run ID: {run.info.run_id}")
        
        return model, le, run.info.run_id

if __name__ == "__main__":
    model, le, run_id = train_model()
    print("\n✅ Training pipeline completed successfully!")
    print(f"\n🔍 View results: mlflow ui --host 0.0.0.0 --port 5000")

