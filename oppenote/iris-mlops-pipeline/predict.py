"""
Make predictions using trained model and Feast features
"""
import pandas as pd
import joblib
from feast import FeatureStore
import os
import glob
import warnings
warnings.filterwarnings('ignore')

def predict_with_feast(customer_ids, timestamps, model_path):
    """Make predictions using Feast features"""
    
    # Load model
    artifacts = joblib.load(model_path)
    model = artifacts['model']
    le = artifacts['label_encoder']
    
    # Initialize Feast
    store = FeatureStore(repo_path="./feature_repo")
    
    # CRITICAL FIX: Ensure timestamps are timezone-naive
    timestamps_naive = pd.to_datetime(timestamps)
    if timestamps_naive.tz is not None:
        timestamps_naive = timestamps_naive.tz_localize(None)
    
    # Create entity dataframe
    entity_df = pd.DataFrame({
        "customer_id": customer_ids,
        "event_timestamp": timestamps_naive
    })
    
    print(f"   Entity DF timestamp dtype: {entity_df['event_timestamp'].dtype}")
    print(f"   First timestamp: {entity_df['event_timestamp'].iloc[0]}")
    
    # Get features from Feast
    try:
        feature_df = store.get_historical_features(
            entity_df=entity_df,
            features=[
                "iris_features:sepal length (cm)",
                "iris_features:sepal width (cm)",
                "iris_features:petal length (cm)",
                "iris_features:petal width (cm)",
            ],
        ).to_df()
    except Exception as e:
        print(f"\n❌ Feast retrieval failed: {e}")
        print("\n💡 Debug info:")
        print(f"   Entity DF dtypes:\n{entity_df.dtypes}")
        print(f"   Entity DF sample:\n{entity_df.head()}")
        raise
    
    # Prepare features
    feature_cols = [
        "sepal length (cm)", 
        "sepal width (cm)", 
        "petal length (cm)", 
        "petal width (cm)"
    ]
    X = feature_df[feature_cols].values
    
    # Predict
    predictions = model.predict(X)
    predicted_species = le.inverse_transform(predictions)
    
    # Create results
    results = pd.DataFrame({
        'customer_id': customer_ids,
        'predicted_species': predicted_species
    })
    
    return results

if __name__ == "__main__":
    print("🔮 Starting Prediction Pipeline\n")
    
    # Load test data
    print("📊 Loading test data...")
    df_test = pd.read_parquet('data/raw/iris_test.parquet')
    
    # CRITICAL: Strip timezone if present
    if pd.api.types.is_datetime64tz_dtype(df_test['event_timestamp']):
        print("   ⚠️  Removing timezone from test data...")
        df_test['event_timestamp'] = df_test['event_timestamp'].dt.tz_localize(None)
    
    print(f"   Test data shape: {df_test.shape}")
    print(f"   Timestamp dtype: {df_test['event_timestamp'].dtype}")
    print(f"   First timestamp: {df_test['event_timestamp'].iloc[0]}")
    
    # Find latest model
    model_files = glob.glob("models/*.pkl")
    if not model_files:
        print("❌ No models found. Run train_model.py first.")
        exit(1)
    
    latest_model = max(model_files, key=os.path.getctime)
    print(f"\n🤖 Using model: {latest_model}")
    
    # Make predictions
    print("\n🔍 Fetching features and predicting...")
    try:
        results = predict_with_feast(
            customer_ids=df_test['customer_id'].tolist(),
            timestamps=df_test['event_timestamp'].tolist(),
            model_path=latest_model
        )
        
        print("\n📊 Predictions:")
        print("="*60)
        print(results.to_string(index=False))
        print("="*60)
        
        # Distribution
        print(f"\n📈 Distribution:")
        for species, count in results['predicted_species'].value_counts().items():
            print(f"   {species}: {count}")
        
        # Save predictions
        os.makedirs('data/processed', exist_ok=True)
        results.to_csv('data/processed/predictions.csv', index=False)
        print(f"\n💾 Saved to: data/processed/predictions.csv")
        
        # Accuracy if ground truth available
        if 'species' in df_test.columns:
            accuracy = (df_test['species'].values == results['predicted_species'].values).mean()
            print(f"\n🎯 Test Accuracy: {accuracy:.2%}")
        
        print("\n✅ Prediction pipeline completed!")
        
    except Exception as e:
        print(f"\n❌ Prediction failed!")
        import traceback
        traceback.print_exc()
        exit(1)
