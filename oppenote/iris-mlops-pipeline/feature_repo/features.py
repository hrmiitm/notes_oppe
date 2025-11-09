"""
Feast feature definitions for iris dataset
"""
from datetime import timedelta
from feast import Entity, FeatureView, Field, FileSource
from feast.types import Float32, String

# Define entity (customer)
customer = Entity(
    name="customer_id",
    description="Customer ID for iris classification",
)

# Define data source (Parquet file)
iris_source = FileSource(
    path="../data/raw/iris_train.parquet",
    timestamp_field="event_timestamp",
)

# Define feature view
iris_features = FeatureView(
    name="iris_features",
    entities=[customer],
    ttl=timedelta(days=365),
    schema=[
        Field(name="sepal length (cm)", dtype=Float32),
        Field(name="sepal width (cm)", dtype=Float32),
        Field(name="petal length (cm)", dtype=Float32),
        Field(name="petal width (cm)", dtype=Float32),
        Field(name="species", dtype=String),
    ],
    online=True,
    source=iris_source,
    tags={"team": "ml_team", "version": "v1"},
)

