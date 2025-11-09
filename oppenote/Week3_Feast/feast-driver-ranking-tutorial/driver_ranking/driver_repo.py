from datetime import timedelta

from feast import BigQuerySource, Entity, Feature, FeatureView, ValueType, Field
from feast.types import Float32, Int64

driver = Entity(name="driver_id", join_keys=["driver_id"], value_type=ValueType.INT64,)

driver_stats_source = BigQuerySource(
    table="feast-oss.demo_data.driver_hourly_stats",
    timestamp_field="datetime",
    created_timestamp_column="created",
)

driver_stats_fv = FeatureView(
    name="driver_hourly_stats",
    entities=[driver],
    ttl=timedelta(weeks=52),
    schema=[
        Field(name="conv_rate", dtype=Float32),
        Field(name="acc_rate", dtype=Float32),
        Field(name="avg_daily_trips", dtype=Int64),
    ],
    source=driver_stats_source,
    tags={"team": "driver_performance"},
)
