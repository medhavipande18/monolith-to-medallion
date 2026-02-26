"""
solutions/04_feature_store_setup.py

Paper Reference: Section 5.1 — The AI Readiness Deficit
Solution: Feature Store — centralized computation, storage, and serving of
          ML features, ensuring consistency between training and inference.

Problem Being Solved:
    Without a feature store, ML teams face two critical problems:

    1. Training-serving skew: Features computed differently during training
       (batch Spark job) vs. inference (ad-hoc Python) produce models that
       perform well in training but degrade in production.

    2. Feature duplication: Every ML team recomputes the same features
       (customer lifetime value, order frequency, product affinity) from
       scratch, with slight variations that make models incomparable.

    A feature store solves both: one definition, two paths (batch + online).

Architecture:
    Offline Store (historical features for training):
        Silver Layer (Iceberg/Hudi) → Feature computation (Spark/dbt)
        → Offline store (S3 Parquet, queried by training jobs)

    Online Store (real-time features for inference):
        Same feature definitions → materialized to low-latency KV store
        (Redis, DynamoDB, Cassandra) → served to inference endpoints in <5ms

Real-World Reference:
    Netflix's real-time personalization system depends on a feature store
    to serve features like viewing_history_embedding and content_affinity_score
    at sub-10ms latency. Uber's Michelangelo ML platform pioneered this pattern.

Dependencies:
    pip install feast redis pandas numpy
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Optional
import logging
import json

logger = logging.getLogger(__name__)


# ── Feature Definitions ───────────────────────────────────────────────────────
# In Feast (open-source feature store), feature definitions are written in Python
# and stored in a feature repository (Git). This is the "contract" for ML features.

@dataclass
class FeatureDefinition:
    """
    Defines a single ML feature: its name, type, computation logic,
    and serving requirements.

    In production (using Feast):
        from feast import Feature, FeatureView, Entity, ValueType
        This class mirrors Feast's structure in plain Python.
    """
    name: str
    dtype: str                          # "float", "int", "string", "embedding"
    description: str = ""
    entity: str = ""                    # what entity this feature describes (customer, product)
    ttl_hours: int = 24                 # how long the feature value is valid
    tags: dict = field(default_factory=dict)

    # Computation
    computation_sql: str = ""           # SQL to compute from Silver layer
    depends_on: list[str] = field(default_factory=list)  # upstream feature dependencies


@dataclass
class FeatureView:
    """
    A group of features that share an entity and computation schedule.
    Equivalent to a Feast FeatureView.
    """
    name: str
    entity: str                         # e.g. "customer_id", "product_id"
    features: list[FeatureDefinition]
    ttl: timedelta = field(default_factory=lambda: timedelta(hours=24))
    batch_source: str = ""              # Iceberg/Hudi table path
    stream_source: str = ""            # Kafka topic for real-time updates
    tags: dict = field(default_factory=dict)


# ── Feature Definitions: Customer Entity ─────────────────────────────────────

CUSTOMER_FEATURES = FeatureView(
    name="customer_features",
    entity="customer_id",
    ttl=timedelta(hours=24),
    batch_source="s3://data-lake/silver/customers/",
    stream_source="kafka://customer-events",
    tags={"team": "ml-platform", "domain": "customer"},
    features=[
        FeatureDefinition(
            name="order_count_30d",
            dtype="int",
            entity="customer_id",
            description="Number of orders placed in the last 30 days",
            ttl_hours=24,
            computation_sql="""
                SELECT customer_id,
                       COUNT(*) AS order_count_30d
                FROM silver.orders
                WHERE order_date >= CURRENT_DATE - INTERVAL '30' DAY
                  AND status NOT IN ('cancelled')
                GROUP BY customer_id
            """
        ),
        FeatureDefinition(
            name="avg_order_value_90d",
            dtype="float",
            entity="customer_id",
            description="Average order value (USD) over the last 90 days",
            ttl_hours=24,
            computation_sql="""
                SELECT customer_id,
                       AVG(amount_usd) AS avg_order_value_90d
                FROM silver.orders
                WHERE order_date >= CURRENT_DATE - INTERVAL '90' DAY
                  AND status NOT IN ('cancelled')
                GROUP BY customer_id
            """
        ),
        FeatureDefinition(
            name="days_since_last_order",
            dtype="int",
            entity="customer_id",
            description="Days elapsed since customer's most recent order",
            ttl_hours=6,           # short TTL — changes daily
            computation_sql="""
                SELECT customer_id,
                       DATEDIFF(CURRENT_DATE, MAX(order_date)) AS days_since_last_order
                FROM silver.orders
                GROUP BY customer_id
            """
        ),
        FeatureDefinition(
            name="is_high_value_customer",
            dtype="int",           # boolean stored as int (0/1) for compatibility
            entity="customer_id",
            description="1 if customer's lifetime spend > $1000, else 0",
            depends_on=["avg_order_value_90d", "order_count_30d"],
            computation_sql="""
                SELECT customer_id,
                       CASE WHEN SUM(amount_usd) > 1000 THEN 1 ELSE 0 END AS is_high_value_customer
                FROM silver.orders
                WHERE status NOT IN ('cancelled')
                GROUP BY customer_id
            """
        ),
    ]
)

PRODUCT_FEATURES = FeatureView(
    name="product_features",
    entity="product_id",
    ttl=timedelta(hours=12),
    batch_source="s3://data-lake/silver/products/",
    tags={"team": "ml-platform", "domain": "product"},
    features=[
        FeatureDefinition(
            name="sales_rank_7d",
            dtype="int",
            entity="product_id",
            description="Sales rank (1=best seller) based on units sold in last 7 days",
            computation_sql="""
                SELECT product_id,
                       RANK() OVER (ORDER BY SUM(quantity) DESC) AS sales_rank_7d
                FROM silver.orders
                WHERE order_date >= CURRENT_DATE - INTERVAL '7' DAY
                GROUP BY product_id
            """
        ),
        FeatureDefinition(
            name="return_rate_30d",
            dtype="float",
            entity="product_id",
            description="Proportion of orders returned in last 30 days",
            computation_sql="""
                SELECT product_id,
                       SUM(CASE WHEN status = 'returned' THEN 1 ELSE 0 END)
                         / NULLIF(COUNT(*), 0)::FLOAT AS return_rate_30d
                FROM silver.orders
                WHERE order_date >= CURRENT_DATE - INTERVAL '30' DAY
                GROUP BY product_id
            """
        ),
    ]
)


# ── Feature Store ─────────────────────────────────────────────────────────────

class FeatureStore:
    """
    Minimal feature store implementation demonstrating the core concepts.
    In production, use Feast (open source), Tecton, or Databricks Feature Store.

    Two storage tiers:
    - Offline: full feature history, used for training (point-in-time correct joins)
    - Online:  latest feature values only, used for real-time inference (<5ms)
    """

    def __init__(self):
        self._registry: dict[str, FeatureView] = {}
        # In-memory simulation of online store (replace with Redis in production)
        self._online_store: dict[str, dict[str, Any]] = {}
        # In-memory simulation of offline store (replace with S3 Parquet in production)
        self._offline_store: list[dict] = []

    def register_feature_view(self, feature_view: FeatureView) -> None:
        self._registry[feature_view.name] = feature_view
        logger.info(f"Registered feature view: {feature_view.name} "
                    f"({len(feature_view.features)} features, entity={feature_view.entity})")

    def materialize(self, feature_view_name: str, computed_records: list[dict]) -> int:
        """
        Write computed feature values to both offline and online stores.

        In production (Feast):
            store.materialize_incremental(end_date=datetime.now())

        This reads from the batch source (Iceberg table), computes features,
        and writes to both stores atomically.

        Args:
            feature_view_name: name of the registered FeatureView
            computed_records: [{entity_id: "C-101", feature_name: value, ...}]

        Returns:
            number of entity records materialized
        """
        fv = self._registry.get(feature_view_name)
        if not fv:
            raise ValueError(f"Feature view '{feature_view_name}' not registered")

        feature_names = {f.name for f in fv.features}
        ts = datetime.utcnow().isoformat()

        for record in computed_records:
            entity_id = record.get(fv.entity)
            if not entity_id:
                continue

            # Online store: keyed by (feature_view, entity_id)
            store_key = f"{feature_view_name}:{entity_id}"
            self._online_store[store_key] = {
                k: v for k, v in record.items()
                if k in feature_names or k == fv.entity
            }
            self._online_store[store_key]["_materialized_at"] = ts

            # Offline store: append with timestamp for point-in-time joins
            offline_record = {**record, "_feature_view": feature_view_name, "_event_timestamp": ts}
            self._offline_store.append(offline_record)

        logger.info(f"Materialized {len(computed_records)} records into '{feature_view_name}'")
        return len(computed_records)

    def get_online_features(
        self,
        feature_view_name: str,
        entity_ids: list[str],
        feature_names: Optional[list[str]] = None
    ) -> list[dict]:
        """
        Retrieve the latest feature values for a list of entity IDs.
        This is what inference endpoints call — must be <5ms per entity.

        In production (Feast):
            store.get_online_features(
                features=["customer_features:order_count_30d"],
                entity_rows=[{"customer_id": "C-101"}]
            ).to_dict()

        Args:
            feature_view_name: registered FeatureView name
            entity_ids: list of entity IDs to look up
            feature_names: optional subset of features to return

        Returns:
            list of feature dicts, one per entity_id
        """
        fv = self._registry.get(feature_view_name)
        if not fv:
            raise ValueError(f"Feature view '{feature_view_name}' not registered")

        results = []
        for entity_id in entity_ids:
            store_key = f"{feature_view_name}:{entity_id}"
            record = self._online_store.get(store_key, {fv.entity: entity_id})

            # Check TTL
            mat_at = record.get("_materialized_at")
            if mat_at:
                age = datetime.utcnow() - datetime.fromisoformat(mat_at)
                if age > fv.ttl:
                    logger.warning(f"Stale features for {entity_id}: {age} old (TTL={fv.ttl})")

            if feature_names:
                record = {k: v for k, v in record.items() if k in feature_names or k == fv.entity}

            results.append(record)

        return results

    def get_training_dataset(
        self,
        feature_view_name: str,
        entity_ids: Optional[list[str]] = None
    ) -> list[dict]:
        """
        Retrieve the full feature history for training.
        In production, this is a point-in-time correct join against the offline store
        (Parquet on S3), ensuring features are retrieved as they existed at the
        time of each training label — preventing future data leakage into training.
        """
        fv = self._registry.get(feature_view_name)
        if not fv:
            raise ValueError(f"Feature view '{feature_view_name}' not registered")

        records = [r for r in self._offline_store if r.get("_feature_view") == feature_view_name]

        if entity_ids:
            records = [r for r in records if r.get(fv.entity) in entity_ids]

        logger.info(f"Training dataset: {len(records)} records from '{feature_view_name}'")
        return records


# ── Main: demo ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("Feature Store Demo")
    print("=" * 50)

    # Initialize store and register feature views
    store = FeatureStore()
    store.register_feature_view(CUSTOMER_FEATURES)
    store.register_feature_view(PRODUCT_FEATURES)

    # Simulate computed features (in production, these come from Spark jobs)
    customer_computed = [
        {"customer_id": "C-101", "order_count_30d": 5,  "avg_order_value_90d": 89.50,
         "days_since_last_order": 3, "is_high_value_customer": 1},
        {"customer_id": "C-102", "order_count_30d": 1,  "avg_order_value_90d": 29.50,
         "days_since_last_order": 45, "is_high_value_customer": 0},
        {"customer_id": "C-103", "order_count_30d": 12, "avg_order_value_90d": 210.00,
         "days_since_last_order": 1, "is_high_value_customer": 1},
    ]

    product_computed = [
        {"product_id": "P-55", "sales_rank_7d": 1, "return_rate_30d": 0.02},
        {"product_id": "P-12", "sales_rank_7d": 5, "return_rate_30d": 0.08},
    ]

    # Materialize into both offline and online stores
    store.materialize("customer_features", customer_computed)
    store.materialize("product_features", product_computed)

    # Online serving (inference path — called by the API at prediction time)
    print("\n── Online Feature Retrieval (inference) ──────────────")
    online = store.get_online_features(
        "customer_features",
        entity_ids=["C-101", "C-103"],
        feature_names=["order_count_30d", "is_high_value_customer", "days_since_last_order"]
    )
    for r in online:
        print(f"  {r}")

    # Training dataset retrieval
    print("\n── Offline Training Dataset ──────────────────────────")
    training = store.get_training_dataset("customer_features")
    print(f"  {len(training)} records available for training")
    print(f"  Sample: {training[0]}")
