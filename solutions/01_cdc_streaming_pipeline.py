"""
solutions/01_cdc_streaming_pipeline.py

Paper Reference: Section 5.2 — The Real-Time Latency Gap
Solution: Change Data Capture (CDC) + Kafka + Apache Flink streaming pipeline

Problem Being Solved:
    Even after cloud migration, many enterprises retain batch-oriented ingestion
    patterns — scheduled Spark jobs running every 15–60 minutes. This creates a
    hidden latency floor. The solution is event sourcing: every database change
    becomes an immutable Kafka event, consumed in real time by downstream systems.

Architecture:
    Source DB (Postgres/MySQL)
        → Debezium (CDC connector, captures row-level changes)
        → Kafka Topic (raw change events)
        → Flink Job (stateful stream processing, enrichment, deduplication)
        → Dual Sink:
            ├── Apache Pinot / ClickHouse  (real-time OLAP serving)
            └── Apache Hudi / Iceberg      (lakehouse Bronze layer)

Real-World Reference:
    Uber's IngestionNext platform replaced batch ingestion with this exact
    pattern, reducing end-to-end data freshness from 24 hours to minutes.
    (Uber Engineering Blog, December 2025)

Dependencies:
    pip install confluent-kafka apache-flink pyflink
"""

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

# ── Configuration ─────────────────────────────────────────────────────────────
# In production, load these from environment variables or a secrets manager

@dataclass
class CDCConfig:
    # Kafka / Confluent
    kafka_bootstrap_servers: str = "localhost:9092"
    kafka_topic_raw: str = "db.public.orders"        # Debezium output topic (format: db.schema.table)
    kafka_topic_enriched: str = "enriched.orders"    # Flink output topic
    kafka_consumer_group: str = "cdc-flink-pipeline"

    # Debezium connector (deployed via Kafka Connect REST API)
    debezium_connector_name: str = "orders-cdc-connector"
    source_db_host: str = "postgres-primary.internal"
    source_db_port: int = 5432
    source_db_name: str = "operations"
    source_db_user: str = "debezium_user"            # Read-only replication user
    source_db_password: str = "{{SECRET}}"           # Never hardcode; use Vault/SSM

    # Sink: Lakehouse (Hudi / Iceberg on S3)
    lakehouse_path: str = "s3://your-data-lake/bronze/orders/"
    table_format: str = "iceberg"                    # or "hudi"

    # Sink: Real-time OLAP
    pinot_broker: str = "pinot-broker.internal:8099"


config = CDCConfig()


# ── Step 1: Deploy Debezium Connector via Kafka Connect REST API ──────────────
# Debezium watches the Postgres WAL (Write-Ahead Log) and publishes every
# INSERT, UPDATE, DELETE as a structured JSON event to a Kafka topic.
# No polling. No scheduled queries. Zero latency overhead on the source DB.

def build_debezium_connector_config(cfg: CDCConfig) -> dict:
    """
    Returns the Kafka Connect REST payload to deploy a Debezium Postgres connector.

    Debezium event structure (before/after pattern):
    {
      "op": "u",           # Operation: c=create, u=update, d=delete, r=read(snapshot)
      "before": { ... },   # Row state BEFORE the change
      "after":  { ... },   # Row state AFTER the change
      "source": {
        "ts_ms": 1700000000000,   # Timestamp of the DB transaction
        "table": "orders",
        "lsn": 123456789          # Log Sequence Number — guaranteed ordering
      }
    }
    """
    return {
        "name": cfg.debezium_connector_name,
        "config": {
            "connector.class": "io.debezium.connector.postgresql.PostgresConnector",
            "database.hostname": cfg.source_db_host,
            "database.port": str(cfg.source_db_port),
            "database.user": cfg.source_db_user,
            "database.password": cfg.source_db_password,
            "database.dbname": cfg.source_db_name,
            "database.server.name": "db",
            "table.include.list": "public.orders,public.customers,public.products",

            # Slot name for Postgres logical replication — must be unique per connector
            "slot.name": "debezium_orders_slot",
            "plugin.name": "pgoutput",

            # Publish schema changes alongside data changes
            "include.schema.changes": "true",

            # Output topic naming: db.schema.table
            "topic.prefix": "db",

            # Snapshot mode: export current table state on first run, then stream changes
            "snapshot.mode": "initial",

            # Key: use the primary key of the source table for Kafka message key
            # This ensures all changes to the same record go to the same Kafka partition
            # (preserving order per entity — critical for correctness)
            "message.key.columns": "public.orders:order_id",

            # Heartbeat interval: keeps the replication slot active even when no changes
            "heartbeat.interval.ms": "30000",
        }
    }


# Pseudocode: deploy the connector
# import requests
# response = requests.post(
#     "http://kafka-connect:8083/connectors",
#     json=build_debezium_connector_config(config),
#     headers={"Content-Type": "application/json"}
# )
# assert response.status_code == 201, f"Connector deploy failed: {response.text}"


# ── Step 2: Flink Stream Processing Job ──────────────────────────────────────
# Flink consumes from the raw Kafka topic, applies stateful transformations,
# deduplicates late-arriving events, and sinks to both the lakehouse and
# the real-time OLAP serving layer.

# NOTE: PyFlink requires a running Flink cluster. This code illustrates the
# logic and structure. For local testing, use Flink's MiniCluster.

def build_flink_pipeline():
    """
    Flink pipeline: Kafka source → transform → dual sink (lakehouse + OLAP).

    Key Flink concepts used:
    - Watermarks: handle late-arriving events (e.g. mobile app events with clock skew)
    - Keyed state: deduplicate based on order_id + source LSN
    - Event time processing: use DB transaction timestamp, not Kafka ingestion time
    """

    # ── PSEUDOCODE (real PyFlink syntax with explanatory comments) ────────────

    # from pyflink.datastream import StreamExecutionEnvironment
    # from pyflink.datastream.connectors.kafka import KafkaSource, KafkaOffsetsInitializer
    # from pyflink.common.watermark_strategy import WatermarkStrategy
    # from pyflink.common import Duration

    # env = StreamExecutionEnvironment.get_execution_environment()
    # env.set_parallelism(4)  # Scale based on Kafka partition count

    # --- Source: Kafka (Debezium CDC events) ---
    # kafka_source = (
    #     KafkaSource.builder()
    #     .set_bootstrap_servers(config.kafka_bootstrap_servers)
    #     .set_topics(config.kafka_topic_raw)
    #     .set_group_id(config.kafka_consumer_group)
    #     .set_starting_offsets(KafkaOffsetsInitializer.earliest())
    #     .set_value_only_deserializer(DebeziumJsonDeserializer())
    #     .build()
    # )

    # --- Watermark strategy: tolerate 30s of event latency ---
    # watermark_strategy = (
    #     WatermarkStrategy
    #     .for_bounded_out_of_orderness(Duration.of_seconds(30))
    #     .with_timestamp_assigner(DebeziumTimestampAssigner())  # use source.ts_ms
    # )

    # --- Build the stream ---
    # stream = env.from_source(kafka_source, watermark_strategy, "Kafka CDC Source")

    # --- Transform ---
    # enriched = (
    #     stream
    #     .filter(lambda event: event["op"] in ("c", "u", "d"))   # skip heartbeats
    #     .key_by(lambda event: event["after"]["order_id"])        # partition by PK
    #     .process(DeduplicateAndEnrichFunction())                  # stateful: dedup + enrich
    # )

    # --- Sink 1: Lakehouse Bronze layer (Hudi/Iceberg on S3) ---
    # enriched.add_sink(
    #     HudiSink(
    #         table_path=config.lakehouse_path,
    #         table_type="MERGE_ON_READ",   # MoR: fast writes, async compaction
    #         record_key_field="order_id",
    #         partition_path_field="ingestion_date",
    #         precombine_field="source_ts_ms",  # use the DB timestamp to resolve conflicts
    #     )
    # )

    # --- Sink 2: Real-time OLAP (Pinot) ---
    # enriched.add_sink(PinotSink(broker=config.pinot_broker, table="orders_realtime"))

    # env.execute("CDC Orders Pipeline")
    pass


# ── Step 3: Deduplication and Enrichment Logic ───────────────────────────────
# This is the most important processing step. CDC streams can produce duplicate
# events under certain failure/retry conditions. We use Flink keyed state to
# track the last-seen LSN per record and discard out-of-order duplicates.

class DebeziumEvent:
    """Parsed representation of a Debezium CDC event."""

    def __init__(self, raw: dict):
        self.op = raw.get("op")                          # c / u / d / r
        self.before = raw.get("before", {})
        self.after = raw.get("after", {})
        self.source_ts_ms = raw["source"]["ts_ms"]       # DB commit timestamp
        self.lsn = raw["source"].get("lsn", 0)           # Log Sequence Number
        self.table = raw["source"]["table"]
        self.ingestion_ts = datetime.utcnow().isoformat()

    def to_unified_record(self) -> dict:
        """
        Produces a unified record regardless of operation type.
        DELETE events produce a tombstone record with is_deleted=True.
        This avoids the need for separate delete handling in downstream consumers.
        """
        record = self.after if self.op != "d" else self.before
        return {
            **record,
            "_op": self.op,
            "_source_ts_ms": self.source_ts_ms,
            "_lsn": self.lsn,
            "_ingestion_ts": self.ingestion_ts,
            "_is_deleted": self.op == "d",
        }


def deduplicate_events(events: list[dict], key_field: str = "order_id") -> list[dict]:
    """
    Deduplication logic: for a batch of events sharing the same key,
    keep only the event with the highest LSN (latest DB state).

    In Flink, this runs as a KeyedProcessFunction with persistent state.
    Here shown as a pure function for readability.

    Args:
        events: list of parsed Debezium events for the same key
        key_field: primary key field name

    Returns:
        Deduplicated list — one record per key, highest LSN wins
    """
    seen: dict[Any, dict] = {}

    for event in events:
        parsed = DebeziumEvent(event)
        key = parsed.after.get(key_field) or parsed.before.get(key_field)

        if key not in seen or parsed.lsn > seen[key]["_lsn"]:
            seen[key] = parsed.to_unified_record()

    return list(seen.values())


# ── Step 4: Validation / smoke test (runs locally) ───────────────────────────

def test_deduplication():
    """Simulate duplicate CDC events and verify deduplication correctness."""

    raw_events = [
        # Two UPDATE events for order_id=42 — only the higher LSN should survive
        {
            "op": "u",
            "before": {"order_id": 42, "status": "pending"},
            "after":  {"order_id": 42, "status": "processing"},
            "source": {"ts_ms": 1700000100000, "lsn": 1001, "table": "orders"}
        },
        {
            "op": "u",
            "before": {"order_id": 42, "status": "processing"},
            "after":  {"order_id": 42, "status": "shipped"},
            "source": {"ts_ms": 1700000200000, "lsn": 1005, "table": "orders"}
        },
        # A separate INSERT for order_id=99
        {
            "op": "c",
            "before": None,
            "after":  {"order_id": 99, "status": "pending"},
            "source": {"ts_ms": 1700000300000, "lsn": 1010, "table": "orders"}
        },
    ]

    result = deduplicate_events(raw_events)

    assert len(result) == 2, f"Expected 2 unique records, got {len(result)}"

    order_42 = next(r for r in result if r["order_id"] == 42)
    assert order_42["status"] == "shipped", "Should keep highest LSN (shipped), not processing"
    assert order_42["_lsn"] == 1005

    order_99 = next(r for r in result if r["order_id"] == 99)
    assert order_99["_op"] == "c"
    assert not order_99["_is_deleted"]

    print("✓ Deduplication test passed")
    print(f"  order_42 final state: {order_42['status']} (LSN {order_42['_lsn']})")
    print(f"  order_99 created: status={order_99['status']}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("CDC Streaming Pipeline — Debezium + Kafka + Flink")
    print("=" * 55)
    print()
    print("Debezium connector config:")
    import json
    print(json.dumps(build_debezium_connector_config(config), indent=2))
    print()
    test_deduplication()
