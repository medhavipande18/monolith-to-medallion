"""
framework/07_iceberg_table_setup.py

Paper Reference: Section 6, Phase 2 — Foundation Architecture
Solution: Apache Iceberg table creation, schema evolution, time travel,
          and partition management — the open table format foundation
          for the modern data lakehouse.

Problem Being Solved:
    The choice of table format is one of the most consequential architectural
    decisions in a cloud data platform. It determines:
    - Whether you can update/delete records (ACID transactions)
    - Whether you can evolve schemas without rewriting data
    - Whether you can query historical states (time travel)
    - Whether you are locked into a single compute engine (vendor lock-in)

    Apache Iceberg provides all four without vendor lock-in:
    any engine that supports Iceberg (Spark, Flink, Trino, DuckDB, Snowflake,
    BigQuery, Athena) can read and write the same table.

Why Iceberg Over Delta Lake or Hudi:
    - Delta Lake: strong Databricks integration, largest installed base (60%+ Fortune 500),
      but Databricks still plays a large governance role in the project.
    - Apache Hudi: best for high-frequency upsert workloads (Uber's use case).
      Superior merge-on-read performance for CDC-heavy pipelines.
    - Apache Iceberg: broadest cross-engine compatibility; all three major clouds
      now offer native Iceberg support. Databricks acquired Tabular (Iceberg's
      creators) for >$1B in 2024. Best choice for multi-engine or multi-cloud.

Real-World Reference:
    Netflix created Iceberg in 2017 to solve Hive's limitations at exabyte scale.
    It is now the de facto standard for new lakehouse deployments.
    (Shiran, Hughes & Merced, "Apache Iceberg: The Definitive Guide", O'Reilly 2024)

Dependencies:
    pip install pyspark pyiceberg
    Or use AWS Glue / Athena / Databricks for managed Iceberg.
"""

from dataclasses import dataclass, field
from datetime import datetime, date
from typing import Any, Optional
from enum import Enum
import logging
import json

logger = logging.getLogger(__name__)


# ── Iceberg Core Concepts (Pure Python representation) ───────────────────────
# These mirror the actual Iceberg spec so you understand what the managed
# services (Glue, Athena, Databricks) are doing under the hood.

class IcebergType(str, Enum):
    BOOLEAN = "boolean"
    INT     = "int"
    LONG    = "long"
    FLOAT   = "float"
    DOUBLE  = "double"
    DECIMAL = "decimal(18,2)"
    DATE    = "date"
    TIME    = "time"
    TIMESTAMP = "timestamp"
    STRING  = "string"
    UUID    = "uuid"
    BINARY  = "binary"
    LIST    = "list"
    MAP     = "map"
    STRUCT  = "struct"


@dataclass
class IcebergField:
    field_id: int           # immutable numeric ID — THIS is the real field identity in Iceberg
    name: str               # human-readable name — CAN change without breaking the table
    type: IcebergType
    required: bool = False  # True = NOT NULL
    doc: str = ""

    # Key insight: Iceberg tracks fields by field_id, not by name.
    # This is why renaming a column in Iceberg is a metadata-only operation
    # and does NOT require rewriting any data files.


@dataclass
class IcebergSchema:
    schema_id: int
    fields: list[IcebergField]
    schema_created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())

    def field_by_id(self, field_id: int) -> Optional[IcebergField]:
        return next((f for f in self.fields if f.field_id == field_id), None)

    def field_by_name(self, name: str) -> Optional[IcebergField]:
        return next((f for f in self.fields if f.name == name), None)


@dataclass
class PartitionSpec:
    """
    Defines how the table is partitioned for query pruning.

    Iceberg supports partition evolution — you can change the partition
    scheme without rewriting existing data. Old data stays on the old
    partitioning; new data uses the new partitioning. Iceberg handles both.

    This is impossible in Hive (requires full table rewrite) and is one of
    Iceberg's key differentiators.
    """
    spec_id: int
    transforms: list[dict]    # e.g. [{"field": "event_date", "transform": "day"}]

    # Transform types:
    # "identity" — partition on exact field value (low-cardinality fields like status)
    # "year"     — partition by year of a date/timestamp field
    # "month"    — partition by month
    # "day"      — partition by day (most common for time-series data)
    # "hour"     — partition by hour (high-frequency streaming data)
    # "bucket"   — hash-partition into N buckets (for high-cardinality fields)
    # "truncate"  — partition on string prefix


@dataclass
class IcebergSnapshot:
    """
    Every write to an Iceberg table creates a new snapshot.
    This is the foundation of time travel and ACID transactions.

    A snapshot is a complete, atomic view of the table at a point in time.
    It contains a manifest list pointing to all data files.
    """
    snapshot_id: int
    parent_snapshot_id: Optional[int]
    sequence_number: int             # monotonically increasing — defines table history order
    timestamp_ms: int                # wall-clock time of the commit
    operation: str                   # "append", "replace", "overwrite", "delete"
    summary: dict                    # stats: added-files, added-records, etc.
    manifest_list_path: str          # S3 path to the manifest list file


@dataclass
class IcebergTable:
    """
    Represents an Iceberg table's metadata.
    In production, this is stored in the catalog (Glue, Hive Metastore, Nessie).
    """
    table_name: str
    location: str                   # S3 / ADLS / GCS path
    current_schema: IcebergSchema
    partition_spec: PartitionSpec
    snapshots: list[IcebergSnapshot] = field(default_factory=list)
    current_snapshot_id: Optional[int] = None
    properties: dict = field(default_factory=dict)

    def current_snapshot(self) -> Optional[IcebergSnapshot]:
        if self.current_snapshot_id is None:
            return None
        return next((s for s in self.snapshots if s.snapshot_id == self.current_snapshot_id), None)

    def snapshot_at(self, timestamp_ms: int) -> Optional[IcebergSnapshot]:
        """Time travel: find the snapshot that was current at a given time."""
        candidates = [s for s in self.snapshots if s.timestamp_ms <= timestamp_ms]
        return max(candidates, key=lambda s: s.timestamp_ms, default=None)


# ── Table Builder ─────────────────────────────────────────────────────────────

class IcebergTableBuilder:
    """
    Builds Iceberg table configurations and generates the equivalent
    Spark SQL / PyIceberg / AWS Glue DDL.
    """

    def build_orders_table(self) -> IcebergTable:
        """
        Define the Silver-layer orders table with:
        - Immutable field IDs (schema evolution safe)
        - Day-level date partitioning (query pruning)
        - Properties for compaction and retention
        """
        schema = IcebergSchema(
            schema_id=1,
            fields=[
                IcebergField(1,  "order_id",      IcebergType.STRING,    required=True,  doc="Primary key"),
                IcebergField(2,  "customer_id",   IcebergType.STRING,    required=True,  doc="FK to customers"),
                IcebergField(3,  "product_id",    IcebergType.STRING,    required=True),
                IcebergField(4,  "quantity",      IcebergType.INT,       required=True),
                IcebergField(5,  "order_date",    IcebergType.DATE,      required=True,  doc="Partition field"),
                IcebergField(6,  "status",        IcebergType.STRING,    required=True),
                IcebergField(7,  "amount_usd",    IcebergType.DECIMAL,   required=True),
                IcebergField(8,  "ingested_at",   IcebergType.TIMESTAMP, required=False),
                IcebergField(9,  "source_system", IcebergType.STRING,    required=False),
            ]
        )

        partition_spec = PartitionSpec(
            spec_id=1,
            transforms=[
                {"field": "order_date", "transform": "day"},   # partition by day
            ]
        )

        return IcebergTable(
            table_name="silver.orders",
            location="s3://data-lake/silver/orders/",
            current_schema=schema,
            partition_spec=partition_spec,
            properties={
                "write.format.default": "parquet",
                "write.parquet.compression-codec": "snappy",
                # Auto-compaction: merge small files into larger ones (default: 128MB target)
                "write.target-file-size-bytes": str(128 * 1024 * 1024),
                # Snapshot retention: keep 7 days of history for time travel
                "history.expire.min-snapshots-to-keep": "5",
                "history.expire.max-snapshot-age-ms": str(7 * 24 * 60 * 60 * 1000),
            }
        )

    def generate_spark_sql(self, table: IcebergTable) -> str:
        """
        Generate the Spark SQL DDL to create this Iceberg table.
        Run this in a Spark session or Databricks notebook.
        """
        type_map = {
            IcebergType.STRING: "STRING",
            IcebergType.INT: "INT",
            IcebergType.LONG: "BIGINT",
            IcebergType.FLOAT: "FLOAT",
            IcebergType.DOUBLE: "DOUBLE",
            IcebergType.DECIMAL: "DECIMAL(18,2)",
            IcebergType.DATE: "DATE",
            IcebergType.TIMESTAMP: "TIMESTAMP",
            IcebergType.BOOLEAN: "BOOLEAN",
        }

        field_defs = []
        for f in table.current_schema.fields:
            sql_type = type_map.get(f.type, "STRING")
            nullable = "" if f.required else ""
            comment = f" COMMENT '{f.doc}'" if f.doc else ""
            field_defs.append(f"    {f.name} {sql_type}{comment}")

        partition_cols = [t["field"] for t in table.partition_spec.transforms]
        partition_clause = f"PARTITIONED BY (days({', '.join(partition_cols)}))"

        props = "\n".join(
            f"    '{k}' = '{v}',"
            for k, v in table.properties.items()
        ).rstrip(",")

        return f"""-- Create Iceberg table: {table.table_name}
-- Catalog: AWS Glue (replace 'glue' with 'spark_catalog' for Databricks)

CREATE TABLE IF NOT EXISTS glue.{table.table_name} (
{chr(10).join(field_defs)}
)
USING iceberg
LOCATION '{table.location}'
{partition_clause}
TBLPROPERTIES (
{props}
);"""

    def generate_time_travel_queries(self, table: IcebergTable) -> str:
        """Generate example time travel SQL queries for this table."""
        return f"""-- ── Time Travel Queries for {table.table_name} ──────────────────────

-- Query table as it was yesterday
SELECT * FROM glue.{table.table_name}
TIMESTAMP AS OF (current_timestamp() - INTERVAL 1 DAY)
WHERE order_date = '2025-06-01';

-- Query table at a specific snapshot ID
SELECT * FROM glue.{table.table_name} VERSION AS OF 8754329012345;

-- Compare current vs yesterday (useful for debugging pipeline issues)
WITH current AS (
    SELECT order_id, amount_usd FROM glue.{table.table_name}
    WHERE order_date = '2025-06-01'
),
yesterday AS (
    SELECT order_id, amount_usd FROM glue.{table.table_name}
    TIMESTAMP AS OF (current_timestamp() - INTERVAL 1 DAY)
    WHERE order_date = '2025-06-01'
)
SELECT
    c.order_id,
    c.amount_usd AS current_amount,
    y.amount_usd AS yesterday_amount,
    c.amount_usd - y.amount_usd AS delta
FROM current c
JOIN yesterday y ON c.order_id = y.order_id
WHERE c.amount_usd != y.amount_usd;

-- View table history (all snapshots)
SELECT * FROM glue.{table.table_name}.history;

-- View table snapshots with row counts
SELECT * FROM glue.{table.table_name}.snapshots;

-- View files in the current snapshot (for storage diagnostics)
SELECT file_path, record_count, file_size_in_bytes
FROM glue.{table.table_name}.files
ORDER BY file_size_in_bytes DESC;"""

    def generate_schema_evolution_examples(self, table: IcebergTable) -> str:
        """
        Generate schema evolution SQL — Iceberg's killer feature.
        All of these are metadata-only operations: NO data files are rewritten.
        """
        return f"""-- ── Schema Evolution for {table.table_name} ──────────────────────────
-- All operations below are metadata-only (no data rewrite).
-- This is only possible with Iceberg (not plain Hive tables).

-- 1. Add a new nullable column (backward compatible)
ALTER TABLE glue.{table.table_name}
ADD COLUMN discount_pct DOUBLE COMMENT 'Order-level discount percentage';

-- 2. Rename a column (does NOT change the underlying field_id — safe for all readers)
ALTER TABLE glue.{table.table_name}
RENAME COLUMN amount_usd TO order_value_usd;

-- 3. Change partition scheme — future writes use new scheme, old data is unchanged
--    (This is IMPOSSIBLE in Hive without a full table rewrite)
ALTER TABLE glue.{table.table_name}
ADD PARTITION FIELD months(order_date);   -- add month partitioning alongside day

-- 4. Drop a column (sets field as optional, old readers still work)
ALTER TABLE glue.{table.table_name}
DROP COLUMN source_system;

-- 5. Evolve a type (widening only — e.g. INT to BIGINT)
ALTER TABLE glue.{table.table_name}
ALTER COLUMN quantity TYPE BIGINT;

-- ── Table Maintenance ─────────────────────────────────────────────────────────

-- Compact small files (run daily as a maintenance job)
CALL glue.system.rewrite_data_files(
    table => '{table.table_name}',
    strategy => 'binpack',
    options => map('target-file-size-bytes', '134217728')  -- 128MB
);

-- Expire old snapshots (keep 7 days)
CALL glue.system.expire_snapshots(
    table => '{table.table_name}',
    older_than => TIMESTAMP '2025-06-01 00:00:00',
    retain_last => 5
);

-- Remove orphan files (files not referenced by any snapshot)
CALL glue.system.remove_orphan_files(
    table => '{table.table_name}',
    older_than => TIMESTAMP '2025-06-01 00:00:00'
);"""


# ── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("Apache Iceberg Table Setup")
    print("=" * 50)

    builder = IcebergTableBuilder()
    table = builder.build_orders_table()

    print(f"\nTable: {table.table_name}")
    print(f"Location: {table.location}")
    print(f"Fields: {len(table.current_schema.fields)}")
    print(f"Partition: {table.partition_spec.transforms}")

    print("\n── Spark SQL DDL ────────────────────────────────────────────────")
    print(builder.generate_spark_sql(table))

    print("\n── Time Travel Queries ──────────────────────────────────────────")
    print(builder.generate_time_travel_queries(table))

    print("\n── Schema Evolution ─────────────────────────────────────────────")
    print(builder.generate_schema_evolution_examples(table))
