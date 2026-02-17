"""
solutions/02_medallion_architecture.py

Paper Reference: Section 5.3 — Data Governance Failure
Solution: Medallion Architecture (Bronze → Silver → Gold) with automated
          data quality assertions at every layer boundary.

Problem Being Solved:
    Cloud migrations consistently destabilize data governance. Lineage breaks,
    audit trails disappear, and data quality degrades when validation logic
    embedded in legacy ETL is not ported to the new architecture.

    The Medallion Architecture solves this by making data quality enforcement
    a structural property of the pipeline — not a downstream check — so bad
    data is caught and quarantined before it contaminates serving layers.

Layer Responsibilities:
    Bronze:  Raw, immutable ingestion. Exactly as received. No transformations.
             Think of it as the audit log — the source of truth for reprocessing.

    Silver:  Cleansed, validated, deduplicated, typed. Schema-enforced.
             Bad records go to a quarantine table, not silently dropped.

    Gold:    Business-ready aggregates and dimensional models.
             Consumed by BI tools, ML pipelines, and real-time serving.

Real-World Reference:
    All three case studies (Netflix, Uber, Capital One) converge on this
    three-layer model. Armbrust et al. (2021) formalized it as a core
    property of the Lakehouse architecture.

Dependencies:
    pip install pyspark great-expectations
"""

from dataclasses import dataclass, field
from datetime import datetime, date
from typing import Optional
import json
import logging

logger = logging.getLogger(__name__)


# ── Configuration ─────────────────────────────────────────────────────────────

@dataclass
class MedallionConfig:
    # Storage paths (S3 / ADLS / GCS)
    bronze_path: str = "s3://data-lake/bronze/orders/"
    silver_path: str = "s3://data-lake/silver/orders/"
    gold_path:   str = "s3://data-lake/gold/order_metrics/"
    quarantine_path: str = "s3://data-lake/quarantine/orders/"

    # Table format
    table_format: str = "iceberg"   # or "hudi" / "delta"
    catalog: str = "glue"           # or "hive" / "nessie"

    # Quality thresholds
    max_null_rate: float = 0.05     # fail if >5% nulls in critical fields
    max_duplicate_rate: float = 0.01
    freshness_sla_hours: int = 1    # alert if Silver is older than 1 hour


config = MedallionConfig()


# ── Data Models ───────────────────────────────────────────────────────────────

@dataclass
class RawOrder:
    """Bronze layer: raw ingested record. No type enforcement — store as-is."""
    order_id: Optional[str]
    customer_id: Optional[str]
    product_id: Optional[str]
    quantity: Optional[str]          # stored as string — validation happens in Silver
    order_date: Optional[str]
    status: Optional[str]
    amount_usd: Optional[str]
    _ingested_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    _source_file: str = ""
    _source_system: str = ""


@dataclass
class CleanOrder:
    """Silver layer: validated, typed, deduplicated record."""
    order_id: str
    customer_id: str
    product_id: str
    quantity: int
    order_date: date
    status: str
    amount_usd: float
    _ingested_at: str = ""
    _processed_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    _source_system: str = ""


@dataclass
class QuarantinedRecord:
    """Failed validation — stored for investigation, not silently dropped."""
    raw_record: dict
    failed_checks: list[str]
    quarantined_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())


# ── Bronze Layer: Raw Ingestion ───────────────────────────────────────────────

class BronzeIngestion:
    """
    Writes raw data to the Bronze layer exactly as received.

    Principles:
    - Never transform, filter, or correct data in Bronze
    - Always append — Bronze is immutable and insert-only
    - Add ingestion metadata (_ingested_at, _source_file, _source_system)
    - Partition by ingestion date for efficient time-range queries
    """

    def ingest(self, raw_records: list[dict], source_system: str, source_file: str) -> int:
        """
        Ingest raw records into Bronze. Returns count of records written.

        In production, this runs as a Spark job:

            df = spark.read.json(source_file)
            df = df.withColumn("_ingested_at", current_timestamp())
                   .withColumn("_source_file", lit(source_file))
                   .withColumn("_source_system", lit(source_system))
                   .withColumn("_ingestion_date", to_date(current_timestamp()))  # partition key

            df.write.format("iceberg") \\
                .mode("append") \\
                .partitionBy("_ingestion_date") \\
                .save(config.bronze_path)
        """
        ingested = []
        for record in raw_records:
            bronze_record = RawOrder(
                order_id=record.get("order_id"),
                customer_id=record.get("customer_id"),
                product_id=record.get("product_id"),
                quantity=str(record.get("quantity", "")),
                order_date=record.get("order_date"),
                status=record.get("status"),
                amount_usd=str(record.get("amount_usd", "")),
                _source_file=source_file,
                _source_system=source_system,
            )
            ingested.append(bronze_record)

        logger.info(f"Bronze: ingested {len(ingested)} records from {source_system}")
        return len(ingested)


# ── Data Quality Checks ───────────────────────────────────────────────────────

class DataQualityChecker:
    """
    Runs a suite of quality assertions on Bronze records before Silver promotion.

    Design principle: quality checks are CODE, not documentation.
    They run automatically on every pipeline execution and fail loudly.

    In production, use Great Expectations or dbt tests for richer assertions.
    """

    def __init__(self, cfg: MedallionConfig):
        self.cfg = cfg
        self.results: list[dict] = []

    def check_not_null(self, records: list[dict], field_name: str) -> "DataQualityChecker":
        """Assert that critical fields have an acceptable null rate."""
        total = len(records)
        if total == 0:
            return self
        nulls = sum(1 for r in records if not r.get(field_name))
        null_rate = nulls / total
        passed = null_rate <= self.cfg.max_null_rate
        self.results.append({
            "check": f"not_null({field_name})",
            "passed": passed,
            "detail": f"{nulls}/{total} null ({null_rate:.1%}) — threshold {self.cfg.max_null_rate:.0%}"
        })
        return self

    def check_no_duplicates(self, records: list[dict], key_field: str) -> "DataQualityChecker":
        """Assert that the record key has an acceptable duplicate rate."""
        total = len(records)
        if total == 0:
            return self
        keys = [r.get(key_field) for r in records if r.get(key_field)]
        duplicates = total - len(set(keys))
        dup_rate = duplicates / total
        passed = dup_rate <= self.cfg.max_duplicate_rate
        self.results.append({
            "check": f"no_duplicates({key_field})",
            "passed": passed,
            "detail": f"{duplicates} duplicates ({dup_rate:.1%}) — threshold {self.cfg.max_duplicate_rate:.0%}"
        })
        return self

    def check_valid_values(self, records: list[dict], field_name: str, valid_values: set) -> "DataQualityChecker":
        """Assert that a categorical field only contains expected values."""
        invalid = [r for r in records if r.get(field_name) and r.get(field_name) not in valid_values]
        passed = len(invalid) == 0
        self.results.append({
            "check": f"valid_values({field_name})",
            "passed": passed,
            "detail": f"{len(invalid)} records with unexpected values" if not passed else "all valid"
        })
        return self

    def check_positive_numeric(self, records: list[dict], field_name: str) -> "DataQualityChecker":
        """Assert that a numeric field contains only positive values."""
        invalid = []
        for r in records:
            try:
                val = float(r.get(field_name, 0))
                if val <= 0:
                    invalid.append(r)
            except (TypeError, ValueError):
                invalid.append(r)
        passed = len(invalid) == 0
        self.results.append({
            "check": f"positive_numeric({field_name})",
            "passed": passed,
            "detail": f"{len(invalid)} records with non-positive or non-numeric values"
        })
        return self

    def get_failed_checks(self) -> list[str]:
        return [r["check"] for r in self.results if not r["passed"]]

    def raise_if_failed(self):
        failed = self.get_failed_checks()
        if failed:
            raise DataQualityError(f"Quality checks failed: {failed}", self.results)

    def print_report(self):
        print("\n── Data Quality Report ──────────────────────────")
        for r in self.results:
            status = "✓" if r["passed"] else "✗"
            print(f"  {status} {r['check']}: {r['detail']}")
        print()


class DataQualityError(Exception):
    def __init__(self, message: str, results: list[dict]):
        super().__init__(message)
        self.results = results


# ── Silver Layer: Cleanse, Validate, Promote ─────────────────────────────────

class SilverProcessor:
    """
    Promotes Bronze records to Silver after validation and type casting.

    Records that fail validation go to the quarantine table — not to Silver,
    and not silently dropped. The quarantine table is:
    1. Auditable (every bad record is preserved with failure reason)
    2. Reprocessable (fix the pipeline logic, replay from quarantine)
    3. Observable (alert when quarantine rate exceeds threshold)
    """

    VALID_STATUSES = {"pending", "processing", "shipped", "delivered", "cancelled", "refunded"}

    def process(self, raw_records: list[dict]) -> tuple[list[CleanOrder], list[QuarantinedRecord]]:
        """
        Returns (clean_records, quarantined_records).

        In production this runs as a Spark job reading from Bronze Iceberg table:

            bronze_df = spark.read.format("iceberg").load(config.bronze_path)
            new_records = bronze_df.filter(
                col("_ingestion_date") == current_date()  # process today's Bronze only
            )
        """
        clean: list[CleanOrder] = []
        quarantine: list[QuarantinedRecord] = []

        for record in raw_records:
            failures = self._validate(record)

            if failures:
                quarantine.append(QuarantinedRecord(
                    raw_record=record,
                    failed_checks=failures
                ))
            else:
                clean.append(self._cast(record))

        quarantine_rate = len(quarantine) / max(len(raw_records), 1)
        logger.info(
            f"Silver: {len(clean)} promoted, {len(quarantine)} quarantined "
            f"({quarantine_rate:.1%} quarantine rate)"
        )

        if quarantine_rate > 0.10:
            logger.warning(
                f"High quarantine rate ({quarantine_rate:.1%}) — "
                "investigate source data or pipeline logic"
            )

        return clean, quarantine

    def _validate(self, record: dict) -> list[str]:
        """Returns list of failed validation rule names. Empty = valid."""
        failures = []

        # Required fields
        for field in ("order_id", "customer_id", "product_id", "order_date", "amount_usd"):
            if not record.get(field):
                failures.append(f"null_{field}")

        # Type checks
        if record.get("quantity"):
            try:
                q = int(record["quantity"])
                if q <= 0:
                    failures.append("quantity_not_positive")
            except ValueError:
                failures.append("quantity_not_numeric")

        if record.get("amount_usd"):
            try:
                a = float(record["amount_usd"])
                if a < 0:
                    failures.append("amount_negative")
            except ValueError:
                failures.append("amount_not_numeric")

        # Domain checks
        if record.get("status") and record["status"] not in self.VALID_STATUSES:
            failures.append(f"invalid_status:{record['status']}")

        # Date format check
        if record.get("order_date"):
            try:
                datetime.strptime(record["order_date"], "%Y-%m-%d")
            except ValueError:
                failures.append("invalid_date_format")

        return failures

    def _cast(self, record: dict) -> CleanOrder:
        """Type-cast a validated raw record to the Silver schema."""
        return CleanOrder(
            order_id=str(record["order_id"]),
            customer_id=str(record["customer_id"]),
            product_id=str(record["product_id"]),
            quantity=int(record["quantity"]),
            order_date=datetime.strptime(record["order_date"], "%Y-%m-%d").date(),
            status=record["status"],
            amount_usd=float(record["amount_usd"]),
            _ingested_at=record.get("_ingested_at", ""),
            _source_system=record.get("_source_system", ""),
        )


# ── Gold Layer: Business Aggregates ──────────────────────────────────────────

class GoldAggregator:
    """
    Builds business-ready aggregates from Silver for BI and ML consumption.

    In production, this is a dbt model or a scheduled Spark job reading from
    the Silver Iceberg table and writing to the Gold layer.

    Example dbt model equivalent (SQL):

        -- models/gold/daily_order_metrics.sql
        SELECT
            order_date,
            status,
            COUNT(*)            AS order_count,
            SUM(amount_usd)     AS total_revenue,
            AVG(amount_usd)     AS avg_order_value,
            SUM(quantity)       AS total_units
        FROM {{ ref('silver_orders') }}
        GROUP BY order_date, status
    """

    def aggregate_daily_metrics(self, clean_orders: list[CleanOrder]) -> list[dict]:
        """Compute daily order metrics — the Gold layer output."""
        from collections import defaultdict

        metrics: dict[tuple, dict] = defaultdict(lambda: {
            "order_count": 0,
            "total_revenue": 0.0,
            "total_units": 0,
        })

        for order in clean_orders:
            key = (str(order.order_date), order.status)
            metrics[key]["order_count"] += 1
            metrics[key]["total_revenue"] += order.amount_usd
            metrics[key]["total_units"] += order.quantity

        result = []
        for (order_date, status), agg in metrics.items():
            result.append({
                "order_date": order_date,
                "status": status,
                "order_count": agg["order_count"],
                "total_revenue": round(agg["total_revenue"], 2),
                "avg_order_value": round(agg["total_revenue"] / agg["order_count"], 2),
                "total_units": agg["total_units"],
                "_computed_at": datetime.utcnow().isoformat(),
            })

        return sorted(result, key=lambda x: (x["order_date"], x["status"]))


# ── End-to-End Pipeline Orchestration ────────────────────────────────────────

def run_pipeline(raw_records: list[dict], source_system: str = "orders_api"):
    """
    Orchestrates the full Bronze → Silver → Gold pipeline.
    In production, each stage is a separate Airflow/Prefect task.
    """
    print("Starting Medallion Pipeline")
    print("=" * 50)

    # Stage 1: Bronze
    bronze = BronzeIngestion()
    count = bronze.ingest(raw_records, source_system=source_system, source_file="batch_001.json")
    print(f"Bronze: {count} records ingested")

    # Stage 2: Quality check on Bronze before Silver promotion
    checker = DataQualityChecker(config)
    checker.check_not_null(raw_records, "order_id") \
           .check_not_null(raw_records, "amount_usd") \
           .check_no_duplicates(raw_records, "order_id") \
           .check_valid_values(raw_records, "status", SilverProcessor.VALID_STATUSES) \
           .check_positive_numeric(raw_records, "amount_usd")
    checker.print_report()

    # Stage 3: Silver
    silver = SilverProcessor()
    clean_orders, quarantined = silver.process(raw_records)
    print(f"Silver: {len(clean_orders)} clean, {len(quarantined)} quarantined")

    if quarantined:
        print("\nQuarantined records:")
        for q in quarantined:
            print(f"  order_id={q.raw_record.get('order_id')} — {q.failed_checks}")

    # Stage 4: Gold
    gold = GoldAggregator()
    metrics = gold.aggregate_daily_metrics(clean_orders)
    print(f"\nGold: {len(metrics)} daily metric rows computed")
    print("\nSample Gold output:")
    for row in metrics[:3]:
        print(f"  {row}")

    return clean_orders, quarantined, metrics


# ── Test Data ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    sample_records = [
        {"order_id": "ORD-001", "customer_id": "C-101", "product_id": "P-55",
         "quantity": "3", "order_date": "2025-06-01", "status": "shipped", "amount_usd": "149.99"},

        {"order_id": "ORD-002", "customer_id": "C-102", "product_id": "P-12",
         "quantity": "1", "order_date": "2025-06-01", "status": "delivered", "amount_usd": "29.50"},

        # Bad record: missing order_id + invalid status
        {"order_id": None, "customer_id": "C-103", "product_id": "P-88",
         "quantity": "2", "order_date": "2025-06-01", "status": "unknown_status", "amount_usd": "75.00"},

        # Bad record: non-numeric amount
        {"order_id": "ORD-004", "customer_id": "C-104", "product_id": "P-22",
         "quantity": "5", "order_date": "2025-06-02", "status": "pending", "amount_usd": "N/A"},

        {"order_id": "ORD-005", "customer_id": "C-105", "product_id": "P-33",
         "quantity": "2", "order_date": "2025-06-02", "status": "processing", "amount_usd": "210.00"},
    ]

    clean, quarantined, metrics = run_pipeline(sample_records)
