"""
solutions/03_data_contracts.py

Paper Reference: Section 5.3 — Data Governance Failure
                 Section 5.1 — AI Readiness Deficit
Solution: Data Contracts — schema agreements between producers and consumers
          enforced at the pipeline boundary.

Problem Being Solved:
    Without contracts, data pipelines are implicit agreements. A producer
    changes a field name, drops a column, or changes a type — and downstream
    consumers (BI dashboards, ML models, feature stores) break silently or
    produce wrong results. This is one of the primary causes of post-migration
    data trust erosion.

    Data contracts make this agreement explicit, versioned, and machine-enforceable.

What a Data Contract Contains:
    1. Schema definition (fields, types, nullability)
    2. Quality SLAs (freshness, null rate, uniqueness)
    3. Ownership (who is responsible for this dataset)
    4. Compatibility rules (backward/forward schema evolution)
    5. Version history

Real-World Analogy:
    Think of it as an API contract — but for data.
    Just as a REST API has a documented interface that producers must uphold,
    a data contract formalizes what consumers can depend on.

Dependencies:
    pip install jsonschema pydantic
"""

from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Optional
import json
import logging

logger = logging.getLogger(__name__)


# ── Contract Primitives ───────────────────────────────────────────────────────

class FieldType(str, Enum):
    STRING = "string"
    INTEGER = "integer"
    FLOAT = "float"
    BOOLEAN = "boolean"
    DATE = "date"           # YYYY-MM-DD
    TIMESTAMP = "timestamp" # ISO 8601
    ARRAY = "array"
    MAP = "map"


class CompatibilityMode(str, Enum):
    """
    Schema evolution rules — mirrors Apache Avro / Confluent Schema Registry conventions.

    BACKWARD:  New schema can read data written with the old schema.
               (Consumers can be upgraded before producers)
    FORWARD:   Old schema can read data written with the new schema.
               (Producers can be upgraded before consumers)
    FULL:      Both backward and forward compatible. Safest default.
    NONE:      No compatibility enforced. Use only for development.
    """
    BACKWARD = "backward"
    FORWARD = "forward"
    FULL = "full"
    NONE = "none"


@dataclass
class FieldContract:
    """Definition of a single field in a data contract."""
    name: str
    type: FieldType
    nullable: bool = False
    description: str = ""
    example: Any = None

    # Quality constraints
    min_value: Optional[float] = None    # for numeric fields
    max_value: Optional[float] = None
    max_length: Optional[int] = None     # for string fields
    allowed_values: Optional[list] = None  # for categorical fields
    regex_pattern: Optional[str] = None    # for format validation (email, phone etc.)

    def validate_value(self, value: Any) -> list[str]:
        """Validate a single value against this field's contract. Returns list of violations."""
        violations = []

        if value is None:
            if not self.nullable:
                violations.append(f"{self.name}: null value not allowed")
            return violations  # no further checks on null

        # Type check
        type_map = {
            FieldType.STRING: str,
            FieldType.INTEGER: int,
            FieldType.FLOAT: (int, float),
            FieldType.BOOLEAN: bool,
        }
        expected_type = type_map.get(self.type)
        if expected_type and not isinstance(value, expected_type):
            violations.append(f"{self.name}: expected {self.type.value}, got {type(value).__name__}")
            return violations  # skip further checks if type is wrong

        # Range checks (numeric)
        if self.min_value is not None and isinstance(value, (int, float)):
            if value < self.min_value:
                violations.append(f"{self.name}: {value} < min_value {self.min_value}")
        if self.max_value is not None and isinstance(value, (int, float)):
            if value > self.max_value:
                violations.append(f"{self.name}: {value} > max_value {self.max_value}")

        # Length check (string)
        if self.max_length is not None and isinstance(value, str):
            if len(value) > self.max_length:
                violations.append(f"{self.name}: length {len(value)} > max_length {self.max_length}")

        # Allowed values
        if self.allowed_values is not None and value not in self.allowed_values:
            violations.append(f"{self.name}: '{value}' not in allowed_values {self.allowed_values}")

        # Regex
        if self.regex_pattern is not None and isinstance(value, str):
            import re
            if not re.match(self.regex_pattern, value):
                violations.append(f"{self.name}: '{value}' does not match pattern '{self.regex_pattern}'")

        return violations


@dataclass
class QualitySLA:
    """Dataset-level quality commitments that the producer must uphold."""
    max_null_rate: float = 0.01          # max 1% nulls across all non-nullable fields
    max_duplicate_rate: float = 0.001   # max 0.1% duplicate primary keys
    freshness_sla_minutes: int = 60     # data must be no older than 60 minutes
    min_row_count: int = 1              # alert if dataset is empty
    max_schema_change_without_version: bool = True  # breaking changes require version bump


@dataclass
class DataContract:
    """
    A complete data contract between a producer (data team) and consumers (BI, ML, etc.)

    This is the core artifact. It is:
    - Stored in version control (Git) alongside the pipeline code
    - Validated automatically on every pipeline run
    - The source of truth for what downstream systems can depend on
    """
    # Identity
    contract_id: str                            # unique identifier, e.g. "orders.v2"
    dataset_name: str                           # human-readable name
    version: str                                # semantic version: "2.1.0"
    status: str = "active"                      # active / deprecated / draft

    # Ownership
    producer_team: str = ""                     # team responsible for producing this data
    owner_email: str = ""
    slack_channel: str = ""
    documentation_url: str = ""

    # Schema
    fields: list[FieldContract] = field(default_factory=list)
    primary_key: list[str] = field(default_factory=list)  # list of field names forming the PK

    # Quality
    sla: QualitySLA = field(default_factory=QualitySLA)

    # Evolution
    compatibility: CompatibilityMode = CompatibilityMode.FULL
    changelog: list[str] = field(default_factory=list)

    # Metadata
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    effective_date: str = ""
    deprecated_date: Optional[str] = None

    def get_field(self, name: str) -> Optional[FieldContract]:
        return next((f for f in self.fields if f.name == name), None)

    def validate_record(self, record: dict) -> list[str]:
        """
        Validate a single record against all field contracts.
        Returns list of violation messages. Empty = valid.
        """
        violations = []

        # Check for unknown fields (may indicate producer added fields without contract update)
        contract_fields = {f.name for f in self.fields}
        unknown = set(record.keys()) - contract_fields
        if unknown:
            violations.append(f"unknown fields not in contract: {unknown}")

        # Check for missing required fields
        for fc in self.fields:
            if fc.name not in record and not fc.nullable:
                violations.append(f"{fc.name}: required field missing from record")
                continue
            if fc.name in record:
                violations.extend(fc.validate_value(record[fc.name]))

        return violations

    def validate_dataset(self, records: list[dict]) -> "ValidationResult":
        """
        Validate an entire dataset against the contract SLAs and field rules.
        Returns a ValidationResult with pass/fail status and details.
        """
        all_violations: list[dict] = []
        invalid_record_count = 0

        for i, record in enumerate(records):
            record_violations = self.validate_record(record)
            if record_violations:
                invalid_record_count += 1
                all_violations.append({
                    "record_index": i,
                    "record_id": record.get(self.primary_key[0]) if self.primary_key else i,
                    "violations": record_violations
                })

        total = len(records)
        invalid_rate = invalid_record_count / max(total, 1)

        # SLA checks
        sla_violations = []
        if total < self.sla.min_row_count:
            sla_violations.append(f"row_count {total} < min_row_count {self.sla.min_row_count}")
        if invalid_rate > self.sla.max_null_rate:
            sla_violations.append(
                f"invalid_rate {invalid_rate:.2%} > max_null_rate {self.sla.max_null_rate:.2%}"
            )

        # Duplicate PK check
        if self.primary_key:
            keys = [
                tuple(r.get(k) for k in self.primary_key)
                for r in records
            ]
            duplicate_count = len(keys) - len(set(keys))
            dup_rate = duplicate_count / max(total, 1)
            if dup_rate > self.sla.max_duplicate_rate:
                sla_violations.append(
                    f"duplicate_rate {dup_rate:.2%} > max_duplicate_rate {self.sla.max_duplicate_rate:.2%}"
                )

        passed = len(sla_violations) == 0 and invalid_rate <= self.sla.max_null_rate

        return ValidationResult(
            contract_id=self.contract_id,
            passed=passed,
            total_records=total,
            invalid_records=invalid_record_count,
            invalid_rate=invalid_rate,
            record_violations=all_violations[:10],   # cap at 10 samples for readability
            sla_violations=sla_violations,
            validated_at=datetime.utcnow().isoformat(),
        )

    def to_json(self) -> str:
        """Serialize contract to JSON for storage in Git / contract registry."""
        def serializer(obj):
            if hasattr(obj, "__dict__"):
                return obj.__dict__
            if isinstance(obj, Enum):
                return obj.value
            return str(obj)
        return json.dumps(self.__dict__, default=serializer, indent=2)


@dataclass
class ValidationResult:
    contract_id: str
    passed: bool
    total_records: int
    invalid_records: int
    invalid_rate: float
    record_violations: list[dict]
    sla_violations: list[str]
    validated_at: str

    def print_report(self):
        status = "✓ PASSED" if self.passed else "✗ FAILED"
        print(f"\n── Contract Validation: {self.contract_id} ── {status}")
        print(f"   Total records:   {self.total_records}")
        print(f"   Invalid records: {self.invalid_records} ({self.invalid_rate:.2%})")
        if self.sla_violations:
            print(f"   SLA violations:")
            for v in self.sla_violations:
                print(f"     • {v}")
        if self.record_violations:
            print(f"   Sample record violations:")
            for rv in self.record_violations[:3]:
                print(f"     record_id={rv['record_id']}: {rv['violations']}")
        print()


# ── Contract Registry ─────────────────────────────────────────────────────────

class ContractRegistry:
    """
    Central registry for all data contracts in the organization.

    In production, this is backed by:
    - Git (contracts stored as YAML/JSON files, reviewed via PRs)
    - A UI such as DataHub, Atlan, or a custom catalog
    - Kafka Schema Registry (for streaming schema contracts)

    Producers register contracts when they publish a new dataset version.
    Consumers query the registry to validate data they receive.
    """

    def __init__(self):
        self._contracts: dict[str, DataContract] = {}

    def register(self, contract: DataContract) -> None:
        key = f"{contract.dataset_name}:{contract.version}"
        self._contracts[key] = contract
        logger.info(f"Registered contract: {key} (status={contract.status})")

    def get(self, dataset_name: str, version: str = "latest") -> Optional[DataContract]:
        if version == "latest":
            candidates = [
                c for k, c in self._contracts.items()
                if k.startswith(f"{dataset_name}:")
                and c.status == "active"
            ]
            return max(candidates, key=lambda c: c.version, default=None)
        return self._contracts.get(f"{dataset_name}:{version}")

    def list_contracts(self) -> list[str]:
        return list(self._contracts.keys())


# ── Example: Orders Dataset Contract ─────────────────────────────────────────

def build_orders_contract() -> DataContract:
    """Define the contract for the orders dataset — version 2.0.0"""
    return DataContract(
        contract_id="orders.v2",
        dataset_name="orders",
        version="2.0.0",
        status="active",
        producer_team="Data Engineering",
        owner_email="data-eng@company.com",
        slack_channel="#data-platform",
        documentation_url="https://wiki.company.com/data/orders",
        primary_key=["order_id"],
        compatibility=CompatibilityMode.FULL,
        changelog=[
            "v2.0.0: added amount_usd field; removed legacy_amount field (breaking)",
            "v1.1.0: made customer_id non-nullable",
            "v1.0.0: initial contract",
        ],
        sla=QualitySLA(
            max_null_rate=0.01,
            max_duplicate_rate=0.001,
            freshness_sla_minutes=60,
            min_row_count=100,
        ),
        fields=[
            FieldContract("order_id",    FieldType.STRING,  nullable=False, description="Primary key", max_length=50),
            FieldContract("customer_id", FieldType.STRING,  nullable=False, description="FK to customers", max_length=50),
            FieldContract("product_id",  FieldType.STRING,  nullable=False, max_length=50),
            FieldContract("quantity",    FieldType.INTEGER, nullable=False, min_value=1, max_value=10000),
            FieldContract("order_date",  FieldType.DATE,    nullable=False, description="Format: YYYY-MM-DD",
                          regex_pattern=r"^\d{4}-\d{2}-\d{2}$"),
            FieldContract("status",      FieldType.STRING,  nullable=False,
                          allowed_values=["pending", "processing", "shipped", "delivered", "cancelled", "refunded"]),
            FieldContract("amount_usd",  FieldType.FLOAT,   nullable=False, min_value=0.01, max_value=1_000_000),
        ]
    )


# ── Main: demonstrate contract validation ─────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Build and register the contract
    registry = ContractRegistry()
    contract = build_orders_contract()
    registry.register(contract)

    print("Data Contract Registry Demo")
    print("=" * 50)
    print(f"Registered contracts: {registry.list_contracts()}")

    # Sample dataset with a mix of valid and invalid records
    dataset = [
        {"order_id": "ORD-001", "customer_id": "C-101", "product_id": "P-55",
         "quantity": 3, "order_date": "2025-06-01", "status": "shipped", "amount_usd": 149.99},

        {"order_id": "ORD-002", "customer_id": "C-102", "product_id": "P-12",
         "quantity": 1, "order_date": "2025-06-01", "status": "delivered", "amount_usd": 29.50},

        # Violation: null order_id (required)
        {"order_id": None, "customer_id": "C-103", "product_id": "P-88",
         "quantity": 2, "order_date": "2025-06-01", "status": "pending", "amount_usd": 75.00},

        # Violation: invalid status + negative amount
        {"order_id": "ORD-004", "customer_id": "C-104", "product_id": "P-22",
         "quantity": 5, "order_date": "2025-06-02", "status": "mystery_status", "amount_usd": -10.0},

        # Violation: unknown field not in contract
        {"order_id": "ORD-005", "customer_id": "C-105", "product_id": "P-33",
         "quantity": 2, "order_date": "2025-06-02", "status": "processing",
         "amount_usd": 210.00, "legacy_amount": 210},  # legacy_amount was removed in v2
    ]

    result = contract.validate_dataset(dataset)
    result.print_report()

    # Show serialized contract (what gets stored in Git)
    print("Contract JSON (stored in version control):")
    print(contract.to_json()[:500] + "...\n")
