"""
framework/08_migration_assessment.py

Paper Reference: Section 6, Phase 1 — Assess and Govern
Solution: Data estate audit — catalog all source systems, ETL pipelines,
          dependencies, and data quality baseline before migration begins.

Problem Being Solved:
    The #1 cause of migration failure is starting migration before fully
    understanding what you're migrating. Organizations discover hidden
    dependencies, undocumented pipelines, and compliance-sensitive datasets
    mid-migration — causing delays, rollbacks, and cost overruns.

    This script produces the migration readiness assessment that answers:
    - What data assets exist and where?
    - Who owns them and who depends on them?
    - Which are compliance-sensitive (PII, PCI, HIPAA)?
    - What is the current data quality baseline?
    - In what order should migration waves be sequenced?

Output:
    A migration readiness report covering:
    - Data asset inventory
    - Dependency graph (what breaks if we migrate X before Y)
    - Compliance classification
    - Quality baseline
    - Recommended migration wave sequencing

Real-World Reference:
    Capital One's governance-first approach — establishing full inventory
    and controls BEFORE migrating any workload — is the single strongest
    predictor of migration success identified across all three case studies.

Dependencies:
    Standard library only — no external dependencies required.
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional
import json
import logging

logger = logging.getLogger(__name__)


# ── Data Models ───────────────────────────────────────────────────────────────

class DataSensitivity(str, Enum):
    PUBLIC = "public"           # no restrictions
    INTERNAL = "internal"       # internal use, no regulatory obligation
    CONFIDENTIAL = "confidential"  # business-sensitive, not regulated
    PII = "pii"                 # personally identifiable information (GDPR, CCPA)
    PCI = "pci"                 # payment card data (PCI-DSS)
    PHI = "phi"                 # protected health information (HIPAA)
    FINANCIAL = "financial"     # financial data (SOX)


class MigrationComplexity(str, Enum):
    LOW = "low"         # simple table, no dependencies, clean data
    MEDIUM = "medium"   # some dependencies or data quality issues
    HIGH = "high"       # many dependencies, complex transforms, or compliance requirements
    CRITICAL = "critical"  # real-time, compliance-critical, or deeply interconnected


class AssetType(str, Enum):
    TABLE = "table"
    VIEW = "view"
    STORED_PROCEDURE = "stored_procedure"
    ETL_JOB = "etl_job"
    REPORT = "report"
    API_ENDPOINT = "api_endpoint"
    ML_MODEL = "ml_model"


@dataclass
class DataAsset:
    """Represents a single data asset in the legacy estate."""
    asset_id: str
    name: str
    asset_type: AssetType
    source_system: str                  # e.g. "Oracle_DWH", "SQL_Server_OPS"
    owner_team: str
    owner_email: str

    # Size and activity
    row_count: int = 0
    size_gb: float = 0.0
    daily_read_count: int = 0          # query frequency per day
    daily_write_count: int = 0         # write frequency per day
    last_accessed: Optional[str] = None
    last_modified: Optional[str] = None

    # Sensitivity and compliance
    sensitivity: DataSensitivity = DataSensitivity.INTERNAL
    contains_pii_fields: list[str] = field(default_factory=list)
    regulatory_frameworks: list[str] = field(default_factory=list)  # ["GDPR", "SOX"]

    # Dependencies
    upstream_dependencies: list[str] = field(default_factory=list)   # asset_ids this reads from
    downstream_dependents: list[str] = field(default_factory=list)   # asset_ids that read from this

    # Migration metadata
    complexity: MigrationComplexity = MigrationComplexity.MEDIUM
    migration_notes: str = ""
    estimated_migration_days: int = 0

    # Data quality baseline
    null_rate_pct: float = 0.0
    duplicate_rate_pct: float = 0.0
    freshness_hours: float = 24.0
    quality_score: float = 0.0         # computed 0-100


@dataclass
class MigrationWave:
    """A group of assets migrated together in sequence."""
    wave_number: int
    name: str
    assets: list[str]               # asset_ids
    rationale: str
    estimated_duration_weeks: int
    risk_level: str                 # "low", "medium", "high"
    dependencies_on_waves: list[int] = field(default_factory=list)


@dataclass
class AssessmentReport:
    """Complete migration readiness assessment output."""
    generated_at: str
    total_assets: int
    total_size_gb: float

    # Breakdowns
    by_sensitivity: dict[str, int]
    by_complexity: dict[str, int]
    by_asset_type: dict[str, int]

    # Quality
    avg_quality_score: float
    assets_needing_remediation: list[str]

    # Compliance
    pii_assets: list[str]
    compliance_assets: list[str]

    # Migration plan
    migration_waves: list[MigrationWave]
    total_estimated_weeks: int

    # Risk flags
    risk_flags: list[dict]


# ── Assessment Engine ─────────────────────────────────────────────────────────

class MigrationAssessmentEngine:
    """
    Runs the full migration assessment against a catalog of data assets.

    In production, this connects to:
    - Database metadata (information_schema, sys.objects)
    - ETL orchestration tool APIs (Airflow, Informatica, SSIS)
    - Data catalog (Collibra, Atlan, DataHub) if one exists
    - Cloud cost/usage APIs for sizing estimates

    Here demonstrated with a manually-provided asset catalog.
    """

    def __init__(self):
        self._assets: dict[str, DataAsset] = {}

    def register_asset(self, asset: DataAsset) -> None:
        self._assets[asset.asset_id] = asset

    def register_assets(self, assets: list[DataAsset]) -> None:
        for asset in assets:
            self.register_asset(asset)

    # ── Quality Scoring ──────────────────────────────────────────────────────

    def compute_quality_score(self, asset: DataAsset) -> float:
        """
        Compute a 0–100 quality score based on:
        - Null rate (lower = better)
        - Duplicate rate (lower = better)
        - Freshness (more fresh = better)
        - Access frequency (more used = more important to get right)
        """
        null_score = max(0, 100 - asset.null_rate_pct * 10)
        dup_score  = max(0, 100 - asset.duplicate_rate_pct * 50)

        # Freshness: 24h = 100, 48h = 75, 72h = 50, >168h = 0
        if asset.freshness_hours <= 24:
            fresh_score = 100
        elif asset.freshness_hours <= 48:
            fresh_score = 75
        elif asset.freshness_hours <= 72:
            fresh_score = 50
        elif asset.freshness_hours <= 168:
            fresh_score = 25
        else:
            fresh_score = 0

        # Weighted average
        score = (null_score * 0.4) + (dup_score * 0.3) + (fresh_score * 0.3)
        return round(score, 1)

    # ── Complexity Classification ─────────────────────────────────────────────

    def classify_complexity(self, asset: DataAsset) -> MigrationComplexity:
        """
        Automatically classify migration complexity based on asset properties.
        Override with manual classification where you have additional context.
        """
        score = 0

        # Dependency count
        total_deps = len(asset.upstream_dependencies) + len(asset.downstream_dependents)
        if total_deps > 10:
            score += 3
        elif total_deps > 5:
            score += 2
        elif total_deps > 2:
            score += 1

        # Compliance sensitivity
        if asset.sensitivity in (DataSensitivity.PCI, DataSensitivity.PHI):
            score += 3
        elif asset.sensitivity == DataSensitivity.PII:
            score += 2
        elif asset.sensitivity == DataSensitivity.FINANCIAL:
            score += 2

        # Write frequency (real-time writes = harder to migrate without downtime)
        if asset.daily_write_count > 1000:
            score += 2
        elif asset.daily_write_count > 100:
            score += 1

        # Data quality (poor quality = more remediation work)
        quality = self.compute_quality_score(asset)
        if quality < 50:
            score += 2
        elif quality < 70:
            score += 1

        # Asset type
        if asset.asset_type == AssetType.STORED_PROCEDURE:
            score += 2  # stored procedures often have hidden business logic
        elif asset.asset_type == AssetType.ML_MODEL:
            score += 2  # ML models have training/serving pipeline dependencies

        if score >= 8:
            return MigrationComplexity.CRITICAL
        elif score >= 5:
            return MigrationComplexity.HIGH
        elif score >= 2:
            return MigrationComplexity.MEDIUM
        else:
            return MigrationComplexity.LOW

    # ── Wave Planning ────────────────────────────────────────────────────────

    def plan_migration_waves(self) -> list[MigrationWave]:
        """
        Sequence assets into migration waves based on:
        1. Complexity (low complexity first — builds confidence, validates patterns)
        2. Dependency order (migrate upstream before downstream)
        3. Compliance risk (most sensitive last — when process is proven)

        This implements the "do the hard part first" principle from Capital One,
        but interprets it as: establish governance first, then migrate in order
        of increasing risk.
        """
        assets = list(self._assets.values())

        # Update complexity scores
        for asset in assets:
            if asset.complexity == MigrationComplexity.MEDIUM:  # auto-classify if not manually set
                asset.complexity = self.classify_complexity(asset)
            asset.quality_score = self.compute_quality_score(asset)

        low      = [a for a in assets if a.complexity == MigrationComplexity.LOW]
        medium   = [a for a in assets if a.complexity == MigrationComplexity.MEDIUM]
        high     = [a for a in assets if a.complexity == MigrationComplexity.HIGH]
        critical = [a for a in assets if a.complexity == MigrationComplexity.CRITICAL]

        waves = []
        wave_num = 1

        if low:
            waves.append(MigrationWave(
                wave_number=wave_num,
                name="Pilot Wave — Low Complexity",
                assets=[a.asset_id for a in low],
                rationale=(
                    "Low-complexity assets with no compliance requirements and minimal dependencies. "
                    "Purpose: validate migration tooling, patterns, and team capability before "
                    "touching production-critical systems."
                ),
                estimated_duration_weeks=4,
                risk_level="low",
            ))
            wave_num += 1

        if medium:
            waves.append(MigrationWave(
                wave_number=wave_num,
                name="Main Wave — Medium Complexity",
                assets=[a.asset_id for a in medium],
                rationale="Core business data assets with moderate dependency graphs.",
                estimated_duration_weeks=8,
                risk_level="medium",
                dependencies_on_waves=[w.wave_number for w in waves],
            ))
            wave_num += 1

        if high:
            waves.append(MigrationWave(
                wave_number=wave_num,
                name="Advanced Wave — High Complexity",
                assets=[a.asset_id for a in high],
                rationale=(
                    "High-complexity assets including compliance-sensitive data and "
                    "heavily-connected systems. Parallel run period: minimum 30 days."
                ),
                estimated_duration_weeks=12,
                risk_level="high",
                dependencies_on_waves=[w.wave_number for w in waves],
            ))
            wave_num += 1

        if critical:
            waves.append(MigrationWave(
                wave_number=wave_num,
                name="Critical Systems Wave",
                assets=[a.asset_id for a in critical],
                rationale=(
                    "Real-time, compliance-critical, or deeply interconnected systems. "
                    "Requires dedicated runbooks, rollback plans, and executive sign-off. "
                    "CDC-based migration to eliminate downtime."
                ),
                estimated_duration_weeks=16,
                risk_level="high",
                dependencies_on_waves=[w.wave_number for w in waves],
            ))

        return waves

    # ── Risk Identification ───────────────────────────────────────────────────

    def identify_risks(self) -> list[dict]:
        """Identify migration risks that need mitigation before proceeding."""
        risks = []

        for asset in self._assets.values():
            # Orphaned assets (no owner)
            if not asset.owner_email:
                risks.append({
                    "severity": "high",
                    "asset_id": asset.asset_id,
                    "risk": "No owner assigned",
                    "mitigation": "Assign an owner before migration. Unowned assets cannot be validated post-migration."
                })

            # Poor data quality
            quality = self.compute_quality_score(asset)
            if quality < 60:
                risks.append({
                    "severity": "medium",
                    "asset_id": asset.asset_id,
                    "risk": f"Low data quality score: {quality}/100",
                    "mitigation": "Remediate data quality issues in the source before migration. Migrating poor-quality data produces poor-quality results."
                })

            # Undocumented PII
            if asset.sensitivity == DataSensitivity.PII and not asset.contains_pii_fields:
                risks.append({
                    "severity": "high",
                    "asset_id": asset.asset_id,
                    "risk": "Classified as PII but no PII fields documented",
                    "mitigation": "Run a PII scanner (Amazon Macie, Presidio) to catalog PII fields. Required before migration to ensure correct masking/encryption."
                })

            # Stale data (potential zombie table)
            if asset.last_accessed and asset.daily_read_count == 0:
                risks.append({
                    "severity": "low",
                    "asset_id": asset.asset_id,
                    "risk": "Zero daily reads — possible unused asset",
                    "mitigation": "Confirm with owner whether this asset is still needed. Consider decommissioning instead of migrating."
                })

            # Circular dependency risk
            if any(dep in self._assets and asset.asset_id in
                   self._assets[dep].upstream_dependencies
                   for dep in asset.upstream_dependencies):
                risks.append({
                    "severity": "high",
                    "asset_id": asset.asset_id,
                    "risk": "Possible circular dependency detected",
                    "mitigation": "Map the full dependency graph before wave planning. Circular dependencies require careful migration ordering."
                })

        return sorted(risks, key=lambda r: {"high": 0, "medium": 1, "low": 2}[r["severity"]])

    # ── Full Report ───────────────────────────────────────────────────────────

    def generate_report(self) -> AssessmentReport:
        """Run the full assessment and produce the migration readiness report."""
        assets = list(self._assets.values())

        # Update scores
        for asset in assets:
            asset.quality_score = self.compute_quality_score(asset)
            asset.complexity = self.classify_complexity(asset)

        total_size = sum(a.size_gb for a in assets)
        avg_quality = sum(a.quality_score for a in assets) / max(len(assets), 1)

        sensitivity_counts = {}
        for a in assets:
            sensitivity_counts[a.sensitivity.value] = sensitivity_counts.get(a.sensitivity.value, 0) + 1

        complexity_counts = {}
        for a in assets:
            complexity_counts[a.complexity.value] = complexity_counts.get(a.complexity.value, 0) + 1

        type_counts = {}
        for a in assets:
            type_counts[a.asset_type.value] = type_counts.get(a.asset_type.value, 0) + 1

        waves = self.plan_migration_waves()
        total_weeks = sum(w.estimated_duration_weeks for w in waves)

        return AssessmentReport(
            generated_at=datetime.utcnow().isoformat(),
            total_assets=len(assets),
            total_size_gb=round(total_size, 2),
            by_sensitivity=sensitivity_counts,
            by_complexity=complexity_counts,
            by_asset_type=type_counts,
            avg_quality_score=round(avg_quality, 1),
            assets_needing_remediation=[a.asset_id for a in assets if a.quality_score < 70],
            pii_assets=[a.asset_id for a in assets if a.sensitivity in (DataSensitivity.PII, DataSensitivity.PHI)],
            compliance_assets=[a.asset_id for a in assets if a.regulatory_frameworks],
            migration_waves=waves,
            total_estimated_weeks=total_weeks,
            risk_flags=self.identify_risks(),
        )

    def print_report(self, report: AssessmentReport) -> None:
        print("\n" + "=" * 60)
        print("MIGRATION READINESS ASSESSMENT REPORT")
        print(f"Generated: {report.generated_at}")
        print("=" * 60)
        print(f"\nData Estate: {report.total_assets} assets  |  {report.total_size_gb} GB total")
        print(f"Avg Quality Score: {report.avg_quality_score}/100")
        print(f"\nBy Complexity:    {report.by_complexity}")
        print(f"By Sensitivity:   {report.by_sensitivity}")
        print(f"By Asset Type:    {report.by_asset_type}")
        print(f"\nPII/PHI Assets:   {len(report.pii_assets)} — {report.pii_assets}")
        print(f"Compliance Assets: {len(report.compliance_assets)}")
        print(f"Needs Remediation: {report.assets_needing_remediation}")

        print(f"\n── Migration Wave Plan ({report.total_estimated_weeks} weeks total) ──────────────")
        for wave in report.migration_waves:
            print(f"\n  Wave {wave.wave_number}: {wave.name}")
            print(f"    Assets:    {wave.assets}")
            print(f"    Duration:  {wave.estimated_duration_weeks} weeks")
            print(f"    Risk:      {wave.risk_level}")
            print(f"    Rationale: {wave.rationale[:100]}...")

        print(f"\n── Risk Flags ({len(report.risk_flags)} total) ──────────────────────────────")
        for risk in report.risk_flags[:5]:
            print(f"  [{risk['severity'].upper()}] {risk['asset_id']}: {risk['risk']}")
            print(f"    → {risk['mitigation'][:80]}...")


# ── Main: demo ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    engine = MigrationAssessmentEngine()

    # Register sample legacy data assets
    engine.register_assets([
        DataAsset(
            asset_id="DWH_ORDERS", name="orders", asset_type=AssetType.TABLE,
            source_system="Oracle_DWH", owner_team="data-engineering", owner_email="data-eng@co.com",
            row_count=45_000_000, size_gb=12.5, daily_read_count=850, daily_write_count=2000,
            sensitivity=DataSensitivity.FINANCIAL, regulatory_frameworks=["SOX"],
            upstream_dependencies=[], downstream_dependents=["DWH_ORDER_METRICS", "ETL_REPORTING"],
            null_rate_pct=1.2, duplicate_rate_pct=0.05, freshness_hours=24,
            migration_notes="Core transactional table. CDC migration required."
        ),
        DataAsset(
            asset_id="DWH_CUSTOMERS", name="customers", asset_type=AssetType.TABLE,
            source_system="Oracle_DWH", owner_team="data-engineering", owner_email="data-eng@co.com",
            row_count=2_800_000, size_gb=1.8, daily_read_count=1200, daily_write_count=500,
            sensitivity=DataSensitivity.PII,
            contains_pii_fields=["email", "phone", "address", "date_of_birth"],
            regulatory_frameworks=["GDPR", "CCPA"],
            upstream_dependencies=[], downstream_dependents=["DWH_ORDERS", "ML_CHURN_MODEL"],
            null_rate_pct=3.5, duplicate_rate_pct=0.8, freshness_hours=24,
        ),
        DataAsset(
            asset_id="ETL_REPORTING", name="nightly_report_etl", asset_type=AssetType.ETL_JOB,
            source_system="SSIS", owner_team="analytics", owner_email="analytics@co.com",
            size_gb=0.0, daily_read_count=1, daily_write_count=1,
            sensitivity=DataSensitivity.INTERNAL,
            upstream_dependencies=["DWH_ORDERS", "DWH_CUSTOMERS"],
            downstream_dependents=["REPORT_EXEC_DASHBOARD"],
            null_rate_pct=0.0, duplicate_rate_pct=0.0, freshness_hours=24,
            migration_notes="Runs at 2am. Can be replaced with dbt model."
        ),
        DataAsset(
            asset_id="DWH_PRODUCTS", name="products", asset_type=AssetType.TABLE,
            source_system="SQL_Server_OPS", owner_team="catalog-team", owner_email="catalog@co.com",
            row_count=150_000, size_gb=0.3, daily_read_count=300, daily_write_count=50,
            sensitivity=DataSensitivity.INTERNAL,
            upstream_dependencies=[], downstream_dependents=["DWH_ORDERS"],
            null_rate_pct=0.5, duplicate_rate_pct=0.1, freshness_hours=12,
        ),
        DataAsset(
            asset_id="ML_CHURN_MODEL", name="churn_prediction_model", asset_type=AssetType.ML_MODEL,
            source_system="On-Prem_ML_Server", owner_team="ml-platform", owner_email="ml@co.com",
            size_gb=2.1, daily_read_count=5000, daily_write_count=1,
            sensitivity=DataSensitivity.CONFIDENTIAL,
            upstream_dependencies=["DWH_CUSTOMERS", "DWH_ORDERS"],
            downstream_dependents=["API_CHURN_SCORE"],
            null_rate_pct=0.0, duplicate_rate_pct=0.0, freshness_hours=168,
            migration_notes="Requires feature store migration first (04_feature_store_setup.py)"
        ),
        DataAsset(
            asset_id="ARCHIVE_2019", name="orders_archive_2019", asset_type=AssetType.TABLE,
            source_system="Oracle_DWH", owner_team="data-engineering", owner_email="",
            row_count=8_000_000, size_gb=4.2, daily_read_count=0, daily_write_count=0,
            sensitivity=DataSensitivity.FINANCIAL,
            upstream_dependencies=[], downstream_dependents=[],
            null_rate_pct=8.5, duplicate_rate_pct=2.1, freshness_hours=50000,
            migration_notes="No owner assigned. Likely a zombie table. Confirm with finance."
        ),
    ])

    report = engine.generate_report()
    engine.print_report(report)
