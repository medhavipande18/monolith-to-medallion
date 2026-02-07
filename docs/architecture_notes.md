# Architecture Notes & Design Decisions

Companion document to the code in this repository. Explains the "why" behind key design choices.

---

## Table Format Choice: When to Use Iceberg vs Hudi vs Delta Lake

| Scenario | Recommended Format | Reason |
|---|---|---|
| New greenfield lakehouse | Apache Iceberg | Broadest engine support, all clouds native |
| High-frequency CDC / upserts (>1000/sec) | Apache Hudi | Record-level indexing, superior MoR performance |
| Databricks-primary shop | Delta Lake | Tight Databricks integration, Unity Catalog |
| Multi-engine (Spark + Flink + Trino + Athena) | Apache Iceberg | Only format with full cross-engine GA support |
| Streaming + batch unified | Apache Hudi or Iceberg | Both support streaming ingestion natively |

---

## Why CDC Over Scheduled Polling

Scheduled database polling (running a SELECT every 15 minutes) has three problems:

1. **Latency floor**: you can never get fresher than your poll interval
2. **Source load**: polling queries add load to operational databases
3. **Missing deletes**: a SELECT cannot detect deleted rows unless you add soft-delete flags

Debezium CDC reads directly from the database's replication log (WAL in Postgres, binlog in MySQL). It captures every INSERT, UPDATE, and DELETE as it happens, with zero impact on the source database and sub-second latency.

The tradeoff: CDC requires more complex infrastructure (Kafka, connector management, schema registry) and the source database must have logical replication enabled.

---

## Feature Store: Offline vs Online — When You Need Both

A feature store has two storage tiers for a reason:

**Offline store (S3 Parquet / Iceberg):**
- Full feature history — every feature value at every point in time
- Used for training: point-in-time correct joins prevent future data leakage
- Query latency: seconds to minutes (acceptable for batch training jobs)

**Online store (Redis / DynamoDB / Cassandra):**
- Only the latest feature value per entity
- Used for inference: model prediction at request time
- Query latency: <5ms (required for real-time APIs)

You need both because: training on stale features from the online store = training-serving skew. Serving from the offline store = too slow for real-time inference.

---

## Data Contracts: What They Are Not

Data contracts are **not**:
- Documentation (contracts are enforced by code, not read by humans)
- A data dictionary (contracts define guarantees, not descriptions)
- A replacement for data catalogs (contracts complement catalogs)

Data contracts **are**:
- Schema agreements between a producer and its consumers
- Machine-enforceable at the pipeline boundary
- Versioned in Git alongside pipeline code
- The unit of backward/forward compatibility in schema evolution

---

## Migration Wave Sequencing Logic

The assessment engine (08_migration_assessment.py) uses a complexity-first sequencing:

```
Wave 1: Low complexity → build confidence, validate patterns
Wave 2: Medium complexity → core business data
Wave 3: High complexity → compliance-sensitive, many dependencies
Wave 4: Critical → real-time, mission-critical, or deeply interconnected
```

This is intentionally counter to "big bang" approaches. Each wave validates the migration tooling and team capability before the stakes increase. By the time you're migrating PCI or real-time systems, the team has run the process multiple times on lower-risk assets.

---

## FinOps: Why Tagging Must Be Enforced, Not Requested

Voluntary tagging compliance in cloud environments typically reaches 40-60%. The remaining untagged resources become "dark costs" — spend that cannot be attributed to a team or business unit.

Enforcement mechanisms (in order of effectiveness):

1. **AWS SCP (Service Control Policy)**: blocks the API call if tags are missing. 100% enforcement. Requires AWS Organizations.
2. **Terraform custom validation**: fails the plan if required tags are absent. Enforces at code review time.
3. **GitHub Actions pre-merge check**: validates IaC files before they can be merged.
4. **AWS Config rule**: detects non-compliant resources post-creation and triggers remediation.

The code in `06_finops_tagging_policy.py` implements option 2 and 3 (validation logic). For option 1, deploy the AWS SCP separately in your Organizations management account.

---

## Vector Search: Choosing the Right Tool

| Tool | Best For | Hosting |
|---|---|---|
| LanceDB | S3-native, multimodal, cost-effective | Self-hosted or LanceDB Cloud |
| Pinecone | Fully managed, serverless, easiest ops | Managed (SaaS) |
| Weaviate | Hybrid search (vector + BM25), GraphQL | Self-hosted or Weaviate Cloud |
| Qdrant | High performance, Rust-based, quantization | Self-hosted or Qdrant Cloud |
| Amazon OpenSearch | AWS-native, existing ES users | AWS Managed |
| pgvector | Already on Postgres, small scale (<1M vectors) | Self-hosted |

For the data lakehouse pattern (S3-native, Spark integration), LanceDB is the strongest fit — it was built by the same team that created the columnar format used in Apache Arrow, and Netflix uses it for their Multimodal Data Lake.

---

*Independent Technical Research · Data Engineering & Cloud Architecture · 2025*
