# From Monolith to Medallion: Code Repository

> Companion repository to the technical review paper:
> **"From Monolith to Medallion: A Review of Legacy Data Architecture Migration and a Framework for AI-Ready, Modern Cloud Platforms"**
> — Independent Research, 2025

---

## What This Repo Is

The paper reviews three landmark data migrations (Netflix, Uber, Capital One), identifies five persistent post-migration gaps, and proposes a five-phase migration framework. This repository contains **working pseudocode and starter implementations** for every solution proposed in the paper — organized by gap and framework phase.

These are not production-ready systems. They are designed to be:
- Readable as technical documentation
- Runnable as proof-of-concept scaffolding
- Adaptable to real infrastructure with minimal modification

---

## Repository Structure

```
repo/
│
├── solutions/                  # Code for each of the 5 persistent gaps (Section 5)
│   ├── 01_cdc_streaming_pipeline.py      # Gap 2: Real-time latency
│   ├── 02_medallion_architecture.py      # Gap 3: Data governance
│   ├── 03_data_contracts.py              # Gap 3: Data governance (contracts layer)
│   ├── 04_feature_store_setup.py         # Gap 1: AI readiness
│   ├── 05_vector_search_layer.py         # Gap 1: AI readiness (vector search)
│   └── 06_finops_tagging_policy.py       # Gap 4: Cloud cost sprawl
│
├── framework/                  # Code for each phase of the 5-phase migration framework (Section 6)
│   ├── 07_iceberg_table_setup.py         # Phase 2: Foundation architecture
│   └── 08_migration_assessment.py        # Phase 1: Assess and govern
│
├── docs/
│   └── architecture_notes.md             # Design decisions and trade-off notes
│
└── README.md
```

---

## Mapping: Paper Sections → Code

| Paper Section | Gap / Phase | File |
|---|---|---|
| §5.1 AI Readiness Deficit | Feature stores | `solutions/04_feature_store_setup.py` |
| §5.1 AI Readiness Deficit | Vector search | `solutions/05_vector_search_layer.py` |
| §5.2 Real-Time Latency Gap | CDC + Kafka + Flink | `solutions/01_cdc_streaming_pipeline.py` |
| §5.3 Data Governance Failure | Medallion + quality | `solutions/02_medallion_architecture.py` |
| §5.3 Data Governance Failure | Data contracts | `solutions/03_data_contracts.py` |
| §5.4 Cloud Cost Sprawl | FinOps tagging | `solutions/06_finops_tagging_policy.py` |
| §6 Phase 1: Assess & Govern | Estate audit | `framework/08_migration_assessment.py` |
| §6 Phase 2: Foundation Arch | Iceberg setup | `framework/07_iceberg_table_setup.py` |

---

## Tech Stack Referenced

| Layer | Technologies |
|---|---|
| CDC & Streaming | Apache Kafka, Debezium, Apache Flink |
| Batch Processing | Apache Spark, dbt |
| Table Formats | Apache Iceberg, Apache Hudi |
| Data Quality | Great Expectations, dbt tests |
| Feature Store | Feast |
| Vector Search | LanceDB |
| Cloud (AWS) | S3, Glue, MSK, Kinesis, SageMaker |
| FinOps | Boto3, AWS Cost Explorer |

---

## How to Read This Code

Each file follows the same structure:

```
1. Imports and dependencies
2. Configuration block (swap for your environment)
3. Core implementation (pseudocode + real syntax)
4. Main execution block with example usage
5. Comments explaining the "why", not just the "what"
```

---

## Related Paper

The full review paper (PDF/DOCX) is available in `docs/`. 
Each code file includes a header comment referencing the paper section it implements.

---

*Independent Technical Research · Data Engineering & Cloud Architecture · 2025*
