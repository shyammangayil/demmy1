
---

## 2. The PoC Code

**File:** `datahub_semantic_search.py`

```python
"""
datahub_semantic_search.py
==========================

Proof of Concept: DataHub Semantic Discovery for AI Retrieval.

Demonstrates a two-step retrieval process against mock DataHub metadata:

  Step 1 — Semantic vector search over flattened metadata to find candidate
           dataset URNs.
  Step 2 — Mock GraphQL fetch that returns the rich structured metadata for
           the matched URN, simulating the context block an LLM agent needs
           to ground its final answer.

The script is self-contained and uses an in-memory ChromaDB vector store with
the default sentence-transformers embedding function (all-MiniLM-L6-v2), so it
runs offline after first model download.

Usage:
    pip install -r requirements.txt
    python datahub_semantic_search.py
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import chromadb
from chromadb.utils import embedding_functions


# ---------------------------------------------------------------------------
# 0. Mock DataHub metadata registry
# ---------------------------------------------------------------------------

@dataclass
class DatasetMetadata:
    """Mirrors the subset of DataHub aspects we care about for retrieval."""
    urn: str
    name: str
    platform: str
    description: str
    schema: List[Dict[str, str]]
    glossary_terms: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)
    owner: str = ""
    upstream_lineage: List[str] = field(default_factory=list)


MOCK_DATASETS: List[DatasetMetadata] = [
    DatasetMetadata(
        urn="urn:li:dataset:(urn:li:dataPlatform:snowflake,eu_customer_churn_monthly,PROD)",
        name="eu_customer_churn_monthly",
        platform="snowflake",
        description=(
            "Monthly customer churn metrics for European markets. "
            "Includes subscription tier, country, churn reason, and retention cohort."
        ),
        schema=[
            {"name": "customer_id",  "type": "STRING", "description": "Unique customer identifier"},
            {"name": "country",      "type": "STRING", "description": "EU country code (DE, FR, IT, ES, NL, ...)"},
            {"name": "subscription_tier", "type": "STRING", "description": "Free, Pro, Enterprise"},
            {"name": "churn_month",  "type": "DATE",   "description": "Calendar month of churn event"},
            {"name": "churn_reason", "type": "STRING", "description": "Categorized churn reason"},
            {"name": "retention_cohort", "type": "STRING", "description": "Acquisition cohort month"},
        ],
        glossary_terms=["Customer Churn", "Europe", "Retention"],
        tags=["pii", "customer", "kpi"],
        owner="data-platform-team",
        upstream_lineage=["urn:li:dataset:(urn:li:dataPlatform:stripe,eu_subscriptions,PROD)"],
    ),
    DatasetMetadata(
        urn="urn:li:dataset:(urn:li:dataPlatform:snowflake,us_sales_pipeline_daily,PROD)",
        name="us_sales_pipeline_daily",
        platform="snowflake",
        description=(
            "Daily US sales pipeline snapshot from Salesforce. Tracks opportunities, "
            "deal stage, amount, and close date for the US go-to-market team."
        ),
        schema=[
            {"name": "opportunity_id", "type": "STRING", "description": "Salesforce opportunity ID"},
            {"name": "region",         "type": "STRING", "description": "US sales region (East, West, Central)"},
            {"name": "deal_stage",     "type": "STRING", "description": "Pipeline stage"},
            {"name": "amount_usd",     "type": "FLOAT",  "description": "Deal value in USD"},
            {"name": "close_date",     "type": "DATE",   "description": "Expected close date"},
            {"name": "owner_name",     "type": "STRING", "description": "Sales rep name"},
        ],
        glossary_terms=["Sales Pipeline", "United States", "Revenue"],
        tags=["sales", "revenue"],
        owner="revenue-ops",
        upstream_lineage=["urn:li:dataset:(urn:li:dataPlatform:salesforce,opportunities,PROD)"],
    ),
    DatasetMetadata(
        urn="urn:li:dataset:(urn:li:dataPlatform:kafka,prod_server_logs,PROD)",
        name="prod_server_logs",
        platform="kafka",
        description=(
            "Raw application server logs from production services. JSON-formatted "
            "log lines with severity, timestamp, service name, and message body."
        ),
        schema=[
            {"name": "timestamp", "type": "TIMESTAMP", "description": "Log event time"},
            {"name": "service",   "type": "STRING",    "description": "Emitting service name"},
            {"name": "severity",  "type": "STRING",    "description": "INFO, WARN, ERROR, FATAL"},
            {"name": "message",   "type": "STRING",    "description": "Log message body"},
            {"name": "trace_id",  "type": "STRING",    "description": "Distributed trace identifier"},
        ],
        glossary_terms=["Observability", "Logs"],
        tags=["ops", "monitoring"],
        owner="sre-team",
        upstream_lineage=[],
    ),
]

# Reverse lookup used by the mock GraphQL endpoint.
_DATASET_BY_URN: Dict[str, DatasetMetadata] = {ds.urn: ds for ds in MOCK_DATASETS}


# ---------------------------------------------------------------------------
# 1. Document construction & indexing  (Embedding Strategy)
# ---------------------------------------------------------------------------

def build_document(ds: DatasetMetadata) -> str:
    """
    Flatten structured DataHub aspects into a scaffolded natural-language
    document. Field labels are kept intentionally to preserve semantic
    structure for the embedding model.
    """
    schema_lines = [
        f"  - {col['name']} ({col['type']}): {col['description']}"
        for col in ds.schema
    ]
    return (
        f"Dataset Name: {ds.name}\n"
        f"Platform: {ds.platform}\n"
        f"Owner: {ds.owner}\n"
        f"URN: {ds.urn}\n\n"
        f"Description:\n{ds.description}\n\n"
        f"Schema:\n{chr(10).join(schema_lines)}\n\n"
        f"Glossary Terms: {', '.join(ds.glossary_terms)}\n"
        f"Tags: {', '.join(ds.tags)}\n"
        f"Upstream Lineage URNs: {', '.join(ds.upstream_lineage) if ds.upstream_lineage else 'none'}\n"
    )


def index_metadata(
    datasets: List[DatasetMetadata],
    collection_name: str = "datahub_datasets_v1",
) -> chromadb.api.Collection:
    """Embed each dataset's flattened document and upsert into ChromaDB."""
    client = chromadb.Client()  # ephemeral, in-memory
    emb_fn = embedding_functions.DefaultEmbeddingFunction()

    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=emb_fn,
        metadata={"hnsw:space": "cosine"},
    )

    for ds in datasets:
        doc = build_document(ds)
        collection.add(
            ids=[ds.urn],
            documents=[doc],
            metadatas=[{
                "urn": ds.urn,
                "name": ds.name,
                "platform": ds.platform,
            }],
        )
    return collection


# ---------------------------------------------------------------------------
# 2. Semantic query (Step 1 — vector search)
# ---------------------------------------------------------------------------

def semantic_query(
    natural_language_question: str,
    collection: chromadb.api.Collection,
    top_k: int = 3,
    platform_filter: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Run a similarity search and return candidate dataset hits with scores."""
    where = {"platform": platform_filter} if platform_filter else None
    results = collection.query(
        query_texts=[natural_language_question],
        n_results=top_k,
        where=where,
    )

    hits: List[Dict[str, Any]] = []
    for urn, doc, meta, dist in zip(
        results["ids"][0],
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        hits.append({
            "urn": urn,
            "name": meta["name"],
            "platform": meta["platform"],
            "score": 1.0 - float(dist),  # cosine distance → similarity
            "document": doc,
        })
    return hits


# ---------------------------------------------------------------------------
# 3. Mock GraphQL context retrieval (Step 2 — structured fetch)
# ---------------------------------------------------------------------------

def fetch_datahub_graphql(urn: str) -> Dict[str, Any]:
    """
    Stand-in for `POST {DATAHUB_GMS}/api/graphql` with:

        query($urn: String!) {
          dataset(urn: $urn) {
            urn name description platform { name }
            schemaMetadata { fields { fieldPath type description } }
            glossaryTerms { terms { term { properties { name } } } }
            tags { tags { tag { properties { name } } } }
            upstreamLineage { upstreams { dataset { urn } type } }
          }
        }
    """
    ds = _DATASET_BY_URN.get(urn)
    if ds is None:
        return {"error": f"URN not found: {urn}"}
    return {
        "urn": ds.urn,
        "name": ds.name,
        "platform": ds.platform,
        "description": ds.description,
        "owner": ds.owner,
        "schema": ds.schema,
        "glossary_terms": ds.glossary_terms,
        "tags": ds.tags,
        "upstream_lineage": ds.upstream_lineage,
    }


# ---------------------------------------------------------------------------
# 4. End-to-end demo (mimics what an LLM agent would do)
# ---------------------------------------------------------------------------

QUESTIONS = [
    "Which dataset contains monthly customer churn for Europe?",
    "I need US sales opportunity data with deal amounts.",
    "Where are production application error logs stored?",
    "What data tracks retention cohorts by country in the EU?",
]


def run_demo() -> None:
    print("=" * 80)
    print(" DataHub Semantic Discovery — PoC")
    print("=" * 80)

    collection = index_metadata(MOCK_DATASETS)
    print(f"\n[Indexed] {len(MOCK_DATASETS)} mock datasets into in-memory ChromaDB.\n")

    for q in QUESTIONS:
        print("-" * 80)
        print(f"Q: {q}")

        # Step 1: vector search
        hits = semantic_query(q, collection, top_k=1)
        if not hits:
            print("  (no hits)")
            continue
        top = hits[0]
        print(f"  → top match: {top['name']}  (similarity={top['score']:.3f})")
        print(f"    urn: {top['urn']}")

        # Step 2: GraphQL context fetch
        context = fetch_datahub_graphql(top["urn"])
        print(f"    graphql context: platform={context['platform']}, "
              f"columns={len(context['schema'])}, "
              f"glossary={context['glossary_terms']}, "
              f"upstream={len(context['upstream_lineage'])}")

        # What the LLM would receive as grounding context:
        col_summary = ", ".join(c["name"] for c in context["schema"][:4])
        print(f"    grounding preview → {col_summary}, ...")
    print("-" * 80)


if __name__ == "__main__":
    run_demo()
