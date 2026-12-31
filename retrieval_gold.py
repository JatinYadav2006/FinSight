"""
Gold evidence labels for FinSight retrieval evaluation.

Each query maps to manually verified Chunk IDs that contain
material evidence for answering that query.

These labels are used to compare:
    BM25
    Dense
    Hybrid / RRF

Metrics:
    Hit@1
    Recall@8
    MRR

Important:
These are retrieval-quality labels, not answer-quality labels.

The gold sets are deliberately small. They represent verified
answer-bearing evidence, not every theoretically relevant chunk
in the filing.
"""

GOLD_CHUNKS = {

    "What was Apple's net sales in 2025?": {
        "AAPL_2025_Item_7_003",
        "AAPL_2025_Item_8_001",
        "AAPL_2025_Item_8_042",
    },

    "What are Apple's main products and services?": {
        "AAPL_2025_Item_1_000",
        "AAPL_2025_Item_1_001",
    },

    "What are NVIDIA's main artificial intelligence businesses?": {
        "NVDA_2026_Item_1_001",
        "NVDA_2026_Item_1_009",
        "NVDA_2026_Item_1_010",
    },

    "What are Microsoft's major cloud revenue drivers?": {
        "MSFT_2026_Item_7_001",
        "MSFT_2026_Item_7_005",
        "MSFT_2026_Item_7_009",
    },

    "What risks does Meta identify for its business?": {
        "META_2026_Item_1A_107",
        "META_2026_Item_1A_108",
        "META_2026_Item_1A_091",
        "META_2026_Item_1A_052",
    },

    "What are Google's main sources of advertising revenue?": {
        "GOOGL_2026_Item_1_005",
        "GOOGL_2026_Item_7_013",
        "GOOGL_2026_Item_7_014",
        "GOOGL_2026_Item_7_005",
    },

    "What risks does NVIDIA identify around AI competition?": {
        "NVDA_2026_Item_1A_004",
        "NVDA_2026_Item_1A_035",
    },

    "How did Microsoft's revenue change in fiscal 2026?": {
        "MSFT_2026_Item_7_001",
        "MSFT_2026_Item_7_007",
        "MSFT_2026_Item_8_073",
    },

    "Compare AI strategies across NVIDIA and Microsoft": {
        "NVDA_2026_Item_1_009",
        "NVDA_2026_Item_1_010",
        "MSFT_2026_Item_1_000",
        "MSFT_2026_Item_1_003",
    },

    "Compare advertising businesses across Meta and Google": {
        "GOOGL_2026_Item_1_005",
        "GOOGL_2026_Item_7_013",
        "GOOGL_2026_Item_7_014",
        "META_2026_Item_1A_021",
        "META_2026_Item_1A_014",
    },
}