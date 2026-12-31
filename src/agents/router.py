"""
Deterministic query router for FinSight (Gate 6A).

Classifies incoming financial queries into supported query types, extracts
canonical company tickers, handles explicit company filter validation and
conflict checks, and determines which task agents must execute.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class QueryType(StrEnum):
    """Supported FinSight query classifications."""

    FUNDAMENTAL = "fundamental"
    RISK = "risk"
    SENTIMENT = "sentiment"
    COMPARISON = "comparison"


class AgentType(StrEnum):
    """Supported FinSight task agents (no separate Sentiment Agent)."""

    RESEARCH = "research"
    RISK = "risk"
    SYNTHESIS = "synthesis"


class CompanyTicker(StrEnum):
    """Canonical V1 supported company tickers."""

    AAPL = "AAPL"
    MSFT = "MSFT"
    NVDA = "NVDA"
    GOOGL = "GOOGL"
    META = "META"


SUPPORTED_COMPANY_LIST = ", ".join(ticker.value for ticker in CompanyTicker)


class RoutingDecision(BaseModel):
    """Structured routing output produced by the FinSight Router."""

    model_config = ConfigDict(frozen=True)

    query: str
    query_type: QueryType
    companies: list[CompanyTicker] = Field(default_factory=list)
    agents: list[AgentType] = Field(default_factory=list)
    requires_per_company_retrieval: bool = False
    company_source: Literal["explicit_filter", "query_extracted", "none"] = "none"
    unknown_companies: list[str] = Field(default_factory=list)
    needs_clarification: bool = False
    clarification_reason: str | None = None
    needs_llm_fallback: bool = False
    routing_method: Literal["deterministic"] = "deterministic"
    matched_rules: list[str] = Field(default_factory=list)


_COMPANY_ALIAS_PATTERNS: list[tuple[CompanyTicker, re.Pattern[str]]] = [
    (
        CompanyTicker.AAPL,
        re.compile(r"\b(?:AAPL|Apple(?:'s|s')?)\b", re.IGNORECASE),
    ),
    (
        CompanyTicker.MSFT,
        re.compile(r"\b(?:MSFT|Microsoft(?:'s|s')?)\b", re.IGNORECASE),
    ),
    (
        CompanyTicker.NVDA,
        re.compile(r"\b(?:NVDA|Nvidia(?:'s|s')?)\b", re.IGNORECASE),
    ),
    (
        CompanyTicker.GOOGL,
        re.compile(
            r"\b(?:GOOGL|GOOG|Google(?:'s|s')?|Alphabet(?:'s|s')?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        CompanyTicker.META,
        re.compile(
            r"\b(?:META|Meta(?:'s|s')?|Facebook(?:'s|s')?)\b",
            re.IGNORECASE,
        ),
    ),
]

_FILTER_NORMALIZATION: dict[str, CompanyTicker] = {
    "AAPL": CompanyTicker.AAPL,
    "APPLE": CompanyTicker.AAPL,
    "MSFT": CompanyTicker.MSFT,
    "MICROSOFT": CompanyTicker.MSFT,
    "NVDA": CompanyTicker.NVDA,
    "NVIDIA": CompanyTicker.NVDA,
    "GOOGL": CompanyTicker.GOOGL,
    "GOOG": CompanyTicker.GOOGL,
    "GOOGLE": CompanyTicker.GOOGL,
    "ALPHABET": CompanyTicker.GOOGL,
    "META": CompanyTicker.META,
    "FACEBOOK": CompanyTicker.META,
}

# Common non-supported public companies / AI labs that may appear in queries
# even in lowercase or without possessive markers.
_KNOWN_UNSUPPORTED_COMPANIES: dict[str, str] = {
    "amazon": "Amazon",
    "amzn": "AMZN",
    "aws": "AWS",
    "tesla": "Tesla",
    "tsla": "TSLA",
    "netflix": "Netflix",
    "nflx": "NFLX",
    "oracle": "Oracle",
    "orcl": "ORCL",
    "ibm": "IBM",
    "intel": "Intel",
    "intc": "INTC",
    "amd": "AMD",
    "broadcom": "Broadcom",
    "avgo": "AVGO",
    "qualcomm": "Qualcomm",
    "qcom": "QCOM",
    "salesforce": "Salesforce",
    "crm": "CRM",
    "adobe": "Adobe",
    "adbe": "ADBE",
    "uber": "Uber",
    "snowflake": "Snowflake",
    "palantir": "Palantir",
    "pltr": "PLTR",
    "openai": "OpenAI",
    "anthropic": "Anthropic",
    "tsmc": "TSMC",
    "tsm": "TSM",
    "samsung": "Samsung",
    "walmart": "Walmart",
    "wmt": "WMT",
    "disney": "Disney",
    "spotify": "Spotify",
    "berkshire": "Berkshire",
    "jpmorgan": "JPMorgan",
    "goldman": "Goldman Sachs",
}

_UPPERCASE_TICKER_STOPWORDS: set[str] = {
    "AI",
    "ML",
    "NLP",
    "IT",
    "US",
    "UK",
    "EU",
    "SEC",
    "DOJ",
    "FTC",
    "FDA",
    "IRS",
    "GDPR",
    "DMA",
    "DSA",
    "EDGAR",
    "10K",
    "FY",
    "CY",
    "Q1",
    "Q2",
    "Q3",
    "Q4",
    "YOY",
    "QOQ",
    "YTD",
    "TTM",
    "CAGR",
    "GAAP",
    "EPS",
    "ROI",
    "ROE",
    "ROA",
    "ROIC",
    "WACC",
    "DCF",
    "FCF",
    "ARR",
    "MRR",
    "TAM",
    "CAPEX",
    "OPEX",
    "COGS",
    "SGA",
    "SBC",
    "ASP",
    "FX",
    "GDP",
    "CPI",
    "USD",
    "EUR",
    "API",
    "SDK",
    "GPU",
    "CPU",
    "TPU",
    "NPU",
    "HBM",
    "OEM",
    "ODM",
    "CEO",
    "CFO",
    "COO",
    "CTO",
    "IPO",
    "ETF",
    "LLM",
    "RAG",
    "PC",
    "VR",
    "AR",
    "XR",
    "OS",
    "IOS",
    "MAC",
    "VS",
    "EBITDA",
    "EBIT",
    "USA",
    "EMEA",
    "APAC",
    "COVID",
    "ESG",
    "B2B",
    "B2C",
    "SAAS",
    "IAAS",
    "PAAS",
}

_NON_COMPANY_PROPER_NOUNS: set[str] = {
    "company",
    "companies",
    "management",
    "board",
    "quarter",
    "year",
    "fiscal",
    "today",
    "yesterday",
    "sec",
    "doj",
    "ftc",
    "fda",
    "irs",
    "fed",
    "treasury",
    "edgar",
    "iphone",
    "ipad",
    "mac",
    "watch",
    "azure",
    "office",
    "windows",
    "linkedin",
    "github",
    "youtube",
    "android",
    "chrome",
    "gemini",
    "copilot",
    "instagram",
    "whatsapp",
    "threads",
    "reality",
    "blackwell",
    "hopper",
    "cuda",
    "cloud",
    "search",
    "services",
    "hardware",
    "software",
    "products",
    "advertising",
    "revenue",
    "sales",
    "income",
    "profit",
    "margins",
    "growth",
    "risks",
    "risk",
    "strategy",
    "strategies",
    "businesses",
    "business",
    "segment",
    "segments",
    "government",
    "congress",
    "market",
    "industry",
    "competitor",
    "competitors",
    "america",
    "china",
    "europe",
    "asia",
    "what",
    "which",
    "who",
    "how",
    "when",
    "where",
    "why",
    "compare",
    "between",
    "across",
    "item",
}

_SUPPORTED_COMPANY_TOKENS: set[str] = {
    "aapl",
    "apple",
    "msft",
    "microsoft",
    "nvda",
    "nvidia",
    "googl",
    "goog",
    "google",
    "alphabet",
    "meta",
    "facebook",
}

_POSSESSIVE_ENTITY_PATTERN = re.compile(
    r"\b([A-Z][A-Za-z0-9&-]{1,})(?:'s|s')\b"
)
_UPPERCASE_TICKER_PATTERN = re.compile(r"\b([A-Z]{2,5})\b")
_COMPARISON_PAIR_PATTERN = re.compile(
    r"\b([A-Z][A-Za-z0-9&-]{1,})\s+(?:vs\.?|versus)\s+([A-Z][A-Za-z0-9&-]{1,})\b"
)

_COMPARISON_CUES: list[tuple[str, re.Pattern[str]]] = [
    ("cue:compare", re.compile(r"\bcompare\b", re.IGNORECASE)),
    ("cue:comparison", re.compile(r"\bcomparison\b", re.IGNORECASE)),
    ("cue:versus", re.compile(r"\b(?:versus|vs\.?)\b", re.IGNORECASE)),
    (
        "cue:compared_to",
        re.compile(r"\bcompared\s+(?:to|with)\b", re.IGNORECASE),
    ),
    (
        "cue:differences_between",
        re.compile(r"\bdifferences?\s+between\b", re.IGNORECASE),
    ),
    (
        "cue:between_and",
        re.compile(r"\bbetween\b.+\band\b", re.IGNORECASE),
    ),
    ("cue:across", re.compile(r"\bacross\b", re.IGNORECASE)),
]

_SINGLE_COMPANY_TIME_COMPARISON_PATTERN = re.compile(
    r"\b(?:last\s+year|prior\s+year|previous\s+year|year[- ]over[- ]year|yoy|"
    r"20\d{2}\s+(?:to|and|vs\.?|versus)\s+20\d{2})\b",
    re.IGNORECASE,
)

_RISK_CUES: list[tuple[str, re.Pattern[str]]] = [
    ("cue:risk_factors", re.compile(r"\brisk\s+factors?\b", re.IGNORECASE)),
    ("cue:risk", re.compile(r"\brisks?\b", re.IGNORECASE)),
    ("cue:threat", re.compile(r"\bthreats?\b", re.IGNORECASE)),
    (
        "cue:vulnerability",
        re.compile(r"\bvulnerabilit(?:y|ies)\b", re.IGNORECASE),
    ),
    ("cue:uncertainty", re.compile(r"\buncertaint(?:y|ies)\b", re.IGNORECASE)),
    ("cue:exposure", re.compile(r"\bexposures?\b", re.IGNORECASE)),
    ("cue:litigation", re.compile(r"\blitigation\b", re.IGNORECASE)),
    ("cue:cybersecurity", re.compile(r"\bcybersecurity\b", re.IGNORECASE)),
    ("cue:downside", re.compile(r"\bdownside\b", re.IGNORECASE)),
    (
        "cue:regulatory_risk",
        re.compile(
            r"\bregulatory\s+(?:risks?|challenges?|headwinds?|scrutiny)\b",
            re.IGNORECASE,
        ),
    ),
    ("cue:concern", re.compile(r"\bconcerns?\b", re.IGNORECASE)),
]

_SENTIMENT_CUES: list[tuple[str, re.Pattern[str]]] = [
    ("cue:outlook", re.compile(r"\boutlook\b", re.IGNORECASE)),
    ("cue:sentiment", re.compile(r"\bsentiment\b", re.IGNORECASE)),
    ("cue:tone", re.compile(r"\btone\b", re.IGNORECASE)),
    (
        "cue:optimism",
        re.compile(r"\boptimis(?:m|tic)\b", re.IGNORECASE),
    ),
    (
        "cue:pessimism",
        re.compile(r"\bpessimis(?:m|tic)\b", re.IGNORECASE),
    ),
    (
        "cue:confidence",
        re.compile(r"\b(?:confidence|confident)\b", re.IGNORECASE),
    ),
    ("cue:expectations", re.compile(r"\bexpectations?\b", re.IGNORECASE)),
    ("cue:headwinds", re.compile(r"\bheadwinds?\b", re.IGNORECASE)),
    ("cue:tailwinds", re.compile(r"\btailwinds?\b", re.IGNORECASE)),
    ("cue:bullish_bearish", re.compile(r"\b(?:bullish|bearish)\b", re.IGNORECASE)),
    ("cue:prospects", re.compile(r"\bprospects?\b", re.IGNORECASE)),
    ("cue:guidance", re.compile(r"\bguidance\b", re.IGNORECASE)),
    (
        "cue:management_view",
        re.compile(
            r"\bmanagement(?:'s)?\s+(?:view|commentary|perspective|stance)\b",
            re.IGNORECASE,
        ),
    ),
]

# Strong financial/research indicators that indicate a distinct research need
# even when risk cues are also present (used to detect mixed Research+Risk
# queries, without treating risk topics like "business" or "AI" as mixed).
_MIXED_RESEARCH_CUES: list[tuple[str, re.Pattern[str]]] = [
    ("research:net_sales", re.compile(r"\bnet\s+sales\b", re.IGNORECASE)),
    ("research:revenue", re.compile(r"\brevenue(?:s)?\b", re.IGNORECASE)),
    ("research:earnings", re.compile(r"\bearnings\b", re.IGNORECASE)),
    (
        "research:profitability",
        re.compile(r"\b(?:profit|profitability|net\s+income|operating\s+income)\b", re.IGNORECASE),
    ),
    ("research:margins", re.compile(r"\bmargins?\b", re.IGNORECASE)),
    ("research:cash_flow", re.compile(r"\bcash\s+flows?\b", re.IGNORECASE)),
    ("research:balance_sheet", re.compile(r"\bbalance\s+sheet\b", re.IGNORECASE)),
    ("research:capex", re.compile(r"\b(?:capex|capital\s+expenditures?)\b", re.IGNORECASE)),
    (
        "research:growth",
        re.compile(r"\brevenue\s+growth|\bgrowth\s+(?:drivers?|rate)\b", re.IGNORECASE),
    ),
    (
        "research:products_services",
        re.compile(r"\bproducts?\s+and\s+services?\b", re.IGNORECASE),
    ),
    (
        "research:strategy",
        re.compile(r"\bstrateg(?:y|ies)\b", re.IGNORECASE),
    ),
]


class Router:
    """
    Deterministic rule-based router for FinSight queries.

    Responsibilities:
    - Validate query and optional explicit company filters
    - Extract canonical company tickers from query text
    - Detect unsupported/unknown company mentions and filter conflicts
    - Classify queries into fundamental, risk, sentiment, or comparison
    - Select the task agents to invoke without executing retrieval or LLMs
    """

    def route(
        self,
        query: str,
        company_filters: str | Sequence[str] | None = None,
    ) -> RoutingDecision:
        """Route a user query (with optional explicit company filters)."""
        normalized_query = self._validate_query(query)
        explicit_companies = self._normalize_company_filters(company_filters)

        query_companies = self._extract_supported_companies(normalized_query)
        unknown_companies = self._extract_unknown_companies(normalized_query)

        matched_rules: list[str] = []
        company_source: Literal["explicit_filter", "query_extracted", "none"]
        target_companies: list[CompanyTicker]

        if explicit_companies is not None:
            target_companies = explicit_companies
            company_source = "explicit_filter"
            matched_rules.append("company_source:explicit_filter")
        elif query_companies:
            target_companies = query_companies
            company_source = "query_extracted"
            matched_rules.append("company_source:query_extracted")
        else:
            target_companies = []
            company_source = "none"
            matched_rules.append("company_source:none")

        comparison_matches = self._match_cues(normalized_query, _COMPARISON_CUES)
        risk_matches = self._match_cues(normalized_query, _RISK_CUES)
        sentiment_matches = self._match_cues(normalized_query, _SENTIMENT_CUES)
        mixed_research_matches = self._match_cues(
            normalized_query, _MIXED_RESEARCH_CUES
        )

        matched_rules.extend(comparison_matches)
        matched_rules.extend(risk_matches)
        matched_rules.extend(sentiment_matches)
        matched_rules.extend(mixed_research_matches)

        distinct_mentioned_count = len(target_companies) + len(unknown_companies)
        has_time_comparison = bool(
            _SINGLE_COMPANY_TIME_COMPARISON_PATTERN.search(normalized_query)
        )

        is_comparison = self._is_comparison_query(
            target_companies=target_companies,
            query_companies=query_companies,
            unknown_companies=unknown_companies,
            comparison_matches=comparison_matches,
            has_time_comparison=has_time_comparison,
            explicit_companies=explicit_companies,
        )

        query_type = self._classify_query_type(
            is_comparison=is_comparison,
            risk_matches=risk_matches,
            sentiment_matches=sentiment_matches,
            matched_rules=matched_rules,
        )

        clarification_reason = self._check_clarification_needed(
            explicit_companies=explicit_companies,
            query_companies=query_companies,
            target_companies=target_companies,
            unknown_companies=unknown_companies,
            query_type=query_type,
        )

        if clarification_reason is not None:
            matched_rules.append("clarification_required")
            return RoutingDecision(
                query=normalized_query,
                query_type=query_type,
                companies=target_companies,
                agents=[],
                requires_per_company_retrieval=False,
                company_source=company_source,
                unknown_companies=unknown_companies,
                needs_clarification=True,
                clarification_reason=clarification_reason,
                needs_llm_fallback=False,
                matched_rules=matched_rules,
            )

        agents = self._select_agents(
            query_type=query_type,
            risk_matches=risk_matches,
            sentiment_matches=sentiment_matches,
            mixed_research_matches=mixed_research_matches,
            matched_rules=matched_rules,
        )

        requires_per_company = (
            query_type == QueryType.COMPARISON and len(target_companies) > 1
        ) or len(target_companies) > 1

        if distinct_mentioned_count > 1:
            matched_rules.append("multi_company_detected")

        return RoutingDecision(
            query=normalized_query,
            query_type=query_type,
            companies=target_companies,
            agents=agents,
            requires_per_company_retrieval=requires_per_company,
            company_source=company_source,
            unknown_companies=[],
            needs_clarification=False,
            clarification_reason=None,
            needs_llm_fallback=False,
            matched_rules=matched_rules,
        )

    @staticmethod
    def _validate_query(query: str) -> str:
        if not isinstance(query, str):
            raise ValueError("Query must be a string.")
        stripped = query.strip()
        if not stripped:
            raise ValueError("Query must not be empty.")
        if not re.search(r"[A-Za-z0-9]", stripped):
            raise ValueError("Query must contain alphanumeric characters.")
        return stripped

    @staticmethod
    def _normalize_company_filters(
        company_filters: str | Sequence[str] | None,
    ) -> list[CompanyTicker] | None:
        if company_filters is None:
            return None

        raw_items: Sequence[str]
        if isinstance(company_filters, str):
            raw_items = [company_filters]
        else:
            raw_items = company_filters

        if len(raw_items) == 0:
            return None

        normalized: list[CompanyTicker] = []
        seen: set[CompanyTicker] = set()

        for item in raw_items:
            if not isinstance(item, str) or not item.strip():
                raise ValueError("Company filter entries must be non-empty strings.")
            key = item.strip().upper()
            ticker = _FILTER_NORMALIZATION.get(key)
            if ticker is None:
                raise ValueError(
                    f"Unsupported company in filter: {item!r}. "
                    f"Supported tickers: {SUPPORTED_COMPANY_LIST}."
                )
            if ticker not in seen:
                seen.add(ticker)
                normalized.append(ticker)

        return normalized

    @staticmethod
    def _extract_supported_companies(query: str) -> list[CompanyTicker]:
        """Extract supported company tickers in order of first mention."""
        earliest_match: dict[CompanyTicker, int] = {}

        for ticker, pattern in _COMPANY_ALIAS_PATTERNS:
            match = pattern.search(query)
            if match is not None:
                earliest_match[ticker] = match.start()

        return [
            ticker
            for ticker, _ in sorted(earliest_match.items(), key=lambda pair: pair[1])
        ]

    @staticmethod
    def _extract_unknown_companies(query: str) -> list[str]:
        """
        Deterministically detect references to unsupported companies.

        Combines:
        1. Known unsupported public companies / AI firms
        2. Uppercase 2-5 letter ticker-like tokens outside stopwords
        3. Capitalized possessive entities and `X vs Y` slots outside
           product/financial nouns
        """
        found: list[tuple[int, str]] = []
        seen_lower: set[str] = set()

        def add_mention(pos: int, label: str) -> None:
            norm = label.lower()
            if norm in _SUPPORTED_COMPANY_TOKENS or norm in _NON_COMPANY_PROPER_NOUNS:
                return
            if norm not in seen_lower:
                seen_lower.add(norm)
                found.append((pos, label))

        for key, canonical_label in _KNOWN_UNSUPPORTED_COMPANIES.items():
            pattern = re.compile(rf"\b{re.escape(key)}(?:'s|s')?\b", re.IGNORECASE)
            match = pattern.search(query)
            if match is not None:
                add_mention(match.start(), canonical_label)

        for match in _UPPERCASE_TICKER_PATTERN.finditer(query):
            token = match.group(1)
            if token in _UPPERCASE_TICKER_STOPWORDS:
                continue
            if token.lower() in _SUPPORTED_COMPANY_TOKENS:
                continue
            add_mention(match.start(), token)

        for match in _POSSESSIVE_ENTITY_PATTERN.finditer(query):
            entity = match.group(1)
            add_mention(match.start(), entity)

        for match in _COMPARISON_PAIR_PATTERN.finditer(query):
            for group_idx in (1, 2):
                entity = match.group(group_idx)
                add_mention(match.start(group_idx), entity)

        found.sort(key=lambda pair: pair[0])
        return [label for _, label in found]

    @staticmethod
    def _match_cues(
        query: str,
        cues: list[tuple[str, re.Pattern[str]]],
    ) -> list[str]:
        return [name for name, pattern in cues if pattern.search(query) is not None]

    @staticmethod
    def _is_comparison_query(
        *,
        target_companies: list[CompanyTicker],
        query_companies: list[CompanyTicker],
        unknown_companies: list[str],
        comparison_matches: list[str],
        has_time_comparison: bool,
        explicit_companies: list[CompanyTicker] | None,
    ) -> bool:
        if len(target_companies) >= 2:
            return True
        if len(query_companies) + len(unknown_companies) >= 2:
            return True
        if explicit_companies is None and comparison_matches:
            # Avoid turning single-company year-over-year phrasing into a
            # cross-company comparison unless a cross-company marker exists.
            if len(query_companies) == 1 and has_time_comparison:
                return False
            # Single-company queries with "compare X and Y" (e.g. products/services)
            # are handled as single-company research unless `vs`/`versus` or
            # missing company context is present.
            if len(query_companies) == 1 and not any(
                m in ("cue:versus", "cue:differences_between")
                for m in comparison_matches
            ):
                return False
            return True
        if explicit_companies is not None and len(explicit_companies) == 1 and comparison_matches:
            if any(m in ("cue:versus", "cue:differences_between") for m in comparison_matches):
                return True
        return False

    @staticmethod
    def _classify_query_type(
        *,
        is_comparison: bool,
        risk_matches: list[str],
        sentiment_matches: list[str],
        matched_rules: list[str],
    ) -> QueryType:
        if is_comparison:
            matched_rules.append("query_type:comparison")
            return QueryType.COMPARISON
        if risk_matches and not sentiment_matches:
            matched_rules.append("query_type:risk")
            return QueryType.RISK
        if sentiment_matches and not risk_matches:
            matched_rules.append("query_type:sentiment")
            return QueryType.SENTIMENT
        if risk_matches and sentiment_matches:
            # Explicit risk keywords ("risk", "risk factor", "threat") take
            # precedence over outlook/sentiment when both appear.
            matched_rules.append("query_type:risk_over_sentiment")
            return QueryType.RISK
        matched_rules.append("query_type:fundamental_default")
        return QueryType.FUNDAMENTAL

    @staticmethod
    def _check_clarification_needed(
        *,
        explicit_companies: list[CompanyTicker] | None,
        query_companies: list[CompanyTicker],
        target_companies: list[CompanyTicker],
        unknown_companies: list[str],
        query_type: QueryType,
    ) -> str | None:
        if explicit_companies is not None:
            excluded = [c.value for c in query_companies if c not in explicit_companies]
            if excluded or unknown_companies:
                parts: list[str] = []
                if excluded:
                    parts.append(
                        f"query mentions company/companies ({', '.join(excluded)}) "
                        f"excluded by the supplied company filter "
                        f"({', '.join(c.value for c in explicit_companies)})"
                    )
                if unknown_companies:
                    parts.append(
                        f"query mentions unsupported company/companies "
                        f"({', '.join(unknown_companies)})"
                    )
                return "Clarification required: " + "; ".join(parts) + "."

        if unknown_companies:
            return (
                f"Unsupported company/companies mentioned: "
                f"{', '.join(unknown_companies)}. "
                f"Supported companies are: {SUPPORTED_COMPANY_LIST}."
            )

        if not target_companies:
            return (
                "No supported company could be identified in the query. "
                f"Please specify one or more of: {SUPPORTED_COMPANY_LIST}."
            )

        if query_type == QueryType.COMPARISON and len(target_companies) < 2:
            return (
                "Comparison queries require at least two supported companies. "
                f"Identified only: {', '.join(c.value for c in target_companies)}. "
                f"Supported companies are: {SUPPORTED_COMPANY_LIST}."
            )

        return None

    @staticmethod
    def _select_agents(
        *,
        query_type: QueryType,
        risk_matches: list[str],
        sentiment_matches: list[str],
        mixed_research_matches: list[str],
        matched_rules: list[str],
    ) -> list[AgentType]:
        has_risk = bool(risk_matches)
        has_mixed_research = bool(mixed_research_matches) or bool(sentiment_matches)

        if query_type == QueryType.RISK:
            if has_mixed_research:
                matched_rules.append("agents:mixed_research_and_risk")
                return [AgentType.RESEARCH, AgentType.RISK, AgentType.SYNTHESIS]
            matched_rules.append("agents:risk_and_synthesis")
            return [AgentType.RISK, AgentType.SYNTHESIS]

        if query_type == QueryType.COMPARISON:
            if has_risk and has_mixed_research:
                matched_rules.append("agents:comparison_mixed_research_and_risk")
                return [AgentType.RESEARCH, AgentType.RISK, AgentType.SYNTHESIS]
            if has_risk:
                matched_rules.append("agents:comparison_risk_and_synthesis")
                return [AgentType.RISK, AgentType.SYNTHESIS]
            matched_rules.append("agents:comparison_research_and_synthesis")
            return [AgentType.RESEARCH, AgentType.SYNTHESIS]

        # FUNDAMENTAL or SENTIMENT
        if has_risk:
            matched_rules.append("agents:mixed_research_and_risk")
            return [AgentType.RESEARCH, AgentType.RISK, AgentType.SYNTHESIS]

        matched_rules.append("agents:research_and_synthesis")
        return [AgentType.RESEARCH, AgentType.SYNTHESIS]
