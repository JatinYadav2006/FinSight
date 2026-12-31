"""
30-question manually verified FinSight benchmark dataset.

Categories (per specification Section 11):
- 5 fundamental financial questions
- 5 risk questions
- 4 profitability questions
- 4 forward-looking / business outlook questions
- 4 competitive questions
- 8 cross-company synthesis questions
Total = 30 questions.

All reference answers, key facts, and chunk IDs are grounded directly in the
pinned ChromaDB 10-K corpus (AAPL 2025; MSFT, NVDA, GOOGL, META 2026).
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from src.agents.router import CompanyTicker
from src.models import SectionID


class BenchmarkCategory(StrEnum):
    FUNDAMENTAL = "fundamental"
    RISK = "risk"
    PROFITABILITY = "profitability"
    OUTLOOK = "outlook"
    COMPETITIVE = "competitive"
    CROSS_COMPANY = "cross_company"


class BenchmarkQuestion(BaseModel):
    """Single manually verified benchmark question and reference answer."""

    model_config = ConfigDict(frozen=True)

    id: str
    category: BenchmarkCategory
    query: str
    expected_companies: list[CompanyTicker]
    expected_sections: list[SectionID]
    reference_answer: str
    expected_key_facts: list[str] = Field(default_factory=list)
    verified_chunk_ids: list[str] = Field(default_factory=list)


BENCHMARK_QUESTIONS: list[BenchmarkQuestion] = [
    # -----------------------------------------------------------------------
    # Fundamental financial questions (5)
    # -----------------------------------------------------------------------
    BenchmarkQuestion(
        id="Q01",
        category=BenchmarkCategory.FUNDAMENTAL,
        query="What were Apple's total net sales, Products net sales, and Services net sales in fiscal 2025?",
        expected_companies=[CompanyTicker.AAPL],
        expected_sections=[SectionID.ITEM_8],
        reference_answer=(
            "In fiscal 2025, Apple reported total net sales of $416,161 million, "
            "comprising $307,003 million in Products net sales and $109,158 million "
            "in Services net sales."
        ),
        expected_key_facts=["416,161", "307,003", "109,158"],
        verified_chunk_ids=["AAPL_2025_Item_8_001"],
    ),
    BenchmarkQuestion(
        id="Q02",
        category=BenchmarkCategory.FUNDAMENTAL,
        query="What was Microsoft's total revenue, Microsoft Cloud revenue, and Azure growth rate in fiscal 2026?",
        expected_companies=[CompanyTicker.MSFT],
        expected_sections=[SectionID.ITEM_7, SectionID.ITEM_8],
        reference_answer=(
            "In fiscal 2026, Microsoft's total revenue was $331,839 million, "
            "Microsoft Cloud revenue grew 27% to $214.4 billion, and Azure and "
            "other cloud services revenue grew 41%."
        ),
        expected_key_facts=["331,839", "214.4", "27%", "41%"],
        verified_chunk_ids=["MSFT_2026_Item_7_001", "MSFT_2026_Item_8_000"],
    ),
    BenchmarkQuestion(
        id="Q03",
        category=BenchmarkCategory.FUNDAMENTAL,
        query="What were NVIDIA's total revenue and Data Center computing and networking growth rates in fiscal 2026?",
        expected_companies=[CompanyTicker.NVDA],
        expected_sections=[SectionID.ITEM_7],
        reference_answer=(
            "NVIDIA's fiscal 2026 revenue was $215,938 million ($215.9 billion, up 65%). "
            "Data Center computing revenue grew 59% driven by Blackwell, and Data "
            "Center networking grew 142%."
        ),
        expected_key_facts=["215,938", "65%", "59%", "142%", "Blackwell"],
        verified_chunk_ids=["NVDA_2026_Item_7_004", "NVDA_2026_Item_7_011"],
    ),
    BenchmarkQuestion(
        id="Q04",
        category=BenchmarkCategory.FUNDAMENTAL,
        query="What were Alphabet's consolidated revenues, Google advertising revenues, and Google Cloud revenues in 2025?",
        expected_companies=[CompanyTicker.GOOGL],
        expected_sections=[SectionID.ITEM_7],
        reference_answer=(
            "In 2025, Alphabet's consolidated revenues were $402,836 million, "
            "Google advertising revenues were $294,691 million, and Google Cloud "
            "revenues were $58,705 million."
        ),
        expected_key_facts=["402,836", "294,691", "58,705"],
        verified_chunk_ids=["GOOGL_2026_Item_7_010", "GOOGL_2026_Item_7_013"],
    ),
    BenchmarkQuestion(
        id="Q05",
        category=BenchmarkCategory.FUNDAMENTAL,
        query="What were Meta's total revenue, Family of Apps revenue, and Reality Labs revenue in 2025?",
        expected_companies=[CompanyTicker.META],
        expected_sections=[SectionID.ITEM_7],
        reference_answer=(
            "In 2025, Meta's total revenue was $200,966 million (up 22%), "
            "consisting of $198,759 million from Family of Apps (including $196,175 "
            "million in advertising) and $2,207 million from Reality Labs."
        ),
        expected_key_facts=["200,966", "198,759", "196,175", "2,207"],
        verified_chunk_ids=["META_2026_Item_7_021"],
    ),
    # -----------------------------------------------------------------------
    # Risk questions (5)
    # -----------------------------------------------------------------------
    BenchmarkQuestion(
        id="Q06",
        category=BenchmarkCategory.RISK,
        query="What supply-chain and trade risks does Apple identify regarding its Asian outsourcing partners?",
        expected_companies=[CompanyTicker.AAPL],
        expected_sections=[SectionID.ITEM_1A],
        reference_answer=(
            "Apple discloses that a significant majority of its manufacturing is "
            "performed by outsourcing partners primarily in China mainland, India, "
            "Japan, South Korea, Taiwan, and Vietnam, exposing it to tariffs and "
            "import/export restrictions."
        ),
        expected_key_facts=["outsourcing", "China mainland", "tariffs", "Taiwan"],
        verified_chunk_ids=["AAPL_2025_Item_1A_002", "AAPL_2025_Item_7_002"],
    ),
    BenchmarkQuestion(
        id="Q07",
        category=BenchmarkCategory.RISK,
        query="What risks does Microsoft identify around developing and deploying AI across its platforms?",
        expected_companies=[CompanyTicker.MSFT],
        expected_sections=[SectionID.ITEM_1A],
        reference_answer=(
            "Microsoft discloses that issues in developing, deploying, and using AI "
            "(whether built by Microsoft or third parties) may cause reputational "
            "or competitive harm, liability, increased costs, or adverse operating results."
        ),
        expected_key_facts=["reputational", "competitive harm", "liability", "AI"],
        verified_chunk_ids=["MSFT_2026_Item_1A_020"],
    ),
    BenchmarkQuestion(
        id="Q08",
        category=BenchmarkCategory.RISK,
        query="What manufacturing, supply-demand, and export-control risks does NVIDIA disclose?",
        expected_companies=[CompanyTicker.NVDA],
        expected_sections=[SectionID.ITEM_1A],
        reference_answer=(
            "NVIDIA discloses risks from long manufacturing lead times, uncertain "
            "supply and capacity availability, demand forecasting mismatches, and "
            "export controls or sanctions that reduce demand and benefit competitors."
        ),
        expected_key_facts=["lead times", "supply", "export controls", "competitors"],
        verified_chunk_ids=["NVDA_2026_Item_1A_005", "NVDA_2026_Item_1A_039"],
    ),
    BenchmarkQuestion(
        id="Q09",
        category=BenchmarkCategory.RISK,
        query="What regulatory risks does Alphabet identify regarding cross-border personal data transfers?",
        expected_companies=[CompanyTicker.GOOGL],
        expected_sections=[SectionID.ITEM_1A],
        reference_answer=(
            "Alphabet discloses that evolving data privacy laws, supervisory "
            "enforcement actions, and legal/political challenges to cross-border "
            "data transfer mechanisms create uncertainty around processing personal data."
        ),
        expected_key_facts=["personal data", "cross-border", "enforcement", "transfer"],
        verified_chunk_ids=["GOOGL_2026_Item_1A_035"],
    ),
    BenchmarkQuestion(
        id="Q10",
        category=BenchmarkCategory.RISK,
        query="What privacy and regulatory compliance risks does Meta identify for its business?",
        expected_companies=[CompanyTicker.META],
        expected_sections=[SectionID.ITEM_1A],
        reference_answer=(
            "Meta cites ongoing compliance obligations under its FTC consent order, "
            "GDPR, U.S. state privacy laws, youth social media laws, DMA, DSA, and OSA, "
            "requiring substantial operational resources and risking material adverse effects."
        ),
        expected_key_facts=["FTC", "GDPR", "youth", "DMA", "DSA"],
        verified_chunk_ids=["META_2026_Item_1A_083", "META_2026_Item_1A_074"],
    ),
    # -----------------------------------------------------------------------
    # Profitability questions (4)
    # -----------------------------------------------------------------------
    BenchmarkQuestion(
        id="Q11",
        category=BenchmarkCategory.PROFITABILITY,
        query="How did Apple's Products and Services gross margins perform in fiscal 2025, and what drove those changes?",
        expected_companies=[CompanyTicker.AAPL],
        expected_sections=[SectionID.ITEM_7, SectionID.ITEM_8],
        reference_answer=(
            "Apple's total gross margin was $195,201 million. Products gross margin "
            "percentage decreased due to product mix and tariff costs, while Services "
            "gross margin and percentage increased due to higher Services net sales "
            "and a favorable mix of services."
        ),
        expected_key_facts=["195,201", "tariff", "Services", "mix"],
        verified_chunk_ids=["AAPL_2025_Item_7_005", "AAPL_2025_Item_8_001"],
    ),
    BenchmarkQuestion(
        id="Q12",
        category=BenchmarkCategory.PROFITABILITY,
        query="What happened to Microsoft's gross margin percentage and Microsoft Cloud gross margin in fiscal 2026?",
        expected_companies=[CompanyTicker.MSFT],
        expected_sections=[SectionID.ITEM_7, SectionID.ITEM_8],
        reference_answer=(
            "Microsoft's gross margin rose $31.6 billion (16%) to $225,465 million, "
            "but gross margin percentage dipped slightly and Microsoft Cloud gross "
            "margin percentage fell to 66% due to AI infrastructure investments and "
            "growing AI product usage."
        ),
        expected_key_facts=["225,465", "66%", "AI infrastructure"],
        verified_chunk_ids=["MSFT_2026_Item_7_007", "MSFT_2026_Item_8_000"],
    ),
    BenchmarkQuestion(
        id="Q13",
        category=BenchmarkCategory.PROFITABILITY,
        query="Why did NVIDIA's gross margin decline from 75.0% to 71.1% in fiscal 2026?",
        expected_companies=[CompanyTicker.NVDA],
        expected_sections=[SectionID.ITEM_7],
        reference_answer=(
            "NVIDIA's gross margin fell 3.9 percentage points from 75.0% to 71.1% "
            "as its business transitioned from Hopper HGX systems to Blackwell "
            "full-scale datacenter solutions and absorbed a $4.5 billion H20 excess "
            "inventory and purchase obligations charge."
        ),
        expected_key_facts=["71.1", "75.0", "Hopper", "Blackwell", "4.5 billion", "H20"],
        verified_chunk_ids=["NVDA_2026_Item_7_004", "NVDA_2026_Item_7_005"],
    ),
    BenchmarkQuestion(
        id="Q14",
        category=BenchmarkCategory.PROFITABILITY,
        query="What were Alphabet's operating income and operating margin in 2025 across Google Services, Google Cloud, and Other Bets?",
        expected_companies=[CompanyTicker.GOOGL],
        expected_sections=[SectionID.ITEM_7],
        reference_answer=(
            "Alphabet's consolidated operating income was $129,039 million at a 32% "
            "operating margin, comprising $139,404 million from Google Services, "
            "$13,910 million from Google Cloud, $(7,515) million from Other Bets, and "
            "$(16,760) million in Alphabet-level activities."
        ),
        expected_key_facts=["129,039", "32%", "139,404", "13,910", "7,515"],
        verified_chunk_ids=["GOOGL_2026_Item_7_010", "GOOGL_2026_Item_7_018"],
    ),
    # -----------------------------------------------------------------------
    # Forward-looking / business outlook questions (4)
    # -----------------------------------------------------------------------
    BenchmarkQuestion(
        id="Q15",
        category=BenchmarkCategory.OUTLOOK,
        query="What is Apple's outlook regarding the future impact of U.S. tariffs and macroeconomic conditions?",
        expected_companies=[CompanyTicker.AAPL],
        expected_sections=[SectionID.ITEM_7],
        reference_answer=(
            "Apple states that inflation, interest rates, currency fluctuations, "
            "and tariffs could materially impact future results, and that the "
            "ultimate impact of tariffs remains uncertain depending on additional "
            "U.S. tariffs, retaliatory measures, magnitude, and duration."
        ),
        expected_key_facts=["uncertain", "tariffs", "macroeconomic", "retaliatory"],
        verified_chunk_ids=["AAPL_2025_Item_7_001", "AAPL_2025_Item_7_002"],
    ),
    BenchmarkQuestion(
        id="Q16",
        category=BenchmarkCategory.OUTLOOK,
        query="What is Microsoft's outlook on its long-term investments in cloud and AI infrastructure?",
        expected_companies=[CompanyTicker.MSFT],
        expected_sections=[SectionID.ITEM_1, SectionID.ITEM_7],
        reference_answer=(
            "Microsoft states it is investing significant resources in security, "
            "cloud, and AI infrastructure to lead key technology areas over the "
            "long term and translate those investments into sustained growth, while "
            "adapting to dynamic global macroeconomic and geopolitical factors."
        ),
        expected_key_facts=["long term", "sustained growth", "cloud", "AI"],
        verified_chunk_ids=["MSFT_2026_Item_1_002", "MSFT_2026_Item_7_002"],
    ),
    BenchmarkQuestion(
        id="Q17",
        category=BenchmarkCategory.OUTLOOK,
        query="What is Meta's outlook for Reels monetization and long-term investments in AI and superintelligence?",
        expected_companies=[CompanyTicker.META],
        expected_sections=[SectionID.ITEM_1, SectionID.ITEM_7],
        reference_answer=(
            "Meta expects Reels to continue monetizing at a lower rate than Feed "
            "and Stories for the foreseeable future, while investing now in "
            "next-generation AI models and superintelligence despite difficulty "
            "predicting when superintelligence will be achieved."
        ),
        expected_key_facts=["Reels", "lower rate", "superintelligence", "foreseeable future"],
        verified_chunk_ids=["META_2026_Item_7_007", "META_2026_Item_1_001"],
    ),
    BenchmarkQuestion(
        id="Q18",
        category=BenchmarkCategory.OUTLOOK,
        query="What factors does Meta expect will drive its future effective tax rate and cash tax payments?",
        expected_companies=[CompanyTicker.META],
        expected_sections=[SectionID.ITEM_7],
        reference_answer=(
            "Meta expects the July 2025 One Big Beautiful Bill Act (OBBBA) to "
            "reduce U.S. federal cash tax payments in future years and expects "
            "Corporate Alternative Minimum Tax (CAMT) beginning in 2025, with future "
            "effective tax rates depending on tax law changes, CAMT valuation "
            "allowances, foreign-derived intangible income, and share-based compensation."
        ),
        expected_key_facts=["OBBBA", "CAMT", "cash tax", "effective tax rate"],
        verified_chunk_ids=["META_2026_Item_7_015", "META_2026_Item_7_027", "META_2026_Item_7_028"],
    ),
    # -----------------------------------------------------------------------
    # Competitive questions (4)
    # -----------------------------------------------------------------------
    BenchmarkQuestion(
        id="Q19",
        category=BenchmarkCategory.COMPETITIVE,
        query="What competitive and product-transition threats does Apple highlight in its Risk Factors?",
        expected_companies=[CompanyTicker.AAPL],
        expected_sections=[SectionID.ITEM_1A],
        reference_answer=(
            "Apple warns that new products and technologies may replace existing "
            "offerings with lower revenues and profit margins, quality defects can "
            "hurt market acceptance, and regulatory actions could force sharing "
            "innovations with competitors or weaken IP protection."
        ),
        expected_key_facts=["lower profit margins", "competitors", "intellectual property", "quality"],
        verified_chunk_ids=["AAPL_2025_Item_1A_006", "AAPL_2025_Item_1A_008"],
    ),
    BenchmarkQuestion(
        id="Q20",
        category=BenchmarkCategory.COMPETITIVE,
        query="How does Microsoft describe competitive dynamics across software, devices, and cloud-based services?",
        expected_companies=[CompanyTicker.MSFT],
        expected_sections=[SectionID.ITEM_7],
        reference_answer=(
            "Microsoft notes that markets for software, devices, and cloud-based "
            "services are dynamic and highly competitive, with rivals developing "
            "competing software, devices, and cloud suites as customer form-factor "
            "preferences evolve rapidly."
        ),
        expected_key_facts=["dynamic", "highly competitive", "cloud-based services", "form factors"],
        verified_chunk_ids=["MSFT_2026_Item_7_002"],
    ),
    BenchmarkQuestion(
        id="Q21",
        category=BenchmarkCategory.COMPETITIVE,
        query="How does NVIDIA seek to differentiate its full-stack accelerated computing platform against competitors?",
        expected_companies=[CompanyTicker.NVDA],
        expected_sections=[SectionID.ITEM_1, SectionID.ITEM_1A],
        reference_answer=(
            "NVIDIA uses a full-stack platform strategy combining hardware, systems, "
            "interconnects, algorithms, and software (including NVIDIA AI Enterprise, "
            "NIM, NeMo, and AI Blueprints) to outpace Moore's Law, while warning that "
            "export controls could benefit competitors with unrestricted alternatives."
        ),
        expected_key_facts=["full-stack", "Moore's Law", "NIM", "NeMo", "export controls"],
        verified_chunk_ids=["NVDA_2026_Item_1_009", "NVDA_2026_Item_1_010", "NVDA_2026_Item_1A_039"],
    ),
    BenchmarkQuestion(
        id="Q22",
        category=BenchmarkCategory.COMPETITIVE,
        query="What competitive pressures does Meta face regarding user engagement and younger demographics?",
        expected_companies=[CompanyTicker.META],
        expected_sections=[SectionID.ITEM_1, SectionID.ITEM_7],
        reference_answer=(
            "Meta faces competition from disruptive social/video products especially "
            "among younger users, and although Reels usage is growing, Reels "
            "monetizes at a lower rate than Feed and Stories."
        ),
        expected_key_facts=["younger users", "Reels", "Feed", "Stories"],
        verified_chunk_ids=["META_2026_Item_1_005", "META_2026_Item_7_007"],
    ),
    # -----------------------------------------------------------------------
    # Cross-company synthesis questions (8)
    # -----------------------------------------------------------------------
    BenchmarkQuestion(
        id="Q23",
        category=BenchmarkCategory.CROSS_COMPANY,
        query="Compare Microsoft's and Google's cloud revenue scale and growth drivers in their latest 10-K filings.",
        expected_companies=[CompanyTicker.MSFT, CompanyTicker.GOOGL],
        expected_sections=[SectionID.ITEM_7],
        reference_answer=(
            "Microsoft Cloud reached $214.4 billion (up 27%, with Azure and other "
            "cloud services up 41% and commercial RPO at $678 billion), whereas "
            "Google Cloud reached $58,705 million (up $15.5 billion from 2024) "
            "driven by GCP infrastructure and platform services and generated "
            "$13,910 million in operating income."
        ),
        expected_key_facts=["214.4", "41%", "58,705", "15.5", "13,910"],
        verified_chunk_ids=[
            "MSFT_2026_Item_7_001",
            "GOOGL_2026_Item_7_013",
            "GOOGL_2026_Item_7_015",
            "GOOGL_2026_Item_7_018",
        ],
    ),
    BenchmarkQuestion(
        id="Q24",
        category=BenchmarkCategory.CROSS_COMPANY,
        query="Compare Apple's and NVIDIA's supply-chain and manufacturing concentration risks.",
        expected_companies=[CompanyTicker.AAPL, CompanyTicker.NVDA],
        expected_sections=[SectionID.ITEM_1A, SectionID.ITEM_7],
        reference_answer=(
            "Apple relies on outsourcing partners primarily in China mainland, "
            "India, Japan, South Korea, Taiwan, and Vietnam and faces tariff and "
            "rare-earth/component risks, while NVIDIA faces long manufacturing lead "
            "times, capacity uncertainty, demand-estimation mismatches, and export "
            "controls affecting product availability and demand."
        ),
        expected_key_facts=["outsourcing", "tariffs", "lead times", "export controls"],
        verified_chunk_ids=[
            "AAPL_2025_Item_1A_002",
            "AAPL_2025_Item_7_002",
            "NVDA_2026_Item_1A_005",
            "NVDA_2026_Item_1A_039",
        ],
    ),
    BenchmarkQuestion(
        id="Q25",
        category=BenchmarkCategory.CROSS_COMPANY,
        query="Compare Meta's and Google's advertising revenue scale and AI-driven monetization strategies.",
        expected_companies=[CompanyTicker.META, CompanyTicker.GOOGL],
        expected_sections=[SectionID.ITEM_1, SectionID.ITEM_7],
        reference_answer=(
            "Google generated $294,691 million in 2025 advertising revenue ($224,532M "
            "Search & other, $40,367M YouTube ads, $29,792M Network) using AI tools "
            "like Performance Max and Demand Gen, while Meta generated $196,175 "
            "million in 2025 advertising revenue (up 22%) driven by improved ad "
            "targeting and measurement tools alongside Reels impression growth."
        ),
        expected_key_facts=["294,691", "224,532", "196,175", "Performance Max", "Reels"],
        verified_chunk_ids=[
            "GOOGL_2026_Item_1_005",
            "GOOGL_2026_Item_7_013",
            "META_2026_Item_7_021",
            "META_2026_Item_7_022",
        ],
    ),
    BenchmarkQuestion(
        id="Q26",
        category=BenchmarkCategory.CROSS_COMPANY,
        query="Compare Microsoft's and NVIDIA's AI platform strategies and enterprise AI offerings.",
        expected_companies=[CompanyTicker.MSFT, CompanyTicker.NVDA],
        expected_sections=[SectionID.ITEM_1, SectionID.ITEM_7],
        reference_answer=(
            "Microsoft embeds AI across cloud computing, productivity (Microsoft 365 "
            "Copilot), and security platforms while investing in OpenAI and AI "
            "infrastructure, whereas NVIDIA pursues a full-stack accelerated "
            "computing platform combining GPUs, NVLink networking, and NVIDIA AI "
            "Enterprise software (NIM, NeMo, AI Blueprints) for generative and agentic AI."
        ),
        expected_key_facts=["Copilot", "OpenAI", "full-stack", "NIM", "NeMo"],
        verified_chunk_ids=[
            "MSFT_2026_Item_1_000",
            "MSFT_2026_Item_7_005",
            "MSFT_2026_Item_7_008",
            "NVDA_2026_Item_1_001",
            "NVDA_2026_Item_1_009",
            "NVDA_2026_Item_1_010",
        ],
    ),
    BenchmarkQuestion(
        id="Q27",
        category=BenchmarkCategory.CROSS_COMPANY,
        query="Compare Apple's and Meta's regulatory and privacy compliance risks.",
        expected_companies=[CompanyTicker.AAPL, CompanyTicker.META],
        expected_sections=[SectionID.ITEM_1A, SectionID.ITEM_7],
        reference_answer=(
            "Apple highlights regulatory investigations and litigation that can force "
            "product modifications, country withdrawals, or sharing innovations with "
            "competitors, while Meta faces FTC consent order obligations, GDPR, U.S. "
            "state privacy laws, youth social media laws, DMA/DSA/OSA compliance, "
            "and ad-targeting restrictions from mobile OS providers such as Apple."
        ),
        expected_key_facts=["FTC", "GDPR", "DMA", "competitors", "Apple"],
        verified_chunk_ids=[
            "AAPL_2025_Item_1A_006",
            "META_2026_Item_1A_083",
            "META_2026_Item_7_005",
        ],
    ),
    BenchmarkQuestion(
        id="Q28",
        category=BenchmarkCategory.CROSS_COMPANY,
        query="Compare 2025 consolidated revenue, operating income, and R&D/expense dynamics across Alphabet and Meta.",
        expected_companies=[CompanyTicker.GOOGL, CompanyTicker.META],
        expected_sections=[SectionID.ITEM_7],
        reference_answer=(
            "In 2025, Alphabet generated $402,836 million in revenue and $129,039 "
            "million in operating income (32% margin), while Meta generated $200,966 "
            "million in revenue and $83,276 million in operating income alongside "
            "$57,372 million in R&D expense (29% of revenue, up 31%)."
        ),
        expected_key_facts=["402,836", "129,039", "200,966", "83,276", "57,372"],
        verified_chunk_ids=[
            "GOOGL_2026_Item_7_010",
            "META_2026_Item_7_020",
            "META_2026_Item_7_024",
        ],
    ),
    BenchmarkQuestion(
        id="Q29",
        category=BenchmarkCategory.CROSS_COMPANY,
        query="Compare fiscal 2026 revenue growth, gross margin trends, and operating income between Microsoft and NVIDIA.",
        expected_companies=[CompanyTicker.MSFT, CompanyTicker.NVDA],
        expected_sections=[SectionID.ITEM_7, SectionID.ITEM_8],
        reference_answer=(
            "In fiscal 2026, Microsoft generated $331,839 million in revenue and "
            "$155,237 million in operating income with Cloud gross margin at 66% "
            "(pressured by AI infrastructure investments), whereas NVIDIA generated "
            "$215,938 million in revenue (up 65%) and $130,387 million in operating "
            "income (up 60%) with gross margin declining 3.9 points to 71.1%."
        ),
        expected_key_facts=["331,839", "155,237", "66%", "215,938", "130,387", "71.1"],
        verified_chunk_ids=[
            "MSFT_2026_Item_7_007",
            "MSFT_2026_Item_8_000",
            "NVDA_2026_Item_7_004",
        ],
    ),
    BenchmarkQuestion(
        id="Q30",
        category=BenchmarkCategory.CROSS_COMPANY,
        query="Compare AI infrastructure investments and competitive positioning across Microsoft, Google, and Meta.",
        expected_companies=[CompanyTicker.MSFT, CompanyTicker.GOOGL, CompanyTicker.META],
        expected_sections=[SectionID.ITEM_1, SectionID.ITEM_7, SectionID.ITEM_1A],
        reference_answer=(
            "Microsoft is investing heavily in cloud and AI infrastructure (pressuring "
            "Cloud gross margin to 66%) while deploying Copilot and managing AI "
            "deployment risks; Alphabet integrates Gemini across Search, Workspace, "
            "and Google Cloud ($58,705M revenue) while funding shared AI research "
            "under Alphabet-level activities; and Meta is increasing computing and R&D "
            "($57,372M) to build next-generation AI models and superintelligence."
        ),
        expected_key_facts=["Copilot", "Gemini", "58,705", "57,372", "superintelligence"],
        verified_chunk_ids=[
            "MSFT_2026_Item_7_007",
            "MSFT_2026_Item_1A_020",
            "GOOGL_2026_Item_1_007",
            "GOOGL_2026_Item_7_013",
            "GOOGL_2026_Item_7_018",
            "META_2026_Item_1_001",
            "META_2026_Item_7_024",
        ],
    ),
]
