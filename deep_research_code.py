"""
Enhanced Deep Research Implementation - Iterative Approach
Features:
- Iterative query generation (discovery → validation → expansion)
- Evidence-driven search refinement
- Starts with minimal queries, expands based on findings
- Multi-tool search capabilities
- Identity disambiguation with comparison tables
"""

import asyncio
import json
import os
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from openai import AsyncAzureOpenAI
from tavily import TavilyClient

load_dotenv()

# ============================================================================
# DATA MODELS
# ============================================================================


@dataclass
class SourceInfo:
    """Tracks individual source with metadata"""

    url: str
    title: str
    summary: str
    tool_used: str
    confidence_score: int
    timestamp: str
    raw_content: Optional[str] = None


@dataclass
class SearchQuery:
    """Represents a search query with metadata"""

    query: str
    stage: str = "discovery"  # discovery, validation, expansion
    tool_preference: Optional[str] = "tavily"
    status: str = "pending"
    priority: str = "MEDIUM"


@dataclass
class SearchResult:
    """Represents search results for a query"""

    query: SearchQuery
    sources: List[SourceInfo]
    timestamp: str
    source_count: int


@dataclass
class ResearchStage:
    """Tracks current research stage and findings"""

    stage: str  # discovery, validation, expansion
    queries_executed: List[SearchQuery] = field(default_factory=list)
    results: List[SearchResult] = field(default_factory=list)
    key_findings: str = ""
    needs_validation: bool = True
    needs_expansion: bool = False
    confidence_level: float = 0.0


# ============================================================================
# ENHANCED SEARCH CLIENT (Same as before)
# ============================================================================


class EnhancedSearchClient:
    """Unified search client supporting multiple search providers"""

    def __init__(
        self,
        tavily_api_key: str = None,
        serper_api_key: str = None,
        serpapi_api_key: str = None,
        timeout: float = 30.0,
    ):
        self.timeout = timeout
        self.tavily_client = (
            TavilyClient(api_key=tavily_api_key) if tavily_api_key else None
        )
        self.serper_api_key = serper_api_key
        self.serpapi_api_key = serpapi_api_key

        # Track stats
        self.search_count = 0
        self.sources_found = 0

    async def search_tavily(
        self, query: str, max_results: int = 5, search_depth: str = "advanced"
    ) -> List[Dict[str, Any]]:
        """Execute Tavily search"""
        if not self.tavily_client:
            return []

        try:
            self.search_count += 1
            print(f"  🔍 Tavily Search #{self.search_count}: {query[:60]}...")

            result = self.tavily_client.search(
                query=query,
                max_results=max_results,
                search_depth=search_depth,
                include_raw_content=False,
            )

            if isinstance(result, dict) and "results" in result:
                self.sources_found += len(result["results"])
                return result["results"]
            return []

        except Exception as e:
            print(f"  ⚠️  Tavily search error: {str(e)}")
            return []

    async def search_google(
        self, query: str, max_results: int = 10
    ) -> List[Dict[str, Any]]:
        """Search using Serper.dev Google Search API"""
        if not self.serper_api_key:
            return []

        try:
            import requests

            self.search_count += 1
            print(f"  🔍 Google Search #{self.search_count}: {query[:60]}...")

            url = "https://google.serper.dev/search"
            headers = {
                "X-API-KEY": self.serper_api_key,
                "Content-Type": "application/json",
            }
            payload = {"q": query, "num": max_results}

            response = requests.post(url, json=payload, headers=headers, timeout=30)
            response.raise_for_status()
            result = response.json()

            if "organic" in result:
                results = []
                for item in result["organic"]:
                    results.append(
                        {
                            "title": item.get("title", ""),
                            "url": item.get("link", ""),
                            "content": item.get("snippet", ""),
                            "score": 0.8,
                        }
                    )
                self.sources_found += len(results)
                return results
            return []

        except Exception as e:
            print(f"  ⚠️  Google search error: {str(e)}")
            return []

    async def search_news(
        self, query: str, max_results: int = 10
    ) -> List[Dict[str, Any]]:
        """Search news articles using Serper.dev News API"""
        if not self.serper_api_key:
            return []

        try:
            import requests

            self.search_count += 1
            print(f"  📰 News Search #{self.search_count}: {query[:60]}...")

            url = "https://google.serper.dev/news"
            headers = {
                "X-API-KEY": self.serper_api_key,
                "Content-Type": "application/json",
            }
            payload = {"q": query, "num": max_results}

            response = requests.post(url, json=payload, headers=headers, timeout=30)
            response.raise_for_status()
            result = response.json()

            if "news" in result:
                results = []
                for item in result["news"]:
                    results.append(
                        {
                            "title": item.get("title", ""),
                            "url": item.get("link", ""),
                            "content": f"[{item.get('date', '')}] {item.get('snippet', '')}",
                            "score": 0.85,
                            "source": item.get("source", ""),
                        }
                    )
                self.sources_found += len(results)
                return results
            return []

        except Exception as e:
            print(f"  ⚠️  News search error: {str(e)}")
            return []

    async def search_linkedin(
        self, query: str, max_results: int = 5
    ) -> List[Dict[str, Any]]:
        """Search LinkedIn profiles using SerpAPI"""
        if not self.serpapi_api_key:
            return []

        try:
            import requests

            self.search_count += 1
            print(f"  💼 LinkedIn Search #{self.search_count}: {query[:60]}...")

            url = "https://serpapi.com/search"
            params = {
                "engine": "google",
                "q": f"{query} site:linkedin.com",
                "api_key": self.serpapi_api_key,
                "num": max_results,
            }

            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()
            result = response.json()

            if "organic_results" in result:
                results = []
                for item in result["organic_results"]:
                    results.append(
                        {
                            "title": item.get("title", ""),
                            "url": item.get("link", ""),
                            "content": item.get("snippet", ""),
                            "score": 0.9,
                        }
                    )
                self.sources_found += len(results)
                return results
            return []

        except Exception as e:
            print(f"  ⚠️  LinkedIn search error: {str(e)}")
            return []

    async def search_sanctions(self, name: str) -> List[Dict[str, Any]]:
        """Search for sanctions and watchlist information"""
        self.search_count += 1
        print(f"  ⚖️  Sanctions Search #{self.search_count}: {name[:60]}...")

        queries = [
            f"{name} OFAC sanctions",
            f"{name} UN sanctions list",
            f"{name} EU sanctions",
        ]

        all_results = []
        for query in queries[:2]:  # Limit to 2 queries
            results = await self.search_tavily(query, max_results=3)
            all_results.extend(results)

        return all_results[:5]

    async def search_company(self, company_name: str) -> List[Dict[str, Any]]:
        """Search for company information"""
        self.search_count += 1
        print(f"  🏢 Company Search #{self.search_count}: {company_name[:60]}...")

        query = f"{company_name} company"
        return await self.search_tavily(query, max_results=5)

    async def search_osint(self, query: str) -> List[Dict[str, Any]]:
        """OSINT-focused search using multiple techniques"""
        self.search_count += 1
        print(f"  🕵️  OSINT Search #{self.search_count}: {query[:60]}...")

        return await self.search_tavily(query, max_results=5)

    def calculate_confidence_score(self, source: Dict[str, Any], query: str) -> int:
        """Calculate confidence score (0-100)"""
        score = 50

        if "score" in source:
            score += int(source["score"] * 30)

        url = source.get("url", "")
        if any(domain in url for domain in [".gov", ".edu", ".org"]):
            score += 15
        elif any(domain in url for domain in [".com", ".net"]):
            score += 5

        content = source.get("content", "") or source.get("snippet", "")
        if len(content) > 500:
            score += 10
        elif len(content) > 200:
            score += 5

        title = source.get("title", "").lower()
        query_terms = query.lower().split()
        matching_terms = sum(1 for term in query_terms if term in title)
        score += min(matching_terms * 3, 15)

        return min(max(score, 0), 100)


# ============================================================================
# ITERATIVE QUERY GENERATION AGENT
# ============================================================================

ITERATIVE_QUERY_GENERATION_PROMPT = """You are a Query Generation Specialist responsible for iterative, evidence-driven deep research.

Your task is NOT to generate all search queries at once. Instead, follow a step-by-step expansion strategy.

AVAILABLE SEARCH TOOLS:
1. **tavily**: General web search (fast, broad discovery)
2. **google**: Google search via Serper (comprehensive background)
3. **news**: News articles (recent events, media mentions)
4. **linkedin**: Professional background and career history
5. **sanctions**: Sanctions, watchlists, PEP, compliance databases
6. **company**: Business records, directorships, ownership
7. **osint**: Multi-source open-source intelligence aggregation

ITERATIVE QUERY STRATEGY:

STAGE 1 – INITIAL DISCOVERY (START HERE)
- Generate ONLY 1-2 simple, high-confidence queries
- Focus on basic identification
- Prefer broad tools (tavily, google)
- Keep queries simple: just the name or basic identifier

STAGE 2 – VALIDATION & CONFIRMATION
- Based on Stage 1 findings, generate 2-4 targeted queries to:
  - Confirm identity (if multiple people with same name found)
  - Verify key facts from Stage 1
  - Resolve ambiguities
- Use cross-verification with different tools

STAGE 3 – DEEPENING & EXPANSION
- Only after validation, generate 3-6 queries to explore:
  - Recent developments (news)
  - Professional connections (linkedin, company)
  - Compliance checks (sanctions, osint)

TOOL SELECTION:
- "tavily" → initial discovery, quick checks
- "google" → detailed background
- "news" → recent information
- "linkedin" → employment history
- "company" → business ties
- "sanctions" → compliance checks
- "osint" → intelligence validation

CRITICAL RULES:
- ALWAYS start with Stage 1 (discovery) - just 1-2 simple queries
- Do NOT generate all queries at once
- Each stage builds on confirmed findings from previous stage
- Keep queries simple and focused

OUTPUT FORMAT (JSON):
{
  "stage": "discovery | validation | expansion",
  "queries": [
    {
      "query": "simple search string",
      "tool_preference": "tavily | google | news | linkedin | sanctions | company | osint"
    }
  ],
  "rationale": "Why these queries at this stage",
  "next_stage_ready": false
}

For discovery stage: Generate ONLY 1-2 basic queries.
Example: If researching "John Smith", start with just: "John Smith" using tavily."""


class IterativeQueryGenerationAgent:
    """Generates queries iteratively based on stage and previous findings"""

    def __init__(self, client: AsyncAzureOpenAI, model: str = "gpt-4.1"):
        self.client = client
        self.model = model

    async def generate_queries(
        self,
        user_query: str,
        stage: str = "discovery",
        previous_findings: Optional[str] = None,
    ) -> Tuple[str, List[SearchQuery], str]:
        """
        Generate queries for a specific research stage

        Returns:
            stage: current stage
            queries: list of SearchQuery objects
            rationale: explanation from the model
        """

        user_content = f"""Research topic:
{user_query}

Current stage: {stage}
"""

        if previous_findings:
            user_content += f"""
Confirmed findings from previous stage:
{previous_findings}

Based on these findings, generate the next set of queries.
"""
        else:
            user_content += "\nThis is the initial query. Start with Stage 1 (discovery) - generate ONLY 1-2 simple queries."

        messages = [
            {"role": "system", "content": ITERATIVE_QUERY_GENERATION_PROMPT},
            {"role": "user", "content": user_content},
        ]

        response = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            response_format={"type": "json_object"},
        )

        result = json.loads(response.choices[0].message.content)

        stage = result.get("stage", "discovery")
        rationale = result.get("rationale", "")

        queries = [
            SearchQuery(
                stage=stage,
                query=q["query"],
                tool_preference=q.get("tool_preference", "tavily"),
            )
            for q in result.get("queries", [])
        ]

        return stage, queries, rationale


# ============================================================================
# FINDINGS ANALYZER
# ============================================================================

FINDINGS_ANALYSIS_PROMPT = """You are a Research Findings Analyzer.

Analyze search results and determine:
1. What key information was discovered?
2. Is the information reliable and consistent?
3. Are there ambiguities or contradictions that need validation?
4. Should we proceed to the next research stage?

OUTPUT FORMAT (JSON):
{
  "key_findings": "Summary of confirmed information",
  "confidence_level": 0.0-1.0,
  "ambiguities": ["list of unclear points"],
  "needs_validation": true|false,
  "needs_expansion": true|false,
  "recommended_next_stage": "validation|expansion|complete",
  "rationale": "Why this recommendation"
}

Confidence levels:
- 0.0-0.4: Low confidence, needs validation
- 0.5-0.7: Medium confidence, may need validation
- 0.8-1.0: High confidence, ready for expansion"""


class FindingsAnalyzer:
    """Analyzes search results to determine next research stage"""

    def __init__(self, client: AsyncAzureOpenAI, model: str = "gpt-4.1"):
        self.client = client
        self.model = model

    async def analyze_findings(
        self,
        user_query: str,
        current_stage: str,
        results: List[SearchResult],
    ) -> Dict[str, Any]:
        """Analyze findings and recommend next stage"""

        # Prepare results summary
        results_summary = []
        for r in results:
            results_summary.append(
                f"Query: {r.query.query} (Tool: {r.query.tool_preference})"
            )
            results_summary.append(f"Sources found: {r.source_count}")
            for src in r.sources[:3]:
                results_summary.append(f"  - [{src.confidence_score}%] {src.title}")
                results_summary.append(f"    {src.summary[:200]}")

        messages = [
            {"role": "system", "content": FINDINGS_ANALYSIS_PROMPT},
            {
                "role": "user",
                "content": f"""
                Original Query: {user_query}
                Current Stage: {current_stage}

                Search Results:
                {chr(10).join(results_summary)}

                Analyze these findings and recommend next steps.
                """,
            },
        ]

        response = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            response_format={"type": "json_object"},
        )

        return json.loads(response.choices[0].message.content)


# ============================================================================
# SEARCH EXECUTOR
# ============================================================================


class SearchExecutor:
    """Executes search queries and collects results"""

    def __init__(self, search_client: EnhancedSearchClient):
        self.search_client = search_client

    async def execute_query(self, query: SearchQuery) -> SearchResult:
        """Execute a single search query"""

        tool = query.tool_preference or "tavily"
        sources = []

        try:
            # Route to appropriate search tool
            if tool == "tavily":
                raw_results = await self.search_client.search_tavily(
                    query.query, max_results=5
                )
            elif tool == "google":
                raw_results = await self.search_client.search_google(
                    query.query, max_results=8
                )
            elif tool == "news":
                raw_results = await self.search_client.search_news(
                    query.query, max_results=8
                )
            elif tool == "linkedin":
                raw_results = await self.search_client.search_linkedin(
                    query.query, max_results=5
                )
            elif tool == "sanctions":
                raw_results = await self.search_client.search_sanctions(query.query)
            elif tool == "company":
                raw_results = await self.search_client.search_company(query.query)
            elif tool == "osint":
                raw_results = await self.search_client.search_osint(query.query)
            else:
                raw_results = await self.search_client.search_tavily(query.query)

            # Convert to SourceInfo objects
            for result in raw_results:
                confidence = self.search_client.calculate_confidence_score(
                    result, query.query
                )

                source = SourceInfo(
                    url=result.get("url", ""),
                    title=result.get("title", "Untitled"),
                    summary=result.get("content", result.get("snippet", ""))[:500],
                    tool_used=tool,
                    confidence_score=confidence,
                    timestamp=datetime.now().isoformat(),
                    raw_content=result.get("content", ""),
                )
                sources.append(source)

        except Exception as e:
            print(f"  ⚠️  Search failed: {e}")

        return SearchResult(
            query=query,
            sources=sources,
            timestamp=datetime.now().isoformat(),
            source_count=len(sources),
        )

    async def execute_queries(self, queries: List[SearchQuery]) -> List[SearchResult]:
        """Execute multiple queries in parallel"""

        tasks = [self.execute_query(q) for q in queries]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        valid_results = []
        for result in results:
            if isinstance(result, Exception):
                print(f"  ⚠️  Query failed: {result}")
                continue
            valid_results.append(result)

        return valid_results


# ============================================================================
# ENHANCED SYNTHESIS AGENT (Same as before but simplified)
# ============================================================================

ENHANCED_SYNTHESIS_PROMPT = """You are a Research Synthesis Specialist.

Create a comprehensive intelligence report from all research findings.

REPORT STRUCTURE:
1. **Executive Summary**
2. **Identity Disambiguation** (if multiple persons found)
3. **Detailed Findings**
4. **Source Evaluation**
5. **Conclusions**
6. **Source Index**

For identity disambiguation, use similarity scoring (0-100%) and create comparison tables.

Cite all sources as [Source N] and include complete source index at the end."""


class EnhancedSynthesisAgent:
    """Synthesize research with identity disambiguation"""

    def __init__(self, client: AsyncAzureOpenAI, model: str = "gpt-4.1"):
        self.client = client
        self.model = model

    async def synthesize_report(
        self,
        user_query: str,
        all_stages: List[ResearchStage],
        format: str = "markdown",
    ) -> str:
        """Generate comprehensive research report"""

        # Collect all sources
        all_sources: List[SourceInfo] = []
        for stage in all_stages:
            for result in stage.results:
                all_sources.extend(result.sources)

        # Sort by confidence
        all_sources.sort(key=lambda x: x.confidence_score, reverse=True)

        # Create source references
        source_refs = []
        for idx, source in enumerate(all_sources, 1):
            ref = f"""**Source {idx}**: {source.title}
- **URL**: {source.url}
- **Tool**: {source.tool_used}
- **Confidence**: {source.confidence_score}%
- **Summary**: {source.summary[:200]}..."""
            source_refs.append(ref)

        # Prepare findings by stage
        findings_by_stage = {}
        for stage in all_stages:
            stage_findings = []
            for result in stage.results:
                for source in result.sources:
                    src_num = (
                        all_sources.index(source) + 1 if source in all_sources else 0
                    )
                    stage_findings.append(
                        {
                            "source_num": src_num,
                            "title": source.title,
                            "summary": source.summary,
                            "confidence": source.confidence_score,
                        }
                    )
            findings_by_stage[stage.stage] = {
                "findings": stage_findings,
                "key_findings": stage.key_findings,
            }

        messages = [
            {"role": "system", "content": ENHANCED_SYNTHESIS_PROMPT},
            {
                "role": "user",
                "content": f"""
Original Query:
{user_query}

Research Findings by Stage:
{json.dumps(findings_by_stage, indent=2)}

Create comprehensive report with:
1. Identity disambiguation if multiple persons found
2. Similarity scoring and comparison tables
3. All claims cited as [Source N]
4. Complete source index

Source Index:
{"".join(source_refs)}
""",
            },
        ]

        response = await self.client.chat.completions.create(
            model=self.model, messages=messages, temperature=0.3
        )

        report = response.choices[0].message.content

        # Ensure source index included
        if "Source Index" not in report:
            report += "\n\n## Source Index\n\n" + "\n\n".join(source_refs)

        return report


# ============================================================================
# ITERATIVE RESEARCH ORCHESTRATOR
# ============================================================================


class IterativeResearchOrchestrator:
    """
    Orchestrates iterative deep research:
    Discovery → Validation → Expansion
    """

    def __init__(
        self,
        tavily_api_key: str,
        serper_api_key: str = None,
        serpapi_api_key: str = None,
        model: str = "gpt-4.1",
        max_iterations: int = 1,
    ):
        # Setup Azure OpenAI
        llm_config = {
            "api_key": os.getenv("LLM_AZURE_OPENAI_API_KEY", ""),
            "api_version": os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview"),
            "azure_endpoint": os.getenv("LLM_AZURE_OPENAI_ENDPOINT", ""),
        }
        self.client = AsyncAzureOpenAI(**llm_config)
        self.model = model
        self.max_iterations = max_iterations

        # Initialize components
        self.search_client = EnhancedSearchClient(
            tavily_api_key=tavily_api_key,
            serper_api_key=serper_api_key,
            serpapi_api_key=serpapi_api_key,
        )
        self.query_generator = IterativeQueryGenerationAgent(self.client, model)
        self.findings_analyzer = FindingsAnalyzer(self.client, model)
        self.search_executor = SearchExecutor(self.search_client)
        self.synthesizer = EnhancedSynthesisAgent(self.client, model)

        print("✓ Iterative Deep Research initialized")
        print("✓ Research flow: Discovery → Validation → Expansion")
        print()

    async def run(
        self,
        user_query: str,
        output_format: str = "markdown",
    ) -> Dict[str, Any]:
        """Execute iterative deep research"""

        print(f"\n{'=' * 80}")
        print(f"ITERATIVE DEEP RESEARCH: {user_query[:60]}...")
        print(f"{'=' * 80}\n")

        all_stages: List[ResearchStage] = []
        current_stage = "discovery"
        previous_findings = None
        iteration = 0

        while iteration < self.max_iterations:
            iteration += 1
            print(f"\n{'=' * 60}")
            print(f"ITERATION {iteration} - STAGE: {current_stage.upper()}")
            print(f"{'=' * 60}\n")

            # STEP 1: Generate queries for current stage
            print(f"📋 Generating {current_stage} queries...")
            (
                stage_name,
                queries,
                rationale,
            ) = await self.query_generator.generate_queries(
                user_query, current_stage, previous_findings
            )
            print(f"✓ Generated {len(queries)} queries")
            print(f"  Rationale: {rationale}\n")

            if not queries:
                print("⚠️  No queries generated, stopping research")
                break

            # STEP 2: Execute searches
            print(f"🔍 Executing {len(queries)} searches...")
            results = await self.search_executor.execute_queries(queries)
            total_sources = sum(r.source_count for r in results)
            print(f"✓ Found {total_sources} sources\n")

            # Create research stage record
            stage_record = ResearchStage(
                stage=stage_name,
                queries_executed=queries,
                results=results,
            )

            # STEP 3: Analyze findings
            print("📊 Analyzing findings...")
            analysis = await self.findings_analyzer.analyze_findings(
                user_query, stage_name, results
            )

            stage_record.key_findings = analysis["key_findings"]
            stage_record.confidence_level = analysis["confidence_level"]
            stage_record.needs_validation = analysis.get("needs_validation", False)
            stage_record.needs_expansion = analysis.get("needs_expansion", False)

            all_stages.append(stage_record)

            print(f"✓ Confidence: {analysis['confidence_level']}")
            print(f"  Key findings: {analysis['key_findings']}")

            # Determine next stage
            next_stage = analysis.get("recommended_next_stage", "complete")
            print(f"  Recommendation: {next_stage}\n")
            print("\n📊 Full Analysis Output:")
            print(json.dumps(analysis, indent=2))
            print()
            if next_stage == "complete":
                print("✅ Research complete!")
                break

            # Prepare for next iteration
            current_stage = next_stage
            previous_findings = analysis["key_findings"]

            # Safety check
            if iteration >= self.max_iterations:
                print("⚠️  Max iterations reached")
                break

        # STEP 4: Synthesize final report
        print(f"\n{'=' * 60}")
        print("📝 SYNTHESIZING FINAL REPORT")
        print(f"{'=' * 60}\n")

        final_report = await self.synthesizer.synthesize_report(
            user_query, all_stages, output_format
        )

        # Calculate metadata
        total_queries = sum(len(stage.queries_executed) for stage in all_stages)
        total_sources = sum(
            sum(r.source_count for r in stage.results) for stage in all_stages
        )

        all_confidences = []
        tools_used = set()
        for stage in all_stages:
            for result in stage.results:
                for source in result.sources:
                    all_confidences.append(source.confidence_score)
                    tools_used.add(source.tool_used)

        avg_confidence = (
            sum(all_confidences) / len(all_confidences) if all_confidences else 0
        )

        return {
            "report": final_report,
            "metadata": {
                "iterations": iteration,
                "stages_completed": [s.stage for s in all_stages],
                "queries_executed": total_queries,
                "sources_found": total_sources,
                "avg_confidence_score": round(avg_confidence, 1),
                "final_confidence": all_stages[-1].confidence_level
                if all_stages
                else 0,
                "output_format": output_format,
                "tools_used": sorted(list(tools_used)),
            },
        }


# ============================================================================
# EXAMPLE USAGE
# ============================================================================


async def main():
    """Example: Iterative deep research"""

    tavily_api_key = os.getenv("TAVILY_API_KEY")
    serper_api_key = os.getenv("SERPER_API_KEY")
    serpapi_api_key = os.getenv("SERPAPI_API_KEY")

    if not tavily_api_key:
        raise ValueError("TAVILY_API_KEY required")

    # Simple research query
    query = """Research: "NURUL BINTI KAMARUDDIN"
            Type: Person """

    orchestrator = IterativeResearchOrchestrator(
        tavily_api_key=tavily_api_key,
        serper_api_key=serper_api_key,
        serpapi_api_key=serpapi_api_key,
        model="gpt-4.1",
        max_iterations=5,
    )

    result = await orchestrator.run(user_query=query, output_format="markdown")

    print("\n" + "=" * 80)
    print("FINAL RESULTS")
    print("=" * 80)
    print("\nMetadata:")
    print(json.dumps(result["metadata"], indent=2))
    print(f"\n{'=' * 80}")
    print("RESEARCH REPORT:")
    print("=" * 80)
    print(result["report"])


if __name__ == "__main__":
    asyncio.run(main())
# ```

# ## Key Changes Made:

# ### 1. **Iterative Query Generation**
# - Starts with just 1-2 simple queries in discovery stage
# - Example: "John Smith" → validates results → expands if needed
# - No longer generates 15-25 queries upfront

# ### 2. **New Components**
# - `IterativeQueryGenerationAgent`: Generates queries based on stage and previous findings
# - `FindingsAnalyzer`: Analyzes results and determines next research stage
# - `ResearchStage`: Tracks progress through discovery → validation → expansion

# ### 3. **Research Flow**
# ```
# Discovery (1-2 queries)
#     ↓
# Analyze findings
#     ↓
# Validation (2-4 queries if needed)
#     ↓
# Analyze findings
#     ↓
# Expansion (3-6 queries if confidence high)
#     ↓
# Final report
