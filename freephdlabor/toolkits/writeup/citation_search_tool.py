"""
CitationSearchTool - Search and format academic citations for LaTeX papers.

This tool provides comprehensive academic search capabilities including:
- arXiv paper search and metadata extraction
- Semantic Scholar integration for broader academic coverage
- BibTeX citation generation for LaTeX
- Citation formatting and validation
- Related work discovery and recommendation

Combines functionality from fetch_arxiv_papers and web search for academic sources.
"""

import json
import os
import re
import time
import unicodedata
import requests
import xml.etree.ElementTree as ET
from typing import List, Dict, Any, Optional
from smolagents import Tool


class CitationSearchTool(Tool):
    name = "citation_search_tool"
    description = """
    Search for academic papers and generate properly formatted citations for LaTeX papers.
    
    This tool is essential for:
    - Finding relevant papers for your literature review
    - Generating BibTeX entries for LaTeX documents
    - Discovering related work in your research area
    - Validating and formatting academic citations
    - Building comprehensive bibliographies
    
    Use this tool when:
    - You need to cite papers in your LaTeX writeup
    - You want to find related work on a specific topic
    - You need properly formatted BibTeX entries
    - You're building a literature review section
    - You want to discover recent papers in your field
    
    The tool searches both arXiv and Semantic Scholar to provide comprehensive coverage
    of academic literature, with focus on computer science and machine learning papers.
    
    Input: Search query or paper title/author
    Output: Structured citations with BibTeX entries and metadata
    """
    
    inputs = {
        "search_query": {
            "type": "string", 
            "description": "Search query for papers (keywords, title, author, or topic)"
        },
        "max_results": {
            "type": "integer",
            "description": "Maximum number of papers to return (default: 10)",
            "nullable": True
        },
        "search_source": {
            "type": "string",
            "description": "Search database (default: 'both'):\n" +
                          "• 'arxiv': Search only arXiv preprints (faster, ML/CS focused, may miss published papers)\n" +
                          "• 'semantic_scholar': Search only Semantic Scholar (broader coverage, includes journals/conferences)\n" +
                          "• 'both': Search both databases for comprehensive results (recommended for literature reviews)",
            "nullable": True
        },
        "bib_file": {
            "type": "string",
            "description": "Optional .bib file in the workspace, e.g. 'paper_workspace/references.bib'. The entries "
                           "found are appended to it (entries whose key is already there are skipped) and the "
                           "result is a short report instead of the full records. Use this to build the "
                           "bibliography: no JSON parsing or file writing is needed afterwards.",
            "nullable": True
        }
    }
    
    outputs = {
        "citations": {
            "type": "string",
            "description": "Structured citations with BibTeX entries and metadata"
        }
    }
    
    output_type = "string"

    def __init__(self, working_dir: Optional[str] = None):
        """Initialize CitationSearchTool. `working_dir`: the workspace that relative `bib_file` paths belong to."""
        super().__init__()
        self.working_dir = os.path.abspath(working_dir) if working_dir else None
        self.arxiv_base_url = "http://export.arxiv.org/api/query?"
        self.semantic_scholar_base_url = "https://api.semanticscholar.org/graph/v1/paper/search"
        
    def _append_to_bib(self, bib_file: str, bibtex_entries: List[str]) -> Dict[str, Any]:
        """Append entries to a .bib file inside the workspace, skipping keys it already holds."""
        base = self.working_dir or os.getcwd()
        path = os.path.abspath(bib_file if os.path.isabs(bib_file) else os.path.join(base, bib_file))
        if os.path.commonpath([path, os.path.abspath(base)]) != os.path.abspath(base):
            raise ValueError(f"bib_file must be inside the workspace: {bib_file}")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        existing = ""
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                existing = fh.read()
        def title_of(text: str) -> str:
            match = re.search(r"title\s*=\s*\{(.*?)\}\s*,?\s*$", text, re.M)
            return re.sub(r"[^a-z0-9]", "", match.group(1).lower()) if match else ""

        known = set(re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", existing))
        titles = {title_of(block) for block in re.split(r"(?m)^(?=@)", existing) if block.strip()}
        added = []
        with open(path, "a", encoding="utf-8") as fh:
            if existing and not existing.endswith("\n"):
                fh.write("\n")
            for entry in bibtex_entries:
                key = self._extract_citation_key(entry)
                if not key or title_of(entry) in titles:  # the same paper is already there
                    continue
                new_key = key
                for suffix in "bcdefghij":  # another paper by the same author and year: liu2025, liu2025b, ...
                    if new_key not in known:
                        break
                    new_key = key + suffix
                if new_key in known:
                    continue
                fh.write(entry.strip().replace("{" + key + ",", "{" + new_key + ",", 1) + "\n\n")
                known.add(new_key)
                titles.add(title_of(entry))
                added.append(new_key)
        return {"bib_file": bib_file, "added_keys": added, "total_entries_in_file": len(known)}

    def forward(self, search_query: str, max_results: int = 10, search_source: str = "both",
                bib_file: Optional[str] = None) -> str:
        """
        Search for academic papers and generate citations.
        
        Args:
            search_query: Search query for papers
            max_results: Maximum number of papers to return
            search_source: Source to search ('arxiv', 'semantic_scholar', or 'both')
            
        Returns:
            JSON string containing structured citations
        """
        try:
            citations = []
            self._failures = []          # sources that could not be asked, with the reason (see _source_failed)
            half = max(1, max_results // 2)

            arxiv_results, ss_results = [], []
            if search_source in ["arxiv", "both"]:
                # Ask arXiv for the full number: when Semantic Scholar is rate-limited (every search of the
                # fifteenth run) its half of the answer would otherwise stay empty.
                arxiv_results = self._search_arxiv(search_query, max_results)
            if search_source in ["semantic_scholar", "both"]:
                ss_results = self._search_semantic_scholar(search_query, half if search_source == "both" else max_results)
            if search_source == "both":
                arxiv_results = arxiv_results[:max(half, max_results - len(ss_results))]
            citations.extend(arxiv_results)
            citations.extend(ss_results)

            # Remove duplicates based on title similarity
            citations = self._deduplicate_citations(citations)
            
            # Limit to max_results
            citations = citations[:max_results]
            
            # Generate BibTeX entries
            bibtex_entries = []
            for citation in citations:
                bibtex = self._generate_bibtex(citation)
                if bibtex:
                    bibtex_entries.append(bibtex)
            
            if bib_file:
                saved = self._append_to_bib(bib_file, bibtex_entries)
                if saved["added_keys"]:
                    note = "Entries were written to the file; cite them with \\cite{key}."
                elif self._failures and not citations:
                    # "found: 0" after a timeout was read as "no such papers": the main topic of the fifteenth
                    # run's paper ("label smoothing") ended up without a single entry.
                    note = ("THE SEARCH DID NOT RUN (" + "; ".join(self._failures) + "). This says nothing about "
                            "whether papers exist. Call this tool ONCE more with the same search_query. If it "
                            "fails again, go on, and say in your final answer that this topic has no entry. "
                            "Do not invent entries.")
                else:
                    note = ("Nothing new was added: the search returned no papers (or only ones already in the "
                            "file). Try a shorter or different query; do not invent entries.")
                return json.dumps({
                    "search_query": search_query,
                    "found": len(citations),
                    **saved,
                    "titles": [c.get("title") for c in citations],
                    **({"search_failed": not citations, "sources_not_reached": list(self._failures)}
                       if self._failures else {}),
                    "note": note,
                }, indent=2)

            result = {
                "search_query": search_query,
                "search_source": search_source,
                "total_results": len(citations),
                "citations": citations,
                "bibtex_entries": bibtex_entries,
                **({"search_failed": not citations, "sources_not_reached": list(self._failures)}
                   if self._failures else {}),
                "usage_instructions": {
                    "latex_integration": "Copy BibTeX entries to your .bib file and use \\cite{key} in LaTeX",
                    "citation_keys": [self._extract_citation_key(bibtex) for bibtex in bibtex_entries if bibtex]
                }
            }
            
            return json.dumps(result, indent=2)
            
        except Exception as e:
            error_result = {
                "error": f"Citation search failed: {str(e)}",
                "search_query": search_query,
                "citations": [],
                "bibtex_entries": []
            }
            return json.dumps(error_result, indent=2)
    
    _STOP_WORDS = {"a", "an", "and", "the", "of", "in", "on", "for", "to", "with", "by", "or", "is", "are", "at"}

    @classmethod
    def _arxiv_query(cls, query: str) -> str:
        """arXiv search expression: every word of the query must occur.

        The query used to be sent as `all:label smoothing`, newest first. arXiv reads that as "label OR
        smoothing", so the answer was the latest submissions of the day: in a trial 5 of 7 bibliography entries
        were unrelated papers (video models, text embeddings) for the topics "CIFAR-10" and "model performance".
        """
        words = [w for w in re.findall(r"[\w][\w\-\.]*", query) if w.lower() not in cls._STOP_WORDS]
        # No quotes: arXiv answered all:"CIFAR-10" with nothing and all:CIFAR-10 with the CIFAR-10 papers.
        return " AND ".join(f"all:{w.rstrip('.')}" for w in words[:8])

    ARXIV_ATTEMPTS = 2          # a read timeout is usually gone on the second request
    ARXIV_RETRY_WAIT = 5        # seconds

    def _source_failed(self, source: str, reason: Any) -> None:
        """Remember that a source could not be asked, so the result can say so instead of "found: 0"."""
        short = " ".join(str(reason).split())[:160]
        print(f"Warning: {source} search failed: {short}")
        if not hasattr(self, "_failures"):
            self._failures = []
        self._failures.append(f"{source}: {short}")

    def _search_arxiv(self, query: str, max_results: int) -> List[Dict[str, Any]]:
        """Search arXiv for papers, most relevant first. A failed request is tried once more."""
        expression = self._arxiv_query(query)
        if not expression:
            return []
        url = self.arxiv_base_url + requests.compat.urlencode({
            "search_query": expression, "start": 0, "max_results": max_results,
            "sortBy": "relevance", "sortOrder": "descending",
        })
        headers = {"User-Agent": "Academic-Citation-Tool/1.0 (research-tool)"}
        last_error: Any = None
        for attempt in range(self.ARXIV_ATTEMPTS):
            try:
                # Small delay to be respectful to the arXiv API; longer before the second attempt
                time.sleep(1 if attempt == 0 else self.ARXIV_RETRY_WAIT)
                response = requests.get(url, headers=headers, timeout=30)
                response.raise_for_status()
                return self._parse_arxiv_response(response.text)
            except Exception as e:  # noqa: BLE001 - timeout, connection error, HTTP error
                last_error = e
                if attempt + 1 < self.ARXIV_ATTEMPTS:
                    print(f"Warning: arXiv search failed ({type(e).__name__}), trying once more...")
        self._source_failed("arXiv", last_error)
        return []
    
    def _search_semantic_scholar(self, query: str, max_results: int) -> List[Dict[str, Any]]:
        """Search Semantic Scholar for papers with rate limiting."""
        try:
            # Add delay to respect rate limits (Semantic Scholar allows ~100 requests/5 minutes)
            time.sleep(2)  # 2 second delay between requests
            
            params = {
                "query": query,
                "limit": max_results,
                "fields": "title,authors,year,abstract,citationCount,venue,externalIds,url"
            }
            
            headers = {
                "User-Agent": "Academic-Citation-Tool/1.0 (research-tool; contact@example.com)"
            }
            
            response = requests.get(
                self.semantic_scholar_base_url, 
                params=params, 
                headers=headers,
                timeout=30
            )
            
            if response.status_code == 429:
                print("Warning: Semantic Scholar rate limit hit, waiting and retrying...")
                time.sleep(10)  # Wait 10 seconds before retry
                response = requests.get(
                    self.semantic_scholar_base_url, 
                    params=params, 
                    headers=headers,
                    timeout=30
                )
            
            response.raise_for_status()
            data = response.json()
            
            return self._parse_semantic_scholar_response(data)
            
        except requests.exceptions.HTTPError as e:
            if e.response is not None and e.response.status_code == 429:
                self._source_failed("Semantic Scholar", "rate limit exceeded")
            else:
                self._source_failed("Semantic Scholar", f"HTTP error: {e}")
            return []
        except Exception as e:
            self._source_failed("Semantic Scholar", e)
            return []
    
    def _parse_arxiv_response(self, response_text: str) -> List[Dict[str, Any]]:
        """Parse arXiv API response XML."""
        try:
            root = ET.fromstring(response_text)
            papers = []
            
            for entry in root.findall("{http://www.w3.org/2005/Atom}entry"):
                paper = {
                    "source": "arxiv",
                    "title": "",
                    "authors": [],
                    "year": "",
                    "abstract": "",
                    "url": "",
                    "arxiv_id": "",
                    "citation_count": 0,
                    "venue": "arXiv preprint"
                }
                
                # Title
                title_elem = entry.find("{http://www.w3.org/2005/Atom}title")
                if title_elem is not None:
                    paper["title"] = title_elem.text.strip()
                
                # Authors
                for author in entry.findall("{http://www.w3.org/2005/Atom}author"):
                    name_elem = author.find("{http://www.w3.org/2005/Atom}name")
                    if name_elem is not None:
                        paper["authors"].append(name_elem.text.strip())
                
                # Published date
                published_elem = entry.find("{http://www.w3.org/2005/Atom}published")
                if published_elem is not None:
                    paper["year"] = published_elem.text[:4]
                
                # Abstract
                summary_elem = entry.find("{http://www.w3.org/2005/Atom}summary")
                if summary_elem is not None:
                    paper["abstract"] = summary_elem.text.strip()
                
                # URL and arXiv ID
                id_elem = entry.find("{http://www.w3.org/2005/Atom}id")
                if id_elem is not None:
                    paper["url"] = id_elem.text
                    paper["arxiv_id"] = id_elem.text.split("/")[-1]
                
                if paper["title"]:
                    papers.append(paper)
            
            return papers
            
        except Exception as e:
            print(f"Warning: Failed to parse arXiv response: {e}")
            return []
    
    def _parse_semantic_scholar_response(self, data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Parse Semantic Scholar API response."""
        try:
            papers = []
            
            for item in data.get("data", []):
                paper = {
                    "source": "semantic_scholar",
                    "title": item.get("title", ""),
                    "authors": [author.get("name", "") for author in item.get("authors", [])],
                    "year": str(item.get("year", "")),
                    "abstract": item.get("abstract", ""),
                    "url": item.get("url", ""),
                    "arxiv_id": "",
                    "citation_count": item.get("citationCount", 0),
                    "venue": item.get("venue", "")
                }
                
                # Extract arXiv ID if present
                external_ids = item.get("externalIds", {})
                if external_ids and "ArXiv" in external_ids:
                    paper["arxiv_id"] = external_ids["ArXiv"]
                
                if paper["title"]:
                    papers.append(paper)
            
            return papers
            
        except Exception as e:
            print(f"Warning: Failed to parse Semantic Scholar response: {e}")
            return []
    
    def _deduplicate_citations(self, citations: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Remove duplicate citations based on title similarity."""
        if not citations:
            return citations
        
        unique_citations = []
        seen_titles = set()
        
        for citation in citations:
            title = citation.get("title", "").lower().strip()
            # Simple deduplication - normalize title and check if similar exists
            normalized_title = re.sub(r'[^\w\s]', '', title).replace(' ', '')
            
            if normalized_title not in seen_titles and len(normalized_title) > 10:
                seen_titles.add(normalized_title)
                unique_citations.append(citation)
        
        return unique_citations
    
    def _generate_bibtex(self, citation: Dict[str, Any]) -> Optional[str]:
        """Generate BibTeX entry for a citation."""
        try:
            title = citation.get("title", "").strip()
            if not title:
                return None
            
            # Generate citation key
            first_author = citation.get("authors", ["Unknown"])[0] if citation.get("authors") else "Unknown"
            first_author_last = first_author.split()[-1] if " " in first_author else first_author
            year = citation.get("year", "")
            
            # Clean author name for key. Keys are ASCII: BibTeX and \cite{müller2019} do not survive pdflatex.
            folded = unicodedata.normalize("NFKD", first_author_last).encode("ascii", "ignore").decode("ascii")
            clean_author = re.sub(r'[^a-z0-9]', '', folded.lower()) or "anon"
            citation_key = f"{clean_author}{year}"
            
            # Choose entry type
            if citation.get("arxiv_id"):
                entry_type = "misc"
                note_field = f"arXiv preprint arXiv:{citation['arxiv_id']}"
            elif citation.get("venue") and "conference" in citation.get("venue", "").lower():
                entry_type = "inproceedings"
                note_field = ""
            elif citation.get("venue") and "journal" in citation.get("venue", "").lower():
                entry_type = "article"
                note_field = ""
            else:
                entry_type = "misc"
                note_field = ""
            
            # Format authors
            authors = citation.get("authors", [])
            if authors:
                author_str = " and ".join(authors)
            else:
                author_str = "Unknown"
            
            # Titles and names are plain text where they come from ("Learning with 1% of the labels",
            # "Vision & Language"). In LaTeX "%" starts a comment and "&" is an error: BibTeX copies the title
            # into the .bbl file, and pdflatex stops there. They are escaped when the entry is written.
            from ...paper_workspace import bib_value
            venue = bib_value(citation.get("venue") or "")

            # Build BibTeX entry
            bibtex_lines = [f"@{entry_type}{{{citation_key},"]
            bibtex_lines.append(f'  title = {{{bib_value(title)}}},')
            bibtex_lines.append(f'  author = {{{bib_value(author_str)}}},')
            
            if year:
                bibtex_lines.append(f'  year = {{{year}}},')
            
            if citation.get("venue"):
                if entry_type == "inproceedings":
                    bibtex_lines.append(f'  booktitle = {{{venue}}},')
                elif entry_type == "article":
                    bibtex_lines.append(f'  journal = {{{venue}}},')
            
            if note_field:
                bibtex_lines.append(f'  note = {{{note_field}}},')
            
            if citation.get("url"):
                bibtex_lines.append(f'  url = {{{citation["url"]}}},')
            
            bibtex_lines.append("}")
            
            return "\n".join(bibtex_lines)
            
        except Exception as e:
            print(f"Warning: Failed to generate BibTeX for citation: {e}")
            return None
    
    def _extract_citation_key(self, bibtex: str) -> Optional[str]:
        """Extract citation key from BibTeX entry."""
        try:
            match = re.search(r'@\w+\{([^,]+),', bibtex)
            return match.group(1) if match else None
        except:
            return None