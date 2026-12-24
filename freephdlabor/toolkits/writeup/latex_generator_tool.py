"""
LaTeXGeneratorTool - Generate academic LaTeX content from structured inputs.

This tool is the core content generation engine of the WriteupAgent.
It receives clean, structured inputs from the WriteupAgent and generates
publication-quality LaTeX sections, writing them directly to files.

Key changes:
- Tool now writes LaTeX content directly to files
- Returns file path and status instead of JSON with content
- Eliminates JSON parsing issues in WriteupAgent

The WriteupAgent is responsible for:
- Reading experiment results and data
- Running supporting tools (citations, figures, etc.)
- Structuring inputs for this tool
- Orchestrating file generation

This tool focuses on high-quality academic writing generation and file management.
"""

import json
import os
import re
from typing import Dict, Any, List, Optional
from smolagents import Tool

from ...paper_workspace import (clean_citations, direction_contradictions, drop_repeated_sentences, facts_text,
                                figure_block, number_sources, paper_facts, paper_figures, strip_figures,
                                unsupported_numbers)

SECTION_ALIASES = {
    "methodology": "methods", "method": "methods", "approach": "methods", "experimental_setup": "methods",
    "experiments": "results", "experimental_results": "results", "conclusions": "conclusion",
    "main": "main_document", "final_paper": "main_document",
}
from ..model_utils import chat_message

# No need to import LLM functions - model is passed to constructor


class LaTeXGeneratorTool(Tool):
    name = "latex_generator_tool"
    description = """
    Generate high-quality LaTeX content for academic papers and writes files directly to workspace.
    
    This is the core content generation engine that transforms structured research data
    into publication-ready LaTeX sections. This tool writes LaTeX content directly to files,
    eliminating JSON parsing issues by handling all file operations internally.
    
    Key capabilities:
    - Generate paper sections: Abstract, Introduction, Methods, Results, Discussion
    - Transform experimental data into clear scientific narrative
    - Integrate citations and figure references seamlessly
    - Follow academic writing conventions and journal standards
    - Writes files directly to workspace (e.g., abstract.tex, introduction.tex)
    
    Output behavior:
    - Individual sections: Writes content directly to {section_type}.tex in paper_workspace/ subdirectory
    - Main document: Writes final_paper.tex with \\input{} commands to include individual sections
    - Returns JSON with file path and generation status (no content parsing needed)

    ICML template structure (used by default if icml2024.sty exists):
    ```latex
    \\documentclass{article}
    \\usepackage{icml2024}
    \\usepackage{graphicx}
    \\usepackage{amsmath}

    \\icmltitlerunning{Short Title}
    \\begin{document}
    \\twocolumn[
    \\icmltitle{Full Paper Title}
    \\begin{icmlauthorlist}
    \\icmlauthor{AI Scientist}{institution}
    \\end{icmlauthorlist}
    \\icmlaffiliation{institution}{Institution Name}
    \\icmlcorrespondingauthor{AI Scientist}{email@example.com}
    \\icmlkeywords{keywords, separated, by, commas}
    \\vskip 0.3in
    ]
    \\input{abstract}
    \\input{introduction}
    ...
    \\bibliography{references}
    \\bibliographystyle{icml2024}
    \\end{document}
    ```

    The tool reads the experiment itself (paper_workspace/experiment_data): the script's printed results, the
    script, the figures and the citation keys in references.bib. The result of each call reports what was
    checked: figures included, citation keys removed because they are not in references.bib, and numbers in
    the text that do not appear in the experiment's output ("numbers_not_in_experiment_output").
    """
    
    inputs = {
        "section_type": {
            "type": "string",
            "description": "LaTeX section type to generate:\n" +
                          "• 'abstract': Concise summary of research problem, approach, and key findings\n" +
                          "• 'introduction': Problem motivation, background, and contributions\n" +
                          "• 'methods': Technical approach, experimental setup, and implementation details\n" +
                          "• 'results': Experimental findings, data analysis, and quantitative results\n" +
                          "• 'discussion': Interpretation of results, implications, and limitations\n" +
                          "• 'conclusion': Summary of contributions and future work\n" +
                          "• 'main_document': Complete LaTeX document with \\input{} commands for all sections"
        },
        "content_description": {
            "type": "string",
            "description": "What this section should say: the argument, the emphasis, anything the reader must "
                           "be told. You do NOT need to copy results into it: the tool reads the experiment's "
                           "own output (the printed table of results, the script, the figures in "
                           "paper_workspace/experiment_data/figures, the keys in references.bib) and writes the "
                           "section from that material. For 'main_document' it may contain: Title: 'the title'."
        },
        "output_dir": {
            "type": "string",
            "description": "Output directory for the generated .tex file (default: 'paper_workspace')",
            "nullable": True
        },
        "writing_style": {
            "type": "string",
            "description": "Academic writing style (default: 'technical'):\n" +
                          "• 'concise': Brief, dense writing for space-constrained venues (workshop papers, letters)\n" +
                          "• 'detailed': Comprehensive explanations with thorough background (journal papers)\n" +
                          "• 'technical': Standard academic style with precise technical language (conference papers)\n" +
                          "• 'accessible': Clear explanations suitable for broader scientific audience",
            "nullable": True
        },
        "target_venue": {
            "type": "string", 
            "description": "Target publication venue (e.g., 'NeurIPS', 'ICML', 'Nature', 'Science') to match style conventions",
            "nullable": True
        }
    }
    
    output_type = "string"

    def __init__(self, model=None, working_dir=None):
        """
        Initialize LaTeXGeneratorTool.
        
        Args:
            model: The LLM model instance to use for generation
            working_dir: Base working directory for file operations
        """
        super().__init__()
        from ..model_utils import get_raw_model
        self.model = get_raw_model(model)
        # Convert to absolute path to prevent nested directory issues
        self.working_dir = os.path.abspath(working_dir or os.getcwd())
        # Load available citations from references.bib
        self.available_citations = self._load_citations()
    
    def _safe_path(self, path: str) -> str:
        """Convert path to absolute workspace path with clear error messages for agents."""
        if not self.working_dir:
            return path
            
        abs_working_dir = os.path.abspath(self.working_dir)
        
        # Check if input path is absolute or relative
        if os.path.isabs(path):
            # Absolute path handling
            abs_path = os.path.abspath(path)
            
            # Check if within workspace
            if abs_path.startswith(abs_working_dir):
                return abs_path
            else:
                # Provide actionable error for agent
                raise PermissionError(
                    f"Access denied: The absolute path '{path}' is outside the workspace. "
                    f"Please use a relative path or an absolute path within '{abs_working_dir}'. "
                    f"Example: Use 'paper_workspace/output.tex' instead of the full path."
                )
        else:
            # Relative path - join with workspace and create directories if needed
            abs_path = os.path.abspath(os.path.join(abs_working_dir, path))
            
            # Create parent directory if it doesn't exist (LaTeXGenerator creates files)
            parent_dir = os.path.dirname(abs_path)
            if not os.path.exists(parent_dir):
                os.makedirs(parent_dir, exist_ok=True)
            
            return abs_path
    
    def forward(self, section_type: str, content_description: str, output_dir: str = "paper_workspace", 
                writing_style: str = "technical", target_venue: str = None) -> str:
        """
        Generate LaTeX content for academic papers and write to file.
        
        Args:
            section_type: Type of section to generate
            content_description: Natural language description of research content
            output_dir: Directory to write the output file (relative to working_dir)
            writing_style: Academic writing style preference  
            target_venue: Target publication venue for style matching
            
        Returns:
            JSON string with file path and generation status
        """
        try:
            # Use content description directly
            content_info = content_description.strip()
            # final_paper.tex includes methods.tex; a section saved as "methodology.tex" would be left out
            section_type = section_type.strip().lower().replace(" ", "_")
            section_type = SECTION_ALIASES.get(section_type, section_type)
            # references.bib is written during the run; reading it once in __init__ (program start) showed the
            # model "No citations available" and it cited keys from memory, every one of them undefined.
            self.available_citations = self._load_citations()
            facts = paper_facts(self.working_dir)
            checks = {}
            
            # Check if model is available
            if not self.model:
                return json.dumps({
                    "status": "error",
                    "error": "No LLM model provided to LaTeXGeneratorTool",
                    "file_path": None
                })
            
            # Determine output file path
            output_dir_path = os.path.join(self.working_dir, output_dir)
            os.makedirs(output_dir_path, exist_ok=True)
            
            if section_type == "main_document":
                filename = "final_paper.tex"
            else:
                filename = f"{section_type}.tex"
            
            file_path = os.path.join(output_dir_path, filename)
            
            # Generate section-specific content
            if section_type == "main_document":
                latex_content = self._generate_main_document(
                    self.model, content_info, writing_style, target_venue, default_title=(facts or {}).get("title"))
            else:
                latex_content, checks = self._generate_section(
                    self.model, section_type, content_info, writing_style, target_venue, facts)
            
            # Write to file
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(latex_content)
            
            # Return success status with file path
            result = {
                "status": "success",
                "section_type": section_type,
                "file_path": os.path.relpath(file_path, self.working_dir),
                "absolute_path": file_path,
                "writing_style": writing_style,
                "target_venue": target_venue,
                "content_length": len(latex_content),
                "message": f"LaTeX content successfully written to {filename}"
            }
            result.update(checks)
            if section_type != "main_document" and facts is None:
                result["warning"] = (
                    "No experiment results were found in paper_workspace/experiment_data, so this section was "
                    "written from content_description alone and contains no checked numbers."
                )
            
            return json.dumps(result, indent=2)
            
        except Exception as e:
            error_result = {
                "status": "error",
                "error": f"LaTeX generation failed: {str(e)}",
                "section_type": section_type,
                "file_path": None
            }
            return json.dumps(error_result, indent=2)
    
    def _generate_section(self, model, section_type: str, content_description: str,
                          writing_style: str, target_venue: Optional[str], facts: Optional[dict] = None) -> tuple:
        """Write one section from the experiment's material; returns (latex, checks)."""
        system_prompt = self._get_system_prompt(section_type, writing_style, target_venue)
        user_prompt = self._build_section_prompt(section_type, content_description, facts)
        # content_description is not a source: a number the agent typed there is checked like any other
        sources = number_sources(facts) if facts else []

        def write(extra: str = "") -> str:
            messages = [chat_message("user", f"{system_prompt}\n\n{user_prompt}{extra}")]
            return self._clean_latex_output(model.generate(messages).content)

        text = write()
        unsupported = unsupported_numbers(text, sources) if facts else []
        contradicted = direction_contradictions(text)
        if unsupported or contradicted:
            # One more attempt, with the problems named. A second failure is reported, not hidden.
            reasons = ""
            if unsupported:
                reasons += (
                    " It contained numbers that are not in the material above: " + ", ".join(unsupported[:20])
                    + ". Copy every number from the material; do not compute, round differently, estimate or "
                    "remember numbers. A sentence without a number is better than a number that the experiment "
                    "did not produce."
                )
            if contradicted:
                reasons += (
                    " It stated a direction that its own numbers contradict: " + "; ".join(contradicted[:5])
                    + ". Compare the two numbers before you write 'decreases' or 'increases'. If the runs do not "
                    "all move the same way, say that the result is mixed."
                )
            text = write("\n\nYOUR PREVIOUS VERSION WAS REJECTED." + reasons + " Write the section again.")
            unsupported = unsupported_numbers(text, sources) if facts else []
            contradicted = direction_contradictions(text)
        return self._finish_section(section_type, text, facts, unsupported, contradicted)

    def _finish_section(self, section_type: str, text: str, facts: Optional[dict], unsupported: list,
                        contradicted: Optional[list] = None) -> tuple:
        """What code guarantees about a section, whatever the model wrote."""
        checks = {}
        # a section is a fragment of final_paper.tex, not a document
        text = re.sub(r"(?m)^\\(documentclass|usepackage|bibliographystyle|bibliography|maketitle|title|author|date)"
                      r"(\[[^\]]*\])?(\{[^}]*\})?\s*$\n?", "", text)
        text = re.sub(r"\\(begin|end)\{document\}\s*", "", text)
        if section_type == "abstract":
            if "\\begin{abstract}" not in text:
                text = "\\begin{abstract}\n" + re.sub(r"\\section\*?\{[^}]*\}\s*", "", text).strip() + "\n\\end{abstract}"
        else:
            if not re.search(r"\\section\*?\{", text):
                text = f"\\section{{{section_type.capitalize()}}}\n" + text
            if f"\\label{{sec:{section_type}}}" not in text:
                text = re.sub(r"(\\section\*?\{[^}]*\})", lambda m: m.group(1) + f"\\label{{sec:{section_type}}}",
                              text, count=1)
        text, repeated = drop_repeated_sentences(text)
        if repeated:
            checks["repeated_sentences_removed"] = repeated
        # citations: only keys that are in references.bib
        text, removed = clean_citations(text, self.available_citations.keys())
        text = re.sub(r"[ ~]*\[(?:CITE|cite)\s*:[^\]]*\]", "", text)
        if removed:
            checks["citation_keys_removed_not_in_references_bib"] = sorted(set(removed))
        # figures: placed by code, in the results section, each once and with a label known beforehand. A figure
        # the model wrote has its own label and caption and may show a file that does not exist; it is removed.
        if facts is not None:
            text, written_by_model = strip_figures(text)
            if written_by_model:
                checks["figures_written_by_the_model_removed"] = written_by_model
            if section_type == "results":
                figures = paper_figures(facts)
                if figures:
                    text = text.rstrip() + "\n\n" + "\n\n".join(figure_block(f) for f in figures) + "\n"
                    checks["figures_added_by_code"] = [f["path"] for f in figures]
                    checks["figures_included"] = [f["path"] for f in figures]
                    checks["figure_labels"] = [f["label"] for f in figures]
        if contradicted:
            checks["direction_claims_contradicted_by_their_own_numbers"] = contradicted
            checks["action_required_for_directions"] = (
                "These sentences say 'decreases' or 'increases' and give numbers that go the other way. Open the "
                "file and correct the wording with replace_text; if the runs disagree, say the result is mixed."
            )
        if unsupported:
            checks["numbers_not_in_experiment_output"] = unsupported
            checks["action_required"] = (
                "These numbers are in the text and not in the experiment's output. Open the file, compare with "
                "paper_workspace/structure_analysis.txt and correct or remove them with replace_text."
            )
        return text, checks

    def _generate_main_document(self, model, content_description: str,
                                writing_style: str, target_venue: Optional[str],
                                default_title: Optional[str] = None) -> str:
        """Generate a main document skeleton with \\input{} commands to include individual sections."""
        
        # Extract title from content_description if provided
        paper_title = None
        import re
        title_match = re.search(r"[Tt]itle\s+(?:of\s+the\s+paper\s+)?is\s+['\"]([^'\"]+)['\"]|[Tt]itle:\s*['\"]([^'\"]+)['\"]|[Pp]aper\s+[Tt]itle:\s*['\"]([^'\"]+)['\"]", content_description)
        if title_match:
            paper_title = title_match.group(1) or title_match.group(2) or title_match.group(3)
        if not paper_title and default_title:
            # Thirteenth run: no title in the description, so the paper was called "Research Paper Title".
            paper_title = re.sub(r"([#$%&_])", r"\\\1", default_title)
        
        # Generate document preamble
        preamble = self._generate_document_preamble(target_venue, paper_title)
        
        # Define standard academic paper sections
        sections = ["abstract", "introduction", "methods", "results", "discussion", "conclusion"]
        # \input of a file that does not exist stops the compilation: include the sections that were written
        folder = os.path.join(self.working_dir, "paper_workspace")
        written = [name for name in sections if os.path.isfile(os.path.join(folder, name + ".tex"))]
        sections = written or sections
        
        # Build the main document with \input{} commands
        main_content = [preamble]
        main_content.append("")  # Empty line after preamble
        
        # Add input commands for each section (flat structure within paper_workspace/)
        for section in sections:
            if section == "abstract":
                # Abstract is typically included directly, not as a separate input
                main_content.append("\\input{abstract}")
            else:
                main_content.append(f"\\input{{{section}}}")
        
        # Add bibliography and document ending
        main_content.append("")
        main_content.append("\\bibliography{references}")
        # icml2024.sty loads natbib in author-year mode; the numeric "plain" style stops it with
        # "Bibliography not compatible with author-year citations". The ICML style file is copied with the template.
        icml_bst = os.path.join(self.working_dir or ".", "paper_workspace", "icml2024.bst")
        uses_icml = "{icml2024}" in preamble and os.path.exists(icml_bst)
        main_content.append("\\bibliographystyle{icml2024}" if uses_icml else "\\bibliographystyle{plain}")
        main_content.append("")
        main_content.append("\\end{document}")
        
        return "\n".join(main_content)
    
    SECTION_GUIDE = {
        "abstract": "An abstract of 120 to 200 words inside \\begin{abstract} ... \\end{abstract}: the question, what "
                    "was run, the main numbers, the conclusion. No citations, no figures.",
        "introduction": "\\section{Introduction}: why the question matters, what is known (cite only listed keys), "
                        "what this paper tests and what it finds. No figures, no result tables.",
        "methods": "\\section{Methods}: dataset, model, training settings, conditions compared, seeds and metrics, "
                   "taken from the script. State only what the script does.",
        "results": "\\section{Results}: one table (booktabs: \\toprule, \\midrule, \\bottomrule) with every run "
                   "that the script output lists and the means it prints, then what the numbers show. The "
                   "figures are inserted for you; refer to them with the labels listed in the material.",
        "discussion": "\\section{Discussion}: what the results mean, whether both seeds agree, the limits of the "
                      "experiment (how many seeds, epochs, how much data). No claim of statistical significance "
                      "that the experiment does not support.",
        "conclusion": "\\section{Conclusion}: the answer to the research question in a few sentences, with its "
                      "limits. A negative or mixed result is stated as such.",
    }

    SECTION_WORDS = {
        "abstract": "120 to 200 words", "introduction": "250 to 400 words", "methods": "200 to 350 words",
        "results": "The table, then 150 to 300 words", "discussion": "200 to 350 words",
        "conclusion": "80 to 150 words",
    }

    def _get_system_prompt(self, section_type: str, writing_style: str, target_venue: Optional[str]) -> str:
        """Rules for one section. The material itself is in the user prompt (_build_section_prompt)."""
        return f"""You write one section of a machine learning paper in LaTeX.
Writing style: {writing_style}. Venue: {target_venue or 'general academic conference'}.

WHAT TO WRITE
{self.SECTION_GUIDE.get(section_type, "The section named in the request.")}

RULES
1. NUMBERS. Every number in your text must appear in the MATERIAL below, copied exactly (you may shorten
   0.6841 to 0.684 or write it as 68.4\\%). Do not compute differences or averages yourself, do not estimate,
   do not use numbers you remember from other papers. If the material lacks a number, write the sentence
   without it. Your text is checked against the material by a program.
2. METHOD. Describe what the script in the material does. No dataset, architecture, optimizer,
   hyperparameter, baseline or ablation that is not in it. Do not list what the script does NOT do.
3. CITATIONS. Use \\cite{{key}} with keys from this list only; any other key is deleted by a program:
{self._format_citations_context()}
   You know only the TITLES of these papers. Cite a paper for the topic its title names ("label smoothing
   \\cite{{key}}"); never state what a cited paper found, showed or concluded, and never say your results agree
   or disagree with it. Do not write a bibliography and do not use [?] or [CITE: ...] placeholders.
4. FIGURES. Do not write \\begin{{figure}} or \\includegraphics: the figures listed in the material are put
   into the results section by a program, and anything you write is removed. Refer to a figure only as
   Figure~\\ref{{label}} with a label copied from that list. No other figure labels exist.
5. OTHER REFERENCES. The section labels are sec:introduction, sec:methods, sec:results, sec:discussion and
   sec:conclusion. A table has a label only if you write \\label{{tab:...}} inside it, after its caption. A
   \\ref to a label that does not exist is replaced by words by a program.
6. LENGTH. {self.SECTION_WORDS.get(section_type, "150 to 350 words")}. Say each thing once. When the section is
   complete, stop; do not repeat or vary sentences to fill space.
7. LATEX. Output the section only: no \\documentclass, no \\begin{{document}}, no preamble, no markdown fences,
   no comments about what you did. Escape %, &, _ and # in text. Close every environment you open.
8. DIRECTION. "Rises", "falls", "reduces", "improves" are claims about two numbers: compare them before you
   write the word. "Decreases from A to B" needs B smaller than A. For an error such as ECE, lower is better.
   If runs with different seeds move in opposite directions, the result is mixed: say so and do not write
   "consistently". A line of the script output that states a conclusion (for example "ECE decrease? True") is
   not a measurement: check it against the numbers before you repeat it.
"""

    def _build_section_prompt(self, section_type: str, content_description: str, facts: Optional[dict] = None) -> str:
        """The request and the material the section is written from."""
        material = facts_text(facts, section_type) if facts else (
            "(No experiment results were found on disk. Write only what the request below states, without numbers.)"
        )
        return f"""REQUEST FROM THE WRITEUP AGENT for the {section_type} section (what to say and stress; where it
disagrees with the material, the material is right):
{content_description}

MATERIAL (read from the experiment's files by a program):
{material}

Write the {section_type} section now."""

    def _generate_document_preamble(self, target_venue: Optional[str], paper_title: Optional[str] = None) -> str:
        """Generate document preamble based on target venue."""

        # Use provided title or default
        title = paper_title if paper_title else "Research Paper Title"

        # Use ICML template by default if available (ResourcePreparationAgent copies it automatically)
        icml_style_path = os.path.join(self.working_dir, "paper_workspace", "icml2024.sty") if self.working_dir else None
        use_icml = icml_style_path and os.path.exists(icml_style_path)

        if use_icml:
            # ICML conference style with proper template
            return f"""\\documentclass{{article}}

% ICML 2024 packages and style
\\usepackage{{microtype}}
\\usepackage{{graphicx}}
\\usepackage{{subfigure}}
\\usepackage{{booktabs}}
\\usepackage{{hyperref}}

% Make hyperref and algorithmic work together. This line belongs HERE, before icml2024 (which loads the
% algorithm packages), as in the official example. After them, pdflatex stops with
% "Command \\theHalgorithm already defined" and no paper can be compiled.
\\providecommand{{\\theHalgorithm}}{{\\arabic{{algorithm}}}}

% Use the ICML 2024 style (comment out for blind review). It loads algorithm, algorithmic and natbib.
\\usepackage[accepted]{{icml2024}}

% Math packages
\\usepackage{{amsmath}}
\\usepackage{{amssymb}}
\\usepackage{{mathtools}}
\\usepackage{{amsthm}}

% Running title
\\icmltitlerunning{{{title}}}

\\begin{{document}}

\\twocolumn[
\\icmltitle{{{title}}}

\\begin{{icmlauthorlist}}
\\icmlauthor{{Author Names}}{{inst1}}
\\end{{icmlauthorlist}}

\\icmlaffiliation{{inst1}}{{Institution/Company, Location}}

\\icmlcorrespondingauthor{{Author Name}}{{email@example.com}}

\\icmlkeywords{{Machine Learning, ICML}}

\\vskip 0.3in
]

\\printAffiliationsAndNotice{{}}"""
        elif target_venue and target_venue.lower() in ["neurips", "iclr"]:
            # Other ML conference styles
            return f"""\\documentclass{{article}}
\\usepackage[utf8]{{inputenc}}
\\usepackage[T1]{{fontenc}}
\\usepackage{{amsmath,amsfonts,amssymb}}
\\usepackage{{graphicx}}
\\usepackage{{booktabs}}
\\usepackage{{algorithm}}
\\usepackage{{algpseudocode}}
\\usepackage{{hyperref}}
\\usepackage{{natbib}}

\\title{{{title}}}
\\author{{Author Names}}
\\date{{}}

\\begin{{document}}
\\maketitle"""
        else:
            # General academic style
            return f"""\\documentclass{{article}}
\\usepackage[utf8]{{inputenc}}
\\usepackage{{amsmath,amsfonts,amssymb}}
\\usepackage{{graphicx}}
\\usepackage{{booktabs}}
\\usepackage{{hyperref}}
\\usepackage{{natbib}}

\\title{{{title}}}
\\author{{Author Names}}
\\date{{}}

\\begin{{document}}
\\maketitle"""
    
    def _clean_latex_output(self, raw_output: str) -> str:
        """Clean and format the LaTeX output."""
        
        # Remove any markdown formatting that might have been added
        content = re.sub(r"<think>.*?</think>", "", raw_output, flags=re.S).strip()  # reasoning models
        content = content.replace("```latex", "").replace("```", "").strip()
        
        # Ensure proper spacing around section headers
        content = content.replace("\\section{", "\n\\section{")
        content = content.replace("\\subsection{", "\n\\subsection{")
        content = content.replace("\\subsubsection{", "\n\\subsubsection{")
        
        # Clean up excessive whitespace
        lines = content.split('\n')
        cleaned_lines = []
        for line in lines:
            cleaned_line = line.strip()
            if cleaned_line:
                cleaned_lines.append(cleaned_line)
            elif cleaned_lines and cleaned_lines[-1]:  # Add single blank line
                cleaned_lines.append("")
        
        return '\n'.join(cleaned_lines)
    
    def _load_citations(self) -> Dict[str, str]:
        """Load and parse available citations from references.bib file."""
        citations = {}

        if not self.working_dir:
            return citations

        # Look for references.bib in paper_workspace directory
        bib_paths = [
            os.path.join(self.working_dir, "paper_workspace", "references.bib"),
            os.path.join(self.working_dir, "references.bib")
        ]

        for bib_path in bib_paths:
            if os.path.exists(bib_path):
                try:
                    with open(bib_path, 'r', encoding='utf-8') as f:
                        content = f.read()

                    # Parse BibTeX entries by splitting on @ symbols
                    import re
                    bib_entries = content.split('@')[1:]  # Skip empty first element

                    for entry in bib_entries:
                        # Extract citation key
                        key_match = re.search(r'^(\w+)\{([^,]+),', entry)
                        if not key_match:
                            continue

                        entry_type, cite_key = key_match.groups()
                        cite_key = cite_key.strip()

                        # Extract title
                        title_match = re.search(r'title\s*=\s*\{([^}]*)\}', entry, re.DOTALL)
                        if title_match:
                            title = title_match.group(1).strip()
                            # Clean up multi-line formatting
                            title = ' '.join(title.split())
                        else:
                            title = "Unknown title"

                        citations[cite_key] = title

                    break  # Use first found file

                except Exception as e:
                    print(f"Warning: Could not parse {bib_path}: {e}")
                    continue

        return citations

    def _format_citations_context(self) -> str:
        """Format available citations for inclusion in LLM prompts."""
        if not self.available_citations:
            return "   (references.bib has no entries: write the section without citations)"

        context = ""
        for cite_key, title in self.available_citations.items():
            context += f"   - {cite_key}: {title}\n"

        return context

