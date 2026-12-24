"""
WriteupAgent implementation using smolagents framework.
Minimal implementation focused on paper writing via writeup tools.
Designed to be managed by ManagerAgent for delegation-based workflow.
"""

import os
import json
import time
from typing import Optional
from .base_research_agent import BaseResearchAgent
from smolagents.memory import ActionStep, MemoryStep

# SPECIALIZED WRITEUP AGENT - LaTeX-focused tools with citation support
# Tools MIGRATED to ResourcePreparationAgent:
# - ExperimentDataOrganizerTool ❌ (prep agent handles all organization)
# - TrainingAnalysisPlotTool ❌ (prep agent handles all plotting)
# - ComparisonPlotTool ❌ (prep agent handles all plotting)
# - StatisticalAnalysisPlotTool ❌ (prep agent handles all plotting)
# - MultiPanelCompositionTool ❌ (prep agent handles all plotting)
# - PlotEnhancementTool ❌ (prep agent handles plot enhancement)

# CORE LaTeX WORKFLOW TOOLS:
from ..toolkits.writeup.latex_generator_tool import LaTeXGeneratorTool
from ..toolkits.writeup.latex_content_verification_tool import MIN_CONTENT_CHARS
from ..toolkits.writeup.latex_reflection_tool import LaTeXReflectionTool
from ..toolkits.writeup.latex_compiler_tool import LaTeXCompilerTool
from ..toolkits.writeup.latex_content_verification_tool import LaTeXContentVerificationTool
from ..toolkits.writeup.latex_syntax_checker_tool import LaTeXSyntaxCheckerTool
from ..toolkits.general_tools.file_editing.file_editing_tools import (
    SeeFile, CreateFileWithContent, ModifyFile, ReplaceText, ListDir, SearchKeyword, DeleteFileOrFolder
)
from ..prompts.writeup_instructions import get_writeup_system_prompt



class WriteupAgent(BaseResearchAgent):
    # How many final answers may be refused by the success check in one delegation before one is accepted
    # (and reported as failed). See validate_success_criteria in __init__.
    MAX_ANSWER_REFUSALS = 2

    """
    SPECIALIZED WriteupAgent - Focused on LaTeX writing and compilation with citation support.

    SPECIALIZATION CHANGES:
    - STREAMLINED tools (reduced decision paralysis)
    - EXPECTS pre-organized resources from ResourcePreparationAgent
    - FOCUSES on LaTeX content creation, compilation, and quality validation
    - Citations automatically handled by LaTeXCompilerTool (no manual management needed)

    Design Philosophy:
    - Streamlined LaTeX-focused workflow with citation support
    - Uses pre-validated resources from paper_workspace/
    - Can search for and validate citations dynamically
    - Designed to work AFTER ResourcePreparationAgent has prepared everything
    - Managed by ManagerAgent for delegation-based workflow

    Specialized Agent Process:
    1. READ resource_inventory.md to understand available pre-organized resources
    2. GENERATE LaTeX content using organized figures and data (use [cite: description] placeholders)
    3. ITERATIVELY improve content quality using reflection tools
    4. COMPILE to PDF (LaTeXCompilerTool automatically resolves citations)
    5. VALIDATE success criteria and report completion
    """
    
    def __init__(self, model, workspace_dir: Optional[str] = None, **kwargs):
        """
        Initialize the WriteupAgent.
        
        Args:
            model: The LLM model to use for the agent
            workspace_dir: Directory for workspace operations
            **kwargs: Additional arguments passed to BaseResearchAgent
        """
        # Convert workspace_dir to absolute path immediately to prevent nested directory issues
        if workspace_dir:
            workspace_dir = os.path.abspath(workspace_dir)
            
        # Legacy compatibility: set agent_folder for any code that might reference it
        if workspace_dir:
            self.agent_folder = os.path.join(workspace_dir, "writeup_agent")
        
        # Initialize tools - comprehensive set for academic writing (workspace-aware)
        # NOTE: Tools get raw model for efficiency, agents use LoggingLiteLLMModel for decision tracking
        from ..toolkits.model_utils import get_raw_model
        raw_model = get_raw_model(model)
        
        # STREAMLINED TOOLS - LaTeX workflow with citation support
        # Focus on LaTeX writing, compilation, and citation management
        tools = [
            # CORE LaTeX WORKFLOW (ESSENTIAL - 6 tools)
            LaTeXGeneratorTool(model=raw_model, working_dir=workspace_dir),      # THE CONTENT CREATION BRAIN
            LaTeXReflectionTool(model=raw_model, working_dir=workspace_dir),     # THE QUALITY GUARDIAN
            LaTeXCompilerTool(model=raw_model, working_dir=workspace_dir),       # PDF compilation with BibTeX support
            LaTeXContentVerificationTool(working_dir=workspace_dir),             # Success criteria verification
            LaTeXSyntaxCheckerTool(working_dir=workspace_dir),                   # Document structure validation

            # No vision-model tool here. Sixteenth run: the agent called it on the finished PDF although no
            # instruction asked for it (304 s, 20,000 characters into its context), and the closing check
            # called it again each time (457 s and 541 s) to find one "?" that reading the PDF's text finds
            # in under a second. The PDF is now read by code (paper_workspace.pdf_question_marks).

            # NOTE: Citation resolution handled automatically by LaTeXCompilerTool during compilation
            # NOTE: Plotting tools handled by ResourcePreparationAgent (see prep agent for all plotting)
            # NOTE: Data organization handled by ResourcePreparationAgent (see resource_inventory.md)
        ]
        
        # Add file editing tools if workspace_dir is provided
        if workspace_dir:
            file_editing_tools = [
                SeeFile(working_dir=workspace_dir),
                CreateFileWithContent(working_dir=workspace_dir),
                ModifyFile(working_dir=workspace_dir),
                # one exact piece of text, without line numbers (see_file does not show them, and a miscounted
                # range in modify_file overwrites the neighbouring paragraph)
                ReplaceText(working_dir=workspace_dir),
                ListDir(working_dir=workspace_dir),
                SearchKeyword(working_dir=workspace_dir),
                DeleteFileOrFolder(working_dir=workspace_dir),
            ]
            tools.extend(file_editing_tools)  # Adds 6 file management tools

        # FINAL TOOL COUNT: 7 core tools + 1 citation tool + 6 file tools = 14 total tools
        # Focused on LaTeX workflow with proper citation support
        
        # Generate complete system prompt using template
        system_prompt = get_writeup_system_prompt(
            tools=tools,
            managed_agents=None  # WriteupAgent typically doesn't manage other agents
        )
        
        # Context management is now automatically handled by BaseResearchAgent
        # Model-specific thresholds are calculated automatically
        # Can still override with max_context_tokens for backward compatibility
        max_context_tokens = kwargs.pop('max_context_tokens', None)
        if max_context_tokens:
            kwargs['token_threshold'] = max_context_tokens
        
        # Combine additional_authorized_imports
        default_imports = ['json', 'os', 'subprocess', 'tempfile', 'shutil', 'pathlib', 'glob', 'numpy', 'numpy.random', 'matplotlib', 'matplotlib.pyplot', 'pandas', 'seaborn', 'scipy', 'scipy.stats', 'sklearn']
        passed_imports = kwargs.pop('additional_authorized_imports', [])
        combined_imports = list(set(default_imports + passed_imports))
        
        # Create success criteria validation function for final_answer_checks
        # smolagents calls a check as check(final_answer, memory, agent=agent). Without `agent` in the signature
        # every final answer failed with "unexpected keyword argument 'agent'": this agent could not finish at all.
        #
        # The check is bounded. Thirteenth run: the paper could not compile (a fault in the template), the agent
        # said so four times, correctly, and was refused each time because there was no valid PDF; it kept
        # recompiling for 35 minutes until the loop guard ended it. Now the first MAX_ANSWER_REFUSALS answers
        # that fail the check are refused with the reason, so that a fixable problem gets fixed; the next one is
        # accepted, and the report carries a "PAPER STATUS" block written by code (after_delegation), so an
        # accepted answer can never pass a failed paper off as a finished one.
        def validate_success_criteria(final_answer, memory, agent=None):
            """Validate success criteria before allowing termination."""
            try:
                passed = self._validate_writeup_success_criteria(final_answer, memory)
            except Exception as e:
                self._answer_refusals += 1
                self._last_refusal = str(e)
                if self._answer_refusals > self.MAX_ANSWER_REFUSALS:
                    print(f"⚠️  Success criteria still not met after {self.MAX_ANSWER_REFUSALS} refusals; "
                          "the answer is accepted and the report is marked as failed.")
                    return True
                raise ValueError(
                    f"{e}\n\nThis was refusal {self._answer_refusals} of {self.MAX_ANSWER_REFUSALS}. Fix the "
                    "problem named above if you can. If it cannot be fixed, call final_answer again and state "
                    "what failed with the exact error message: after the last refusal the answer is accepted and "
                    "reported to the manager as a FAILED writeup. Do not blank or delete lines of "
                    "final_paper.tex or of the .sty files to make an error go away."
                )
            self._last_refusal = None
            return passed

        self._answer_refusals = 0
        self._last_refusal = None
        self._compile_tool = next(t for t in tools if isinstance(t, LaTeXCompilerTool))
        
        # Initialize BaseResearchAgent with specialized tools and system prompt
        # Context management now automatically integrated via BaseResearchAgent
        super().__init__(
            model=model,  # Pass original model, BaseResearchAgent will handle logging
            agent_name="writeup_agent",
            workspace_dir=workspace_dir,
            tools=tools,
            additional_authorized_imports=combined_imports,
            max_steps=150,  # Increased from default 20 to allow comprehensive paper writing
            final_answer_checks=[validate_success_criteria],  # CRITICAL: Enable quality gate validation
            **kwargs
        )

        # Set system prompt after initialization (correct smolagents pattern)
        self.prompt_templates["system_prompt"] = system_prompt

        # Resume memory if possible
        self.resume_memory()

    def before_delegation(self, task: str, kwargs: dict):
        """Make sure the paper workspace exists (it is prepared in code) and refuse when there are no results."""
        self._answer_refusals = 0
        self._last_refusal = None
        self._compile_tool.last_result = None
        self._compile_tool.last_paper_result = None
        if not self.workspace_dir:
            return task, None
        from ..paper_workspace import BIBLIOGRAPHY_FILE, NOT_STARTED, PAPER_WORKSPACE, prepare_paper_workspace
        state = prepare_paper_workspace(self.workspace_dir)
        if not state["ready"]:
            return task, (
                f"{NOT_STARTED}: there are no experiment results to write a paper from. {state['error']} "
                "No paper was written. Do not call reviewer_agent or proofreading_agent. Run "
                "experimentation_agent first, or report honestly that the project has no results."
            )
        entries = state["bibliography_entries"]
        task += (
            "\n\n## PAPER WORKSPACE (checked on disk before you started)\n"
            f"- Read first: {state['inventory']} (results, every file, every plot, with paths that can be opened)\n"
            f"- Experiment files: {state['link']}/\n"
            + (f"- Reading notes from resource_preparation_agent: {state['notes']}\n" if state["notes"] else "")
            + f"- {PAPER_WORKSPACE}/{BIBLIOGRAPHY_FILE}: "
            + (f"{entries} BibTeX entries; cite only keys that are in it" if entries > 0 else
               "no entries. Never write BibTeX entries yourself: LaTeXCompilerTool looks up missing citations "
               "during compilation, and a paper with few citations is better than one with invented ones")
            + "\nPath arguments from the manager were checked against the disk; ignore any that differ from these."
        )
        return task, None

    def paper_status(self) -> str:
        """What exists on disk and how the last compilation ended; written by code, attached to the report."""
        from ..paper_workspace import (find_paper, paper_direction_check, paper_number_check, pdf_question_marks,
                                       undefined_in_latex_log, _read)
        paper = find_paper(self.workspace_dir)
        # How the paper stands is read from the last compilation of the paper itself. A section file that the
        # agent compiled by itself afterwards fails ("Missing \begin{document}"); read as "the last run failed",
        # that gave the verdict NO COMPILED PAPER for a paper that was compiled and on disk.
        compiled = self._compile_tool.last_paper_result
        latest = self._compile_tool.last_result
        restored = getattr(self, "_restored_files", None)
        lines = ["## PAPER STATUS (checked on disk automatically, not written by the agent)"]
        lines.append(f"- LaTeX source: {paper.get('tex', 'final_paper.tex does not exist')}")
        if compiled is None and latest is None:
            lines.append("- Compilation: latex_compiler_tool was not run in this delegation")
        elif compiled is None:
            lines.append("- Compilation: latex_compiler_tool was not run on the paper in this delegation (it "
                         f"compiled {latest['file']}, which is not the paper)")
        elif compiled["success"]:
            lines.append("- Compilation: the last run SUCCEEDED")
        else:
            lines.append("- Compilation: the last run FAILED. " + " | ".join(compiled["errors"]))
        if compiled is not None and latest is not compiled:
            lines.append(f"- (After that the agent compiled {latest['file']}, which is not the paper; that run "
                         "says nothing about the paper.)")
        if restored:
            lines.append(
                "- Restored by code: no PDF was left after the last edits, so the last version that compiled was "
                "put back (sources and PDF). The paper below is that version."
            )
        lines.append(f"- PDF: {paper.get('pdf', 'final_paper.pdf does not exist')}")
        ready = "pdf" in paper and "tex" in paper and (compiled is None or compiled["success"] or bool(restored))
        defects = False
        if self._last_refusal:
            reason = " ".join(self._last_refusal.split())[:400]
            lines.append(f"- Quality checks: NOT passed after {self._answer_refusals} attempts. Last reason: {reason}")
            defects = True
        else:
            lines.append("- Quality checks: passed")

        # What LaTeX prints for a reference or citation without a target. Read from the PDF's text and from
        # pdflatex's own log, so that the mark is reported with its page, its surroundings and its name.
        marks = pdf_question_marks(os.path.join(self.workspace_dir, paper["pdf"])) if "pdf" in paper else None
        if marks:
            shown = "; ".join(f"{m['mark']} on page {m['page']} in \"...{m['context']}...\"" for m in marks[:4])
            lines.append(f"- References and citations: {len(marks)} printed without a target in the PDF: {shown}"[:900])
            defects = True
        elif marks is not None:
            lines.append("- References and citations: none is printed as '??' or '[?]' in the PDF")
        if "tex" in paper and ready:
            log = os.path.splitext(os.path.join(self.workspace_dir, paper["tex"]))[0] + ".log"
            undefined = undefined_in_latex_log(_read(log, 2_000_000))
            names = [f"\\ref{{{name}}}" for name in undefined["references"]] + \
                    [f"\\cite{{{name}}}" for name in undefined["citations"]]
            if names and marks and not restored:
                lines.append("- Named as undefined by pdflatex: " + ", ".join(names[:10]))

        try:
            unchecked = paper_number_check(self.workspace_dir)
        except Exception:
            unchecked = None
        if unchecked:
            listed = "; ".join(f"{name}: {', '.join(numbers[:8])}" for name, numbers in unchecked.items())
            lines.append("- Numbers in the paper that are NOT in the experiment's output: " + listed[:600])
        elif unchecked is not None and "tex" in paper:
            lines.append("- Numbers: every decimal number and percentage in the sections is in the experiment's output")
        try:
            contradicted = paper_direction_check(self.workspace_dir)
        except Exception:
            contradicted = {}
        if contradicted:
            listed = "; ".join(f"{name}: {claim}" for name, claims in contradicted.items() for claim in claims[:2])
            lines.append("- Claims that their own numbers contradict: " + listed[:700])
            defects = True

        if ready and not defects and unchecked:
            lines.append(
                "- Verdict: PAPER READY, EXCEPT FOR THE NUMBERS LISTED ABOVE. They may be invented. Name them in "
                "the task you give reviewer_agent, and in your final answer."
            )
        elif ready and not defects:
            lines.append("- Verdict: PAPER READY")
        elif ready:
            lines.append(
                "- Verdict: PAPER COMPILED, WITH THE DEFECTS LISTED ABOVE. It is a paper and it can be reviewed: "
                "call reviewer_agent next and name these defects in its task. Do not call writeup_agent again "
                "for them. Name them in your final answer."
            )
        else:
            lines.append(
                "- Verdict: NO COMPILED PAPER. Do not call reviewer_agent or proofreading_agent. Call "
                "writeup_agent again at most once, quoting the compilation error above in the task; otherwise "
                "report honestly that the results exist and the paper could not be compiled."
            )
        return "\n".join(lines)

    def after_delegation(self, report: str) -> str:
        if not self.workspace_dir:
            return report
        # A paper that compiled once is not lost to a later edit that broke it.
        from ..paper_workspace import find_paper, restore_compiled_version
        self._restored_files = None
        if "pdf" not in find_paper(self.workspace_dir):
            self._restored_files = restore_compiled_version(self.workspace_dir) or None
        return f"{report}\n\n{self.paper_status()}"

    def _validate_writeup_success_criteria(self, final_answer, memory):
        """
        Validate success criteria before allowing termination.
        
        Args:
            final_answer: The proposed final answer from the agent
            memory: The agent's memory containing conversation history
            
        Returns:
            bool: True if success criteria are met, False otherwise
            
        This method blocks termination if success criteria aren't met by raising
        an exception with detailed feedback to help the agent continue working.
        """
        print("\n🔍 MANDATORY SUCCESS CRITERIA VERIFICATION")
        print("=" * 60)
        
        # Import here to avoid circular imports
        from ..toolkits.writeup.latex_content_verification_tool import LaTeXContentVerificationTool
        
        # LaTeXGeneratorTool writes into paper_workspace/ by default; older runs wrote to the workspace root.
        from ..paper_workspace import find_paper
        paper = find_paper(self.workspace_dir or ".")
        tex_relative = paper.get("tex", "paper_workspace/final_paper.tex")
        pdf_relative = paper.get("pdf", os.path.splitext(tex_relative)[0] + ".pdf")
        tex_path = os.path.join(self.workspace_dir or ".", tex_relative)
        pdf_path = os.path.join(self.workspace_dir or ".", pdf_relative)
        
        if not os.path.exists(tex_path):
            print("❌ TERMINATION BLOCKED: final_paper.tex does not exist")
            print("\n📋 REQUIRED ACTIONS:")
            print("1. Create individual sections using LaTeXGeneratorTool")
            print("2. Apply iterative reflection to improve each section") 
            print("3. Create final_paper.tex using LaTeXGeneratorTool with section_type='main_document'")
            print("4. Ensure final_paper.tex uses \\input{} for all sections")
            print("5. Compile final_paper.tex to PDF")
            raise ValueError("TERMINATION_BLOCKED: Missing final_paper.tex. Please create the complete LaTeX document first.")
        
        # Check if final_paper.pdf exists and is valid
        if not os.path.exists(pdf_path):
            print("❌ TERMINATION BLOCKED: final_paper.pdf does not exist")
            print("\n📋 CRITICAL FAILURE: LaTeX compilation failed or was not attempted")
            print("1. You MUST successfully compile final_paper.tex to PDF using LaTeXCompilerTool")
            print("2. If compilation fails with errors, you MUST fix the LaTeX errors")
            print("3. If compilation times out, check for infinite loops or simplify the document")
            print("4. NEVER declare task complete without a valid final_paper.pdf")
            print("\n⚠️  Task Status: FAILED - No PDF produced")
            from ..paper_workspace import LAST_COMPILED_DIR
            kept = os.path.isfile(os.path.join(os.path.dirname(tex_path), LAST_COMPILED_DIR, os.path.basename(pdf_path)))
            raise ValueError(
                "TERMINATION_BLOCKED: Missing final_paper.pdf. LaTeX compilation failed. The task cannot be "
                "completed without a valid PDF." + (
                    " An earlier version of this paper did compile and is kept: if you cannot repair the error "
                    "with one small edit, call final_answer and say which edit broke the compilation; the "
                    "version that compiled is then put back automatically." if kept else ""))
        
        # Can the PDF be opened. Whether a reference or citation is printed as "?" is read from the PDF's text
        # and reported in the PAPER STATUS block; it is not a reason to refuse the paper. Sixteenth run: one
        # such mark, and the paper was refused twice with "Missing citation references detected", which named
        # neither the mark nor its page. Each check asked a vision model about every figure first and took
        # eight to nine minutes. The compiler tool now repairs such references itself, with their names.
        print("🔍 Validating PDF integrity...")
        try:
            import pymupdf as fitz  # PyMuPDF under its current name
        except ImportError:
            try:
                import fitz  # PyMuPDF before 1.24
            except ImportError:
                fitz = None
                print("⚠️  PyMuPDF is not installed: the PDF is not opened for checking")
        if fitz is not None:
            try:
                with fitz.open(pdf_path) as document:
                    pages, unreadable = document.page_count, ""
            except Exception as e:  # noqa: BLE001
                pages, unreadable = 0, str(e)
            if pages < 1:
                print(f"❌ TERMINATION BLOCKED: final_paper.pdf cannot be opened {unreadable}")
                print("\n⚠️  Task Status: FAILED - PDF cannot be opened")
                raise ValueError("TERMINATION_BLOCKED: final_paper.pdf could not be opened "
                                 f"({unreadable or 'it has no pages'}). Compile final_paper.tex again and read the "
                                 "compiler's first error.")
            print(f"✅ PDF opens ({pages} pages)")
        from ..paper_workspace import pdf_question_marks
        for mark in (pdf_question_marks(pdf_path) or [])[:5]:
            print(f"ℹ️  PDF note (not a reason to refuse the paper): {mark['mark']} on page {mark['page']}: "
                  f"...{mark['context']}...")

        # Run mandatory verification
        print("🔧 Running LaTeXContentVerificationTool...")
        verification_tool = LaTeXContentVerificationTool(working_dir=self.workspace_dir)
        verification_result_str = verification_tool.forward(tex_relative)
        
        try:
            import json
            verification_result = json.loads(verification_result_str)
        except:
            print("⚠️  Warning: Could not parse verification result")
            verification_result = {"overall_assessment": {"all_criteria_met": False}}
        
        all_criteria_met = verification_result.get("overall_assessment", {}).get("all_criteria_met", False)
        
        if all_criteria_met:
            print("✅ SUCCESS CRITERIA VERIFIED - Termination allowed")
            print("=" * 60)
            # Return True to allow termination
            return True
        else:
            print("❌ TERMINATION BLOCKED: Success criteria not met")
            print("=" * 60)
            
            # Extract specific failure details for actionable feedback
            criteria_breakdown = verification_result.get("overall_assessment", {}).get("criteria_breakdown", {})
            recommendations = verification_result.get("recommendations", [])
            section_analysis = verification_result.get("section_analysis", {})
            content_quality = verification_result.get("content_quality", {})
            
            # Provide detailed feedback
            print("\n📋 CRITICAL ISSUES TO FIX:")
            
            # File existence issues
            file_checks = verification_result.get("file_checks", {})
            if not file_checks.get("pdf_exists", True):
                print("• Missing final_paper.pdf - Compile LaTeX to PDF")
            if not file_checks.get("bib_exists", True):
                print("• Missing references.bib - Create bibliography file")
            
            # Section completeness issues
            print("\n📝 MISSING OR INADEQUATE SECTIONS:")
            for section, analysis in section_analysis.items():
                if isinstance(analysis, dict) and not analysis.get("found", True):
                    print(f"• Missing {section} section")
                elif isinstance(analysis, dict) and not analysis.get("has_substantial_content", True):
                    print(f"• {section} section needs more content ({analysis.get('content_chars', 0)} chars)")
            
            # Content quality issues
            if not content_quality.get("has_figures", True):
                print(f"• Missing figures (found: {content_quality.get('figure_count', 0)}; the results section "
                      f"gets the experiment's figures when latex_generator_tool writes it)")
            if not content_quality.get("has_citations", True):
                print(f"• Missing citations (found: {content_quality.get('citation_count', 0)})")
            
            # Length requirement
            total_chars = section_analysis.get("total_content_chars", 0)
            if total_chars < MIN_CONTENT_CHARS:
                print(f"• Content too short: {total_chars} chars (need: >{MIN_CONTENT_CHARS:,} chars)")
            
            # Specific recommendations
            if recommendations:
                print("\n🔧 RECOMMENDED ACTIONS:")
                for i, rec in enumerate(recommendations[:10], 1):  # Limit to top 10
                    print(f"{i}. {rec}")
            
            print("\n⚠️  You must fix these issues before the task can be completed.")
            print("Use your available tools to address each issue, then try to complete again.")
            print("=" * 60)
            
            # Raise an exception to block termination with detailed feedback
            feedback_message = f"""TERMINATION BLOCKED: Success criteria verification failed.

CRITICAL ISSUES FOUND:
- Files missing: {not file_checks.get('pdf_exists', True) or not file_checks.get('bib_exists', True)}
- Sections incomplete: {sum(1 for s, a in section_analysis.items() if isinstance(a, dict) and (not a.get('found', True) or not a.get('has_substantial_content', True)))} sections need work
- Content length: {total_chars} characters ({MIN_CONTENT_CHARS:,} required)
- Figures in the paper: {content_quality.get('figure_count', 0)} (the experiment's own figures are required, none may be invented)
- Citations missing: {content_quality.get('citation_count', 0)} found

Please fix these issues using your available tools and try again."""
            
            # Raise exception to prevent termination and force agent to continue
            raise ValueError(feedback_message)
