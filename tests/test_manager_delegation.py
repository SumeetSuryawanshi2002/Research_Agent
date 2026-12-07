"""The manager must be a coordinator: framed task, operating rules first, no ML libraries in its interpreter."""

from freephdlabor.prompts.manager_instructions import MANAGER_INSTRUCTIONS, TASK_FRAME_MARKER, frame_research_task
from freephdlabor.utils import MANAGER_AUTHORIZED_IMPORTS, manager_authorized_imports


def test_frame_is_idempotent_and_keeps_topic():
    framed = frame_research_task("ways to improve accuracy of rag application")
    assert framed.startswith(TASK_FRAME_MARKER)
    assert "ways to improve accuracy of rag application" in framed
    assert "ideation" in framed and "PDF" in framed
    assert frame_research_task(framed) == framed
    assert frame_research_task("") == ""


def test_operating_rules_come_first():
    assert MANAGER_INSTRUCTIONS.startswith("## OPERATING RULES")
    assert "ideation_agent" in MANAGER_INSTRUCTIONS[:1500]
    assert "final_answer" in MANAGER_INSTRUCTIONS[:2500]


def test_manager_imports_exclude_ml_libraries():
    workers = ["json", "os", "transformers", "datasets", "wandb", "torch", "yaml"]
    got = manager_authorized_imports(workers)
    assert "transformers" not in got and "datasets" not in got and "wandb" not in got and "torch" not in got
    assert {"json", "os", "yaml"} <= set(got)
    assert set(got) == set(MANAGER_AUTHORIZED_IMPORTS)


def test_ideation_rules_come_first_and_forbid_premature_final_answer():
    from freephdlabor.prompts.ideation_instructions import IDEATION_INSTRUCTIONS, IDEATION_OPERATING_RULES

    assert IDEATION_INSTRUCTIONS.startswith(IDEATION_OPERATING_RULES)
    assert "NEVER call `final_answer` in the same code block" in IDEATION_OPERATING_RULES
    assert "working_idea.json" in IDEATION_OPERATING_RULES
