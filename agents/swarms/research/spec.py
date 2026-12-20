"""The research team as a spec: three specialist roles under a planning lead.

Each role starts with a short tool list; everything else in the registry is found with
search_tools and switched on with load_tools (small models choose worse from long lists).
"""

from agents.swarms.research.prompts import COMMON_RULES, CRITIC, PLANNER, REVIEW, SYNTH, WORKER
from agents.toolkit.factory import register
from agents.toolkit.spec import RoleSpec, SwarmSpec

RESEARCH = register(
    SwarmSpec(
        name="research",
        description=(
            "A team of researcher, coder and analyst agents for multi-step work that needs "
            "tools: researching across web and company sources, writing and running code, "
            "analysing data, comparing options in depth, producing reports."
        ),
        pattern="team",
        roles={
            "researcher": RoleSpec(
                WORKER["researcher"],
                (
                    "search_knowledge",
                    "web_search",
                    "fetch_url",
                    "read_file",
                    "read_pdf",
                    "find_files",
                    "grep",
                ),
            ),
            "coder": RoleSpec(
                WORKER["coder"],
                (
                    "list_workspace",
                    "find_files",
                    "grep",
                    "read_file",
                    "edit_file",
                    "write_file",
                    "run_python",
                    "run_shell",
                ),
            ),
            "analyst": RoleSpec(
                WORKER["analyst"],
                ("calculator", "run_python", "read_file", "read_pdf", "find_files"),
            ),
        },
        prompts={"planner": PLANNER, "review": REVIEW, "synth": SYNTH, "critic": CRITIC},
        core_tools=(
            "todo_write",
            "ask_user",
            "remember",
            "load_skill",
            "delegate",
            "search_tools",
            "load_tools",
        ),
        common_rules=COMMON_RULES,
    )
)
