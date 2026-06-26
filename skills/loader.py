# omnis_hermes/skills/loader.py
#
# SkillManager — filesystem-based skill loader.
#
# Directory convention:
#   skills/
#     my_skill/
#       skill.md        ← YAML frontmatter: name, description, version …
#       execute.py      ← exposes `arun(**kwargs)` or `run(**kwargs)`
#
# FIXes applied:
#   - Added get_discovery_context() so agent.py can call it (bug #1 / #4)
#   - Added get_tool_schemas() so skill schemas are exposed to the LLM (bug #8)
#   - Stores each skill's parameter schema from frontmatter (or a bare default)
#   - Uses metadata["name"] as the executor key, falling back to dir name,
#     so executor lookup in ToolExecutor is consistent with the schema name (bug #8 / #10)
#   - Fixed type hint: Union[str, Path] instead of `str or Path` (bug #7)
#
import re
import importlib.util
from pathlib import Path
from typing import Dict, Any, List, Callable, Union


class SkillManager:
    def __init__(self):
        # Callable executors keyed by skill name
        self.executors: Dict[str, Callable] = {}
        # Lightweight name/description index for system-prompt injection
        self.skills_manifest: List[Dict[str, str]] = []
        # Full OpenAI-compatible tool schemas for skills that define parameters
        self._tool_schemas: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def load_skills_from_dir(self, directory_path: Union[str, Path]) -> None:
        """
        Recursively scans *directory_path* for skill.md files and registers
        each valid skill (one that has an execute.py beside it).
        """
        base_path = Path(directory_path)
        if not base_path.exists():
            return

        for config_file in base_path.rglob("skill.md"):
            self._load_single_skill(config_file)

    def _load_single_skill(self, config_file: Path) -> None:
        skill_dir = config_file.parent

        with open(config_file, "r", encoding="utf-8") as f:
            content = f.read()

        # ---- Parse YAML frontmatter ----------------------------------------
        metadata: Dict[str, str] = {}
        match = re.search(r"^---\s*\n(.*?)\n---", content, re.DOTALL)
        if match:
            for line in match.group(1).split("\n"):
                if ":" in line:
                    k, v = line.split(":", 1)
                    metadata[k.strip()] = v.strip().strip("'\"")

        # FIX (bug #8 / #10): prefer the name declared in metadata over the
        # directory name so executor keys stay in sync with schema names.
        skill_name = metadata.get("name", skill_dir.name)
        description = metadata.get("description", "No description provided.")

        # ---- Load execute.py -----------------------------------------------
        exec_file = skill_dir / "execute.py"
        if not exec_file.exists():
            return

        spec = importlib.util.spec_from_file_location(skill_name, exec_file)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        executor = getattr(module, "arun", None) or getattr(module, "run", None)
        if not executor:
            return

        self.executors[skill_name] = executor
        self.skills_manifest.append({"name": skill_name, "description": description})

        # ---- Build tool schema ---------------------------------------------
        # Skills may optionally declare a `SCHEMA` dict in execute.py that
        # defines their parameter contract.  If absent we expose a single
        # free-text `input` string parameter so the LLM can still invoke them.
        parameter_schema = getattr(module, "SCHEMA", None) or {
            "type": "object",
            "properties": {
                "input": {
                    "type": "string",
                    "description": "Natural-language instruction for this skill.",
                }
            },
            "required": ["input"],
            "additionalProperties": False,
        }

        self._tool_schemas.append({
            "type": "function",
            "function": {
                "name": skill_name,
                "description": description,
                "strict": True,
                "parameters": parameter_schema,
            },
        })

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def get_discovery_context(self) -> List[Dict[str, str]]:
        """
        Returns the lightweight name/description manifest used to build the
        system-prompt skill-discovery block.
        FIX (bug #1 / #4): method now exists.
        """
        return self.skills_manifest

    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        """
        Returns OpenAI-compatible tool schemas for every loaded skill so they
        can be merged into the tools list sent to the provider.
        FIX (bug #5 / #8): skills are now surfaced as callable tools.
        """
        return self._tool_schemas