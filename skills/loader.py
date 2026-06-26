# omnis_hernes/skills/loader.py
import re
import importlib.util
from pathlib import Path
from typing import Dict, Any, List, Callable

class SkillManager:
    def __init__(self):
        # The manager maintains its own registry of skill executors
        self.executors: Dict[str, Callable] = {}
        self.skills_manifest: List[Dict[str, str]] = []

    def load_skills_from_dir(self, directory_path: str or Path):
        base_path = Path(directory_path)
        if not base_path.exists(): return

        for config_file in base_path.rglob("skill.md"):
            skill_dir = config_file.parent
            skill_name = skill_dir.name
            
            with open(config_file, "r", encoding="utf-8") as f:
                content = f.read()
                
            # YAML Frontmatter parsing
            metadata = {}
            match = re.search(r"^---\s*\n(.*?)\n---", content, re.DOTALL)
            if match:
                for line in match.group(1).split("\n"):
                    if ":" in line:
                        k, v = line.split(":", 1)
                        metadata[k.strip()] = v.strip().strip("'\"")

            exec_file = skill_dir / "execute.py"
            if exec_file.exists():
                spec = importlib.util.spec_from_file_location(skill_name, exec_file)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                
                executor = getattr(module, "arun", None) or getattr(module, "run", None)
                if executor:
                    self.executors[skill_name] = executor
                    self.skills_manifest.append({
                        "name": skill_name,
                        "description": metadata.get("description", "No description")
                    })