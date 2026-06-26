# omnis_hermes/tools/decorator.py
#
# Single canonical ToolRegistry — replaces the stale registry.py prototype.
# Handles both:
#   - @tool-decorated Python functions  (register_native_tool)
#   - Explicit skill schemas with a callable executor  (register_explicit_tool)
#
import inspect
from typing import Callable, Any, Dict, List, Optional


def tool(name: Optional[str] = None, description: Optional[str] = None) -> Callable:
    """Decorator to mark a Python function as an LLM-callable primitive tool."""
    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        func.__is_tool__ = True
        func.__tool_name__ = name or func.__name__
        func.__tool_desc__ = description or func.__doc__ or "No description provided."
        return func
    return decorator


class ToolRegistry:
    def __init__(self):
        # Full OpenAI-compatible tool schemas keyed by tool name
        self.tools: Dict[str, Dict[str, Any]] = {}
        # Callable executors keyed by tool name
        self.executors: Dict[str, Callable] = {}
        # Lightweight name/description index — used for system-prompt skill discovery
        self.skills_manifest: List[Dict[str, str]] = []

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register_native_tool(self, func: Callable) -> None:
        """
        Registers a Python function decorated with @tool as a primitive tool.
        Introspects the signature to build the JSON-schema parameter block.
        """
        if not getattr(func, "__is_tool__", False):
            raise ValueError(
                f"Function '{func.__name__}' must be decorated with @tool before registration."
            )

        name = func.__tool_name__
        sig = inspect.signature(func)
        properties: Dict[str, Any] = {}
        required: List[str] = []

        for param_name, param in sig.parameters.items():
            ann = param.annotation
            if ann in (int, float):
                ptype = "number"
            elif ann == bool:
                ptype = "boolean"
            else:
                ptype = "string"

            properties[param_name] = {"type": ptype}
            if param.default is inspect.Parameter.empty:
                required.append(param_name)

        self.tools[name] = {
            "type": "function",
            "function": {
                "name": name,
                "description": func.__tool_desc__,
                "strict": True,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                    "additionalProperties": False,
                },
            },
        }
        self.executors[name] = func

    def register_explicit_tool(
        self,
        schema: Dict[str, Any],
        executor: Callable,
    ) -> None:
        """
        Registers a skill whose parameter schema is hand-authored rather than
        introspected.

        ``schema`` must be the *inner* function descriptor, i.e.:
            {
                "name": "my_skill",
                "description": "...",
                "parameters": { ... }
            }
        This mirrors the shape produced by register_native_tool so that
        get_tool_schemas() always returns a uniform list.
        """
        name = schema["name"]
        description = schema.get("description", "No description provided.")

        # FIX (bug #9): always wrap in the outer {"type": "function", "function": ...}
        # envelope so get_tool_schemas() returns a consistent shape regardless of
        # how the tool was registered.
        self.tools[name] = {
            "type": "function",
            "function": schema,
        }
        self.executors[name] = executor

        # Populate the lightweight discovery manifest
        self.skills_manifest.append({"name": name, "description": description})

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        """Returns the full list of OpenAI-compatible tool schemas."""
        return list(self.tools.values())

    def get_skills_context(self) -> List[Dict[str, str]]:
        """
        Returns the lightweight name/description manifest of every
        explicitly-registered skill.  Used to build the system-prompt
        discovery block so the model knows which capabilities exist.
        """
        return self.skills_manifest