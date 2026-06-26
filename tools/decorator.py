# omnis_hernes/tools/decorator.py
import inspect
from typing import Callable, Any, Dict, List

def tool(name: str = None, description: str = None) -> Callable:
    """Decorator to mark a function as an LLM-callable tool."""
    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        func.__is_tool__ = True
        func.__tool_name__ = name or func.__name__
        func.__tool_desc__ = description or func.__doc__ or "No description provided."
        return func
    return decorator


class ToolRegistry:
    def __init__(self):
        self.tools: Dict[str, Dict[str, Any]] = {}
        self.executors: Dict[str, Callable] = {}
        # Isolated high-level context cache for the discovery layer
        self.skills_manifest: List[Dict[str, str]] = []

    def register_native_tool(self, func: Callable):
        """Registers a Python function decorated with @tool."""
        if not getattr(func, "__is_tool__", False):
            raise ValueError(f"Function {func.__name__} must be decorated with @tool")
            
        name = func.__tool_name__
        sig = inspect.signature(func)
        properties = {}
        required = []
        
        for param_name, param in sig.parameters.items():
            ptype = "string"
            if param.annotation == int or param.annotation == float:
                ptype = "number"
            elif param.annotation == bool:
                ptype = "boolean"
                
            properties[param_name] = {"type": ptype}
            if param.default == inspect.Parameter.empty:
                required.append(param_name)

        self.tools[name] = {
            "type": "function",
            "function": {
                "name": name,
                "description": func.__tool_desc__,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required
                }
            }
        }
        self.executors[name] = func

    def register_explicit_tool(self, schema: Dict[str, Any], executor: Callable):
        """Registers a complex workflow skill with an explicit schema template."""
        name = schema["name"]
        description = schema.get("description", "No description provided.")
        
        self.tools[name] = {"type": "function", "function": schema}
        self.executors[name] = executor
        
        # Populate discovery manifest tracking names and descriptions explicitly
        self.skills_manifest.append({
            "name": name,
            "description": description
        })

    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        return list(self.tools.values())

    def get_skills_context(self) -> List[Dict[str, str]]:
        """Returns the lightweight discovery name/description manifest of loaded skills."""
        return self.skills_manifest