# mini_agent/tools/registry.py
import inspect
from typing import Dict, Any, List, Callable

def tool(name: str = None, description: str = None) -> Callable:
    """Decorator for low-level primitive tools."""
    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        func.__is_tool__ = True
        func.__tool_name__ = name or func.__name__
        func.__tool_desc__ = description or func.__doc__ or "No description."
        return func
    return decorator

class ToolRegistry:
    def __init__(self):
        self.tools: Dict[str, Dict[str, Any]] = {}
        self.executors: Dict[str, Callable] = {}

    def register_tool(self, func: Callable):
        if not getattr(func, "__is_tool__", False):
            raise ValueError(f"Function {func.__name__} must use @tool")
            
        name = func.__tool_name__
        sig = inspect.signature(func)
        properties = {}
        required = []
        
        for p_name, param in sig.parameters.items():
            ptype = "string"
            if param.annotation in (int, float):
                ptype = "number"
            elif param.annotation == bool:
                ptype = "boolean"
            properties[p_name] = {"type": ptype}
            if param.default == inspect.Parameter.empty:
                required.append(p_name)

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
                    "additionalProperties": False
                }
            }
        }
        self.executors[name] = func

    def get_schemas(self) -> List[Dict[str, Any]]:
        return list(self.tools.values())