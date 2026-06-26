# omnis_hermes/tools/executor.py
#
# FIX (bug #10): import path updated to use the single canonical ToolRegistry
# from tools.decorator (registry.py is retired).
#
import json
import inspect
from typing import Any

from tools.decorator import ToolRegistry
from skills.loader import SkillManager
from agent.conversation import Conversation


class ToolExecutor:
    def __init__(self, registry: ToolRegistry, skill_manager: SkillManager):
        self.registry = registry
        self.skill_manager = skill_manager

    async def execute_calls(self, tool_calls: Any, conversation: Conversation) -> None:
        """
        Dispatches a batch of tool calls from a single LLM turn.

        Resolution order:
          1. Primitive tools registered via @tool / register_native_tool
          2. Explicitly-registered skill schemas (register_explicit_tool)
          3. Filesystem-loaded skills from SkillManager
        Routes 1 and 2 share the same registry.executors dict; route 3 is the
        SkillManager fallback.
        """
        for tool_call in tool_calls:
            func_name = tool_call.function.name

            # ---- Parse arguments -------------------------------------------
            try:
                func_args = json.loads(tool_call.function.arguments)
            except json.JSONDecodeError:
                conversation.add_tool_result(
                    tool_call.id,
                    func_name,
                    "Error: Could not parse tool arguments as JSON.",
                )
                continue

            # ---- Resolve executor ------------------------------------------
            # Route 1 + 2: canonical ToolRegistry (covers both native tools
            # and explicitly registered skill schemas)
            executor_func = self.registry.executors.get(func_name)

            # Route 3: filesystem-loaded skills from SkillManager
            if not executor_func:
                executor_func = self.skill_manager.executors.get(func_name)

            # ---- Execute ---------------------------------------------------
            if not executor_func:
                result = f"Error: Tool '{func_name}' not found in registry or skill manager."
            else:
                try:
                    if inspect.iscoroutinefunction(executor_func):
                        result_data = await executor_func(**func_args)
                    else:
                        result_data = executor_func(**func_args)
                    result = str(result_data)
                except Exception as exc:
                    result = f"Execution error in '{func_name}': {exc}"

            conversation.add_tool_result(tool_call.id, func_name, result)