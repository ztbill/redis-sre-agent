"""Agent Loop: Alternative agent execution path with Skills and dynamic tool registry.

This module provides a lightweight, message-driven agent loop that serves as an
alternative to the LangGraph-based workflow. It offers:
- Dynamic tool registration and execution
- Skills-based progressive loading
- Session-based conversation management
- Async message processing loop
"""

from .loop import AgentLoop
from .skills import SkillsLoader, SkillsLoader as SkillsLoaderBase
from .tools import ToolRegistry, ToolRegistry as ToolRegistryBase
from .context import ContextBuilder

__all__ = [
    "AgentLoop",
    "SkillsLoader",
    "SkillsLoaderBase",
    "ToolRegistry",
    "ToolRegistryBase",
    "ContextBuilder",
]
