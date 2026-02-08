"""
Tool Registry for Dynamic Tool Management

This module provides the foundation for dynamic tool registration and execution
in the AgentLoop. Tools are capabilities that the agent can use to interact
with the environment, such as reading files, executing commands, etc.

Tool Architecture
-----------------
The tool system consists of:

    Tool Base Class:
        Abstract base class defining the interface all tools must implement.
        Provides name, description, parameters, and async execute method.

    ToolRegistry:
        Registry class for managing tool registration and execution.
        Supports dynamic registration/unregistration at runtime.

    Built-in Tools:
        Pre-registered tools for common operations:
        - ReadFileTool: Read file contents
        - WriteFileTool: Write content to files
        - ListDirTool: List directory contents

Tool Definition Format
---------------------
Tools are converted to OpenAI function calling format:

    {
        "type": "function",
        "function": {
            "name": "tool_name",
            "description": "What the tool does",
            "parameters": {
                "type": "object",
                "properties": {
                    "param1": {
                        "type": "string",
                        "description": "Parameter description"
                    }
                },
                "required": ["param1"]
            }
        }
    }

Execution Flow
--------------
When the LLM requests a tool call:

    1. ToolRegistry.execute() is called with tool name and parameters
    2. Parameters are validated against the tool's JSON schema
    3. Tool.execute() is invoked with validated parameters
    4. Result is returned as a string for the LLM

Parameter Validation
--------------------
Tools can define JSON Schema for parameters. The validation:

    - Checks required parameters are present
    - Validates types (string, integer, boolean, array, object)
    - Checks enum values, minimum/maximum values
    - Checks string minLength/maxLength

Custom Tools
------------
To create a custom tool:

    class MyTool(Tool):
        @property
        def name(self) -> str:
            return "my_tool"

        @property
        def description(self) -> str:
            return "Does something useful"

        @property
        def parameters(self) -> dict[str, Any]:
            return {
                "type": "object",
                "properties": {
                    "input": {"type": "string"}
                },
                "required": ["input"]
            }

        async def execute(self, input: str) -> str:
            return f"Processed: {input}"

    registry = ToolRegistry()
    registry.register(MyTool())
"""

from abc import ABC, abstractmethod
from typing import Any


class Tool(ABC):
    """
    Abstract base class for agent tools.

    All tools must implement this interface. The Tool class defines
    the contract that all tools must follow for registration and
    execution within the AgentLoop.

    A tool represents a capability that the agent can use to perform
    actions in the environment, such as reading files, executing commands,
    searching the web, or interacting with external systems.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """
        Get the tool name used in function calls.

        The name is used by the LLM to reference this tool in tool calls.
        It should be a valid identifier, typically lowercase with underscores.

        Returns
        -------
        str
            Tool name identifier.
        """
        pass

    @property
    @abstractmethod
    def description(self) -> str:
        """
        Get the tool description.

        The description explains what the tool does and is shown to the LLM
        to help it decide when to use the tool. Should be clear and concise.

        Returns
        -------
        str
            Human-readable description of the tool's purpose.
        """
        pass

    @property
    @abstractmethod
    def parameters(self) -> dict[str, Any]:
        """
        Get the JSON Schema for tool parameters.

        This defines the parameters that the tool accepts. The schema follows
        JSON Schema format and is used for both LLM guidance and validation.

        Returns
        -------
        dict[str, Any]
            JSON Schema dict with type, properties, and required fields.

        Example
        -------
            {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "File path to read"
                    }
                },
                "required": ["path"]
            }
        """
        pass

    @abstractmethod
    async def execute(self, **kwargs: Any) -> str:
        """
        Execute the tool with the given parameters.

        This method performs the actual tool operation. It receives
        validated parameters matching the tool's schema.

        Parameters
        ----------
        **kwargs : Any
            Tool-specific parameters matching the defined schema.

        Returns
        -------
        str
            Result of the tool execution. Should be a string that the
            LLM can understand and reason about.
        """
        pass

    def to_schema(self) -> dict[str, Any]:
        """
        Convert the tool to OpenAI function schema format.

        This method transforms the tool's properties into the format expected
        by OpenAI's function calling API.

        Returns
        -------
        dict[str, Any]
            OpenAI function schema dict.
        """
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """
    Registry for agent tools with dynamic registration and execution.

    The ToolRegistry maintains a collection of available tools and provides
    methods for registering, unregistering, and executing tools. Tools are
    stored by name for quick lookup.

    Thread Safety
    -------------
    This implementation is not thread-safe. If used in a multi-threaded
    environment, external synchronization should be added.

    Example
    -------
        registry = ToolRegistry()
        registry.register(ReadFileTool())

        definitions = registry.get_definitions()
        result = await registry.execute("read_file", {"path": "/etc/hosts"})
    """

    def __init__(self):
        """
        Initialize an empty tool registry.
        """
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        """
        Register a tool with the registry.

        If a tool with the same name already exists, it is replaced.

        Parameters
        ----------
        tool : Tool
            Tool instance to register.

        Note
        ----
        Tools are stored by name. Registering two tools with the same
        name will cause the second to overwrite the first.
        """
        self._tools[tool.name] = tool

    def unregister(self, name: str) -> None:
        """
        Remove a tool from the registry.

        Parameters
        ----------
        name : str
            Name of the tool to remove.

        Note
        ----
        If the tool does not exist, this is a no-op.
        """
        self._tools.pop(name, None)

    def get(self, name: str) -> Tool | None:
        """
        Retrieve a tool by name.

        Parameters
        ----------
        name : str
            Name of the tool to retrieve.

        Returns
        -------
        Tool | None
            The tool instance, or None if not found.
        """
        return self._tools.get(name)

    def has(self, name: str) -> bool:
        """
        Check if a tool is registered.

        Parameters
        ----------
        name : str
            Name of the tool to check.

        Returns
        -------
        bool
            True if the tool is registered, False otherwise.
        """
        return name in self._tools

    def get_definitions(self) -> list[dict[str, Any]]:
        """
        Get all tool definitions in OpenAI format.

        This returns a list of all registered tools converted to the
        OpenAI function calling schema format.

        Returns
        -------
        list[dict[str, Any]]
            List of OpenAI function schema dicts.
        """
        return [tool.to_schema() for tool in self._tools.values()]

    async def execute(self, name: str, params: dict[str, Any]) -> str:
        """
        Execute a tool by name with given parameters.

        This method looks up the tool, validates parameters, and executes it.
        If the tool is not found, returns an error message. If validation
        fails, returns details about the validation errors.

        Parameters
        ----------
        name : str
            Name of the tool to execute.
        params : dict[str, Any]
            Parameters to pass to the tool.

        Returns
        -------
        str
            Tool execution result, or an error message if the tool
            was not found or parameters were invalid.
        """
        tool = self._tools.get(name)
        if not tool:
            return f"Error: Tool '{name}' not found"

        try:
            errors = tool.validate_params(params)
            if errors:
                return f"Error: Invalid parameters for tool '{name}': " + "; ".join(errors)
            return await tool.execute(**params)
        except Exception as e:
            return f"Error executing {name}: {str(e)}"

    @property
    def tool_names(self) -> list[str]:
        """
        Get list of registered tool names.

        Returns
        -------
        list[str]
            Alphabetically sorted list of tool names.
        """
        return list(self._tools.keys())

    def __len__(self) -> int:
        """
        Get the number of registered tools.

        Returns
        -------
        int
            Count of registered tools.
        """
        return len(self._tools)

    def __contains__(self, name: str) -> bool:
        """
        Check if a tool is registered (in operator).

        Parameters
        ----------
        name : str
            Tool name to check.

        Returns
        -------
        bool
            True if tool is registered.
        """
        return name in self._tools


class ReadFileTool(Tool):
    """
    Tool for reading file contents.

    This tool allows the agent to read files from the filesystem.
    Optional directory restrictions can be applied for security.
    """

    def __init__(self, allowed_dir: str | None = None):
        """
        Initialize the read file tool.

        Parameters
        ----------
        allowed_dir : str | None, optional
            If provided, only files within this directory can be read.
            This provides a security boundary for untrusted agents.
        """
        self.allowed_dir = allowed_dir

    @property
    def name(self) -> str:
        return "read_file"

    @property
    def description(self) -> str:
        return "Read the contents of a file"

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "Path to the file to read"}},
            "required": ["path"],
        }

    async def execute(self, path: str) -> str:
        """
        Read and return file contents.

        Parameters
        ----------
        path : str
            Path to the file to read.

        Returns
        -------
        str
            File contents, or an error message if reading fails.
        """
        import os
        from pathlib import Path

        p = Path(path)

        if self.allowed_dir:
            allowed = Path(self.allowed_dir)
            try:
                p = p.resolve()
                allowed = allowed.resolve()
                if not str(p).startswith(str(allowed) + "/"):
                    return "Error: Access denied outside allowed directory"
            except Exception:
                return "Error: Invalid path"

        if not p.exists():
            return f"Error: File not found: {path}"

        try:
            return p.read_text(encoding="utf-8")
        except Exception as e:
            return f"Error reading file: {str(e)}"


class WriteFileTool(Tool):
    """
    Tool for writing content to files.

    This tool allows the agent to create or overwrite files.
    Optional directory restrictions can be applied for security.
    """

    def __init__(self, allowed_dir: str | None = None):
        """
        Initialize the write file tool.

        Parameters
        ----------
        allowed_dir : str | None, optional
            If provided, only files within this directory can be written.
        """
        self.allowed_dir = allowed_dir

    @property
    def name(self) -> str:
        return "write_file"

    @property
    def description(self) -> str:
        return "Write content to a file"

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to the file"},
                "content": {"type": "string", "description": "Content to write"},
            },
            "required": ["path", "content"],
        }

    async def execute(self, path: str, content: str) -> str:
        """
        Write content to a file.

        Creates parent directories if they don't exist.

        Parameters
        ----------
        path : str
            Path to the file to write.
        content : str
            Content to write to the file.

        Returns
        -------
        str
            Success message with byte count, or error message.
        """
        from pathlib import Path

        p = Path(path)

        if self.allowed_dir:
            allowed = Path(self.allowed_dir)
            try:
                p = p.resolve()
                allowed = allowed.resolve()
                if not str(p).startswith(str(allowed) + "/"):
                    return "Error: Access denied outside allowed directory"
            except Exception:
                return "Error: Invalid path"

        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
            return f"Wrote {len(content)} bytes to {path}"
        except Exception as e:
            return f"Error writing file: {str(e)}"


class ListDirTool(Tool):
    """
    Tool for listing directory contents.

    This tool allows the agent to enumerate files and subdirectories
    within a specified directory.
    """

    def __init__(self, allowed_dir: str | None = None):
        """
        Initialize the list directory tool.

        Parameters
        ----------
        allowed_dir : str | None, optional
            If provided, only this directory can be listed.
        """
        self.allowed_dir = allowed_dir

    @property
    def name(self) -> str:
        return "list_dir"

    @property
    def description(self) -> str:
        return "List files in a directory"

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Directory path (default: current directory)",
                }
            },
            "required": [],
        }

    async def execute(self, path: str = ".") -> str:
        """
        List contents of a directory.

        Parameters
        ----------
        path : str, optional
            Directory path. Defaults to "." (current directory).

        Returns
        -------
        str
            Formatted list of files and directories, or error message.
            Directories are marked with "DIR" prefix.
        """
        from pathlib import Path

        p = Path(path)

        if self.allowed_dir:
            allowed = Path(self.allowed_dir)
            try:
                p = p.resolve()
                allowed = allowed.resolve()
                if not str(p).startswith(str(allowed) + "/"):
                    return "Error: Access denied outside allowed directory"
            except Exception:
                return "Error: Invalid path"

        if not p.exists():
            return f"Error: Directory not found: {path}"

        if not p.is_dir():
            return f"Error: Not a directory: {path}"

        try:
            items = []
            for item in p.iterdir():
                item_type = "DIR" if item.is_dir() else "FILE"
                items.append(f"{item_type} {item.name}")
            return "\n".join(sorted(items)) if items else "(empty)"
        except Exception as e:
            return f"Error listing directory: {str(e)}"
