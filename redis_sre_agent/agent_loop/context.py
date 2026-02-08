"""
Context Builder for Assembling Agent Prompts

This module provides the ContextBuilder class that constructs the complete
context (system prompt + messages) for agent interactions. It assembles
bootstrap files, memory, skills, and conversation history into coherent
prompts for the LLM.

Prompt Assembly Process
----------------------
The ContextBuilder creates the system prompt from multiple sources:

    Bootstrap Files:
        Core configuration files loaded from the workspace:
        - AGENTS.md: Agent configuration and capabilities
        - SOUL.md: Agent personality and values
        - USER.md: User preferences and context
        - TOOLS.md: Tool documentation
        - IDENTITY.md: Agent identity and purpose

    Skills Context:
        Skills are loaded through progressive loading:
        - Always-loaded skills are included in full
        - Available skills are summarized with metadata

    Instance Context:
        When provided, additional Redis instance information is
        included for targeted assistance.

Message Building
---------------
The build_messages method assembles the complete message list for LLM calls:

    [
        {"role": "system", "content": "..."},
        ...history_messages,
        {"role": "user", "content": "..."}
    ]

Each message follows OpenAI's message format with role and content fields.
Tool calls and results are added as separate message types during processing.
"""

from pathlib import Path
from typing import Any


class ContextBuilder:
    """
    Builds context (system prompt + messages) for the agent.

    The ContextBuilder is responsible for constructing the complete context
    that the agent uses for reasoning and response generation. It combines
    multiple information sources into a coherent system prompt and builds
    the message list for LLM interactions.

    Bootstrap Files
    ---------------
    Bootstrap files are loaded from the workspace and included in order:

        BOOTSTRAP_FILES = ["AGENTS.md", "SOUL.md", "USER.md", "TOOLS.md", "IDENITY.md"]

    Each file is wrapped with its filename as a section header.

    Skills Integration
    ------------------
    Skills are integrated through the SkillsLoader:

        - Always-loaded skills: Included verbatim in system prompt
        - Available skills: Summarized in XML format with descriptions

    The agent can read full skill content using the read_file tool when needed.
    """

    BOOTSTRAP_FILES = ["AGENTS.md", "SOUL.md", "USER.md", "TOOLS.md", "IDENTITY.md"]

    def __init__(self, workspace: Path):
        """
        Initialize the context builder.

        Parameters
        ----------
        workspace : Path
            Workspace directory. Bootstrap files are loaded from here,
            and skills are loaded from {workspace}/skills/.

        Note
        ----
        The workspace is created if it does not exist when bootstrap
        files or skills are accessed.
        """
        self.workspace = Path(workspace)
        self.skills_loader = None

    def _get_skills_loader(self):
        """
        Lazy initialize the skills loader.

        The skills loader is created on first access to avoid circular
        imports and unnecessary initialization.

        Returns
        -------
        SkillsLoader
            Initialized skills loader instance.
        """
        if self.skills_loader is None:
            from redis_sre_agent.agent_loop.skills import SkillsLoader

            self.skills_loader = SkillsLoader(self.workspace)
        return self.skills_loader

    def build_system_prompt(
        self,
        skill_names: list[str] | None = None,
        additional_context: dict[str, Any] | None = None,
    ) -> str:
        """
        Build the complete system prompt from all sources.

        This method constructs the system prompt by combining:

            1. Core identity section with agent information
            2. Bootstrap file contents
            3. Active skills (always-loaded)
            4. Skills summary (for progressive loading)

        Parameters
        ----------
        skill_names : list[str] | None, optional
            Explicit list of skills to include. If None, uses
            always-loaded skills from SkillsLoader.
        additional_context : dict[str, Any] | None, optional
            Additional context such as Redis instance information.

        Returns
        -------
        str
            Complete system prompt string.

        Prompt Structure
        ---------------
        The prompt is structured as:

            # Redis SRE Agent

            [Current Time and Workspace Info]

            ---

            ## AGENTS.md
            [Content]

            ## SOUL.md
            [Content]

            ...

            ---

            # Active Skills

            [Always-loaded skills content]

            ---

            # Skills

            <skills>
            [Skill summaries for progressive loading]
            </skills>
        """
        parts = []

        parts.append(self._get_identity(additional_context))

        bootstrap = self._load_bootstrap_files()
        if bootstrap:
            parts.append(bootstrap)

        skills = self._get_skills_loader()
        always_skills = skills.get_always_skills()
        if always_skills:
            always_content = skills.load_skills_for_context(always_skills)
            if always_content:
                parts.append(f"# Active Skills\n\n{always_content}")

        skills_summary = skills.build_skills_summary()
        if skills_summary:
            parts.append(f"# Skills\n\n{skills_summary}")

        return "\n\n---\n\n".join(parts)

    def _get_identity(self, additional_context: dict[str, Any] | None = None) -> str:
        """
        Generate the core identity section of the system prompt.

        The identity section establishes the agent's purpose, current
        context, and basic capabilities.

        Parameters
        ----------
        additional_context : dict[str, Any] | None, optional
            Additional context such as:
            - instance_info: Redis instance details

        Returns
        -------
        str
            Identity section text.
        """
        import datetime

        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M (%A)")
        workspace_path = str(self.workspace.expanduser().resolve())

        identity = f"""# Redis SRE Agent

You are a helpful AI assistant specialized in Redis operations and site reliability engineering.

## Current Time
{now}

## Workspace
Your workspace is at: {workspace_path}
"""

        if additional_context:
            if "instance_info" in additional_context:
                info = additional_context["instance_info"]
                identity += f"\n## Current Instance\n"
                identity += f"- Name: {info.get('name', 'Unknown')}\n"
                identity += f"- Type: {info.get('type', 'Unknown')}\n"
                identity += f"- Environment: {info.get('environment', 'Unknown')}\n"

        return identity

    def _load_bootstrap_files(self) -> str:
        """
        Load all bootstrap files from the workspace.

        Bootstrap files are concatenated with section headers. Only
        existing files are included.

        Returns
        -------
        str
            Concatenated bootstrap file contents, or empty string
            if no bootstrap files exist.
        """
        parts = []

        for filename in self.BOOTSTRAP_FILES:
            file_path = self.workspace / filename
            if file_path.exists():
                content = file_path.read_text(encoding="utf-8")
                parts.append(f"## {filename}\n\n{content}")

        return "\n\n".join(parts) if parts else ""

    def build_messages(
        self,
        history: list[dict[str, Any]],
        current_message: str,
        skill_names: list[str] | None = None,
        additional_context: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Build the complete message list for an LLM call.

        This method assembles the full message list including:

            1. System prompt (with skills and bootstrap files)
            2. Conversation history
            3. Current user message

        Parameters
        ----------
        history : list[dict[str, Any]]
            Previous conversation messages in OpenAI format.
        current_message : str
            The new user message to process.
        skill_names : list[str] | None, optional
            Explicit list of skills to include in system prompt.
        additional_context : dict[str, Any] | None, optional
            Additional context for the system prompt.

        Returns
        -------
        list[dict[str, Any]]
            Complete message list for LLM invocation.

        Message Format
        --------------
        Messages follow OpenAI's format:

            [
                {"role": "system", "content": "..."},
                {"role": "user", "content": "..."},
                {"role": "assistant", "content": "...", "tool_calls": [...]},
                {"role": "tool", "tool_call_id": "...", "name": "...", "content": "..."}
            ]
        """
        messages = []

        system_prompt = self.build_system_prompt(
            skill_names=skill_names,
            additional_context=additional_context,
        )
        messages.append({"role": "system", "content": system_prompt})

        messages.extend(history)

        messages.append({"role": "user", "content": current_message})

        return messages

    def add_tool_result(
        self,
        messages: list[dict[str, Any]],
        tool_call_id: str,
        tool_name: str,
        result: str,
    ) -> list[dict[str, Any]]:
        """
        Add a tool result to the message list.

        After executing a tool, the result is added as a tool role message.
        This maintains the conversation structure for the LLM.

        Parameters
        ----------
        messages : list[dict[str, Any]]
            Current message list.
        tool_call_id : str
            ID matching the original tool call from the assistant.
        tool_name : str
            Name of the executed tool.
        result : str
            Tool execution result string.

        Returns
        -------
        list[dict[str, Any]]
            Updated message list with tool result appended.

        Message Format
        --------------
            {
                "role": "tool",
                "tool_call_id": "call_abc123",
                "name": "read_file",
                "content": "File contents..."
            }
        """
        messages.append(
            {"role": "tool", "tool_call_id": tool_call_id, "name": tool_name, "content": result}
        )
        return messages

    def add_assistant_message(
        self,
        messages: list[dict[str, Any]],
        content: str | None,
        tool_calls: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Add an assistant message to the message list.

        This is used when the LLM responds with text and/or tool calls.

        Parameters
        ----------
        messages : list[dict[str, Any]]
            Current message list.
        content : str | None
            Assistant's text response. May be empty if only tool calls.
        tool_calls : list[dict[str, Any]] | None, optional
            List of tool calls requested by the assistant.

        Returns
        -------
        list[dict[str, Any]]
            Updated message list with assistant message appended.

        Message Format
        --------------
            {
                "role": "assistant",
                "content": "Let me check that file...",
                "tool_calls": [
                    {
                        "id": "call_abc123",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": "{\"path\": \"/etc/hosts\"}"
                        }
                    }
                ]
            }
        """
        msg: dict[str, Any] = {"role": "assistant", "content": content or ""}

        if tool_calls:
            msg["tool_calls"] = tool_calls

        messages.append(msg)
        return messages
