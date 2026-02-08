"""
Skills Loader for Agent Capabilities

This module implements the skills system that extends the agent's capabilities
through markdown-based skill files. Skills provide the agent with specialized
knowledge and procedures for performing complex tasks.

Skills Architecture
-------------------
Skills are organized as directories containing a SKILL.md file:

    skills/
    ├── redis-analysis/
    │   └── SKILL.md
    ├── memory-debugging/
    │   └── SKILL.md
    └── troubleshooting/
        └── SKILL.md

Each SKILL.md file contains:
    1. YAML frontmatter with metadata (description, requirements, etc.)
    2. Markdown content explaining the skill

Progressive Loading
------------------
The skills system implements progressive loading to manage context size:

    Always-Loaded Skills:
        Skills marked with "always: true" in frontmatter are included in
        every system prompt. These are essential capabilities that the
        agent should always have access to.

    Available Skills:
        Other skills are summarized in the system prompt. The summary
        includes the skill name, description, and location. When the
        agent wants to use a skill, it reads the full SKILL.md file
        using the read_file tool.

Skill Metadata
--------------
The YAML frontmatter controls skill behavior:

    ---
    description: Analyze Redis memory usage patterns
    requires:
        bins: [redis-cli]
        env: [REDIS_HOST]
    always: false
    ---

    # Redis Memory Analysis

    This skill provides procedures for...

Attributes:
    description: Human-readable description of the skill
    requires: Dict with:
        bins: List of required CLI tools
        env: List of required environment variables
    always: Boolean, if true skill is always loaded in context
"""

import json
import os
import re
from pathlib import Path
from typing import Any


class SkillsLoader:
    """
    Loader for agent skills with progressive loading support.

    The SkillsLoader class manages skill discovery, loading, and metadata
    extraction. It supports skills from two sources:

        Workspace Skills:
            Located in {workspace}/skills/{skill-name}/SKILL.md
            These are user-defined or project-specific skills.

        Built-in Skills:
            Located in a configured builtin directory
            These are system-provided skills.

    The loader implements priority ordering where workspace skills take
    precedence over built-in skills with the same name.
    """

    def __init__(
        self,
        workspace: Path,
        builtin_skills_dir: Path | None = None,
    ):
        """
        Initialize the skills loader.

        Parameters
        ----------
        workspace : Path
            Workspace directory. Skills are loaded from
            {workspace}/skills/{skill-name}/SKILL.md
        builtin_skills_dir : Path | None, optional
            Directory containing built-in skills. If provided, skills
            are also loaded from {builtin_skills_dir}/{skill-name}/SKILL.md

        Directory Structure
        ------------------
        The loader expects the following structure:

            workspace/
            ├── skills/
            │   ├── skill-one/
            │   │   └── SKILL.md
            │   └── skill-two/
            │       └── SKILL.md

            builtin_skills_dir/  (if configured)
            ├── builtins/
            │   └── SKILL.md
        """
        self.workspace = Path(workspace)
        self.workspace_skills = self.workspace / "skills"
        self.builtin_skills = builtin_skills_dir

    def list_skills(self, filter_unavailable: bool = True) -> list[dict[str, str]]:
        """
        List all available skills.

        This method scans both workspace and built-in skills directories
        and returns a list of discovered skills with their metadata.

        Parameters
        ----------
        filter_unavailable : bool, optional
            If True, filter out skills whose requirements are not met.
            Requirements include CLI tools (bins) and environment variables
            (env). Defaults to True.

        Returns
        -------
        list[dict[str, str]]
            List of skill dictionaries, each containing:
            - name: Skill directory name
            - path: Full path to SKILL.md file
            - source: "workspace" or "builtin"

        Discovery Order
        ---------------
        Skills are discovered in the following order:
            1. Workspace skills (highest priority)
            2. Built-in skills (if configured)

        If a skill exists in both locations, only the workspace version
        is included.
        """
        skills = []

        if self.workspace_skills.exists():
            for skill_dir in self.workspace_skills.iterdir():
                if skill_dir.is_dir():
                    skill_file = skill_dir / "SKILL.md"
                    if skill_file.exists():
                        skills.append(
                            {"name": skill_dir.name, "path": str(skill_file), "source": "workspace"}
                        )

        if self.builtin_skills and self.builtin_skills.exists():
            for skill_dir in self.builtin_skills.iterdir():
                if skill_dir.is_dir():
                    skill_file = skill_dir / "SKILL.md"
                    if skill_file.exists() and not any(s["name"] == skill_dir.name for s in skills):
                        skills.append(
                            {"name": skill_dir.name, "path": str(skill_file), "source": "builtin"}
                        )

        if filter_unavailable:
            return [s for s in skills if self._check_requirements(self._get_skill_meta(s["name"]))]
        return skills

    def load_skill(self, name: str) -> str | None:
        """
        Load the full content of a skill.

        This method reads the SKILL.md file for the specified skill.
        Workspace skills take precedence over built-in skills.

        Parameters
        ----------
        name : str
            Skill name (directory name, not the file path).

        Returns
        -------
        str | None
            The complete content of the SKILL.md file, including
            frontmatter, or None if the skill is not found.

        Priority
        --------
        The skill is loaded with the following priority:
            1. {workspace}/skills/{name}/SKILL.md
            2. {builtin_skills_dir}/{name}/SKILL.md
        """
        workspace_skill = self.workspace_skills / name / "SKILL.md"
        if workspace_skill.exists():
            return workspace_skill.read_text(encoding="utf-8")

        if self.builtin_skills:
            builtin_skill = self.builtin_skills / name / "SKILL.md"
            if builtin_skill.exists():
                return builtin_skill.read_text(encoding="utf-8")

        return None

    def load_skills_for_context(self, skill_names: list[str]) -> str:
        """
        Load multiple skills for inclusion in the system prompt.

        This method is used for always-loaded skills. It concatenates
        the content of multiple skills into a single string formatted
        for the system prompt.

        Parameters
        ----------
        skill_names : list[str]
            List of skill names to load.

        Returns
        -------
        str
            Formatted string with skill content, or empty string if
            no skills are found. Format:

                ### Skill: {name}

                {content}

                ---

                ### Skill: {name}

                {content}
        """
        parts = []
        for name in skill_names:
            content = self.load_skill(name)
            if content:
                content = self._strip_frontmatter(content)
                parts.append(f"### Skill: {name}\n\n{content}")

        return "\n\n---\n\n".join(parts) if parts else ""

    def build_skills_summary(self) -> str:
        """
        Build a summary of all available skills.

        This summary is included in the system prompt to inform the agent
        of available skills. It includes the skill name, description, and
        location. Full content must be loaded separately using read_file.

        Returns
        -------
        str
            XML-formatted skills summary, or empty string if no skills:

                <skills>
                  <skill available="true">
                    <name>redis-memory</name>
                    <description>Analyze Redis memory usage</description>
                    <location>/workspace/skills/redis-memory/SKILL.md</location>
                  </skill>
                </skills>

        Progressive Loading
        -------------------
        This method implements progressive loading:
            1. Always-loaded skills are included fully (via load_skills_for_context)
            2. Other skills are summarized (this method)
            3. Agent reads full content using read_file when needed
        """
        all_skills = self.list_skills(filter_unavailable=False)
        if not all_skills:
            return ""

        def escape_xml(s: str) -> str:
            return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

        lines = ["<skills>"]
        for s in all_skills:
            name = escape_xml(s["name"])
            path = s["path"]
            desc = escape_xml(self._get_skill_description(s["name"]))
            skill_meta = self._get_skill_meta(s["name"])
            available = self._check_requirements(skill_meta)

            lines.append(f'  <skill available="{str(available).lower()}">')
            lines.append(f"    <name>{name}</name>")
            lines.append(f"    <description>{desc}</description>")
            lines.append(f"    <location>{path}</location>")

            if not available:
                missing = self._get_missing_requirements(skill_meta)
                if missing:
                    lines.append(f"    <requires>{escape_xml(missing)}</requires>")

            lines.append("  </skill>")
        lines.append("</skills>")

        return "\n".join(lines)

    def get_always_skills(self) -> list[str]:
        """
        Get list of skills marked for always loading.

        These are skills that should be included in every system prompt.
        They are identified by the "always: true" attribute in metadata.

        Returns
        -------
        list[str]
            List of skill names that should always be loaded.

        Example Metadata
        ---------------
            ---
            description: Essential Redis commands
            always: true
            ---
        """
        result = []
        for s in self.list_skills(filter_unavailable=True):
            meta = self.get_skill_metadata(s["name"])
            skill_meta = self._parse_skill_metadata(meta)
            if skill_meta.get("always"):
                result.append(s["name"])
        return result

    def get_skill_metadata(self, name: str) -> dict | None:
        """
        Extract metadata from a skill's frontmatter.

        This method parses the YAML frontmatter from the beginning of a
        SKILL.md file. The frontmatter is enclosed between --- markers.

        Parameters
        ----------
        name : str
            Skill name to retrieve metadata for.

        Returns
        -------
        dict | None
            Dictionary of metadata key-value pairs, or None if:
            - Skill not found
            - No frontmatter present
            - Parsing fails

        Example Frontmatter
        ------------------
            ---
            description: Analyze Redis performance
            requires:
                bins: [redis-cli]
                env: [REDIS_HOST]
            always: false
            ---

            # Redis Performance Analysis

            This skill provides...
        """
        content = self.load_skill(name)
        if not content:
            return None

        if content.startswith("---"):
            match = re.match(r"^---\n(.*?)\n---", content, re.DOTALL)
            if match:
                metadata = {}
                for line in match.group(1).split("\n"):
                    if ":" in line:
                        key, value = line.split(":", 1)
                        metadata[key.strip()] = value.strip().strip("\"'")
                return metadata

        return None

    def _get_skill_description(self, name: str) -> str:
        """
        Extract the description from skill metadata.

        Parameters
        ----------
        name : str
            Skill name.

        Returns
        -------
        str
            Description from metadata, or skill name if not found.
        """
        meta = self.get_skill_metadata(name)
        if meta and meta.get("description"):
            return meta["description"]
        return name

    def _get_skill_meta(self, name: str) -> dict:
        """
        Get the parsed metadata dictionary for a skill.

        Parameters
        ----------
        name : str
            Skill name.

        Returns
        -------
        dict
            Parsed metadata with types normalized:
            - requires.bins: List[str]
            - requires.env: List[str]
            - always: bool
        """
        meta = self.get_skill_metadata(name) or {}
        return self._parse_skill_metadata(meta)

    def _parse_skill_metadata(self, meta: dict) -> dict:
        """
        Parse metadata from frontmatter into structured format.

        Parameters
        ----------
        meta : dict
            Raw metadata dictionary from frontmatter parsing.

        Returns
        -------
        dict
            Structured metadata with normalized types:
            - requires.bins: List of required CLI tools
            - requires.env: List of required environment variables
            - always: Boolean indicating if skill is always loaded
            - description: Human-readable description
        """
        result = {}

        if "requires" in meta:
            try:
                result["requires"] = json.loads(meta["requires"])
            except (json.JSONDecodeError, TypeError):
                result["requires"] = {}

        if "always" in meta:
            result["always"] = meta["always"].lower() == "true"

        if "description" in meta:
            result["description"] = meta["description"]

        return result

    def _check_requirements(self, skill_meta: dict) -> bool:
        """
        Check if skill requirements are satisfied.

        A skill may require:
            - CLI tools (bins): Checked via shutil.which()
            - Environment variables (env): Checked via os.environ

        Parameters
        ----------
        skill_meta : dict
            Skill metadata containing requirements.

        Returns
        -------
        bool
            True if all requirements are met, False otherwise.
        """
        requires = skill_meta.get("requires", {})

        import shutil

        for bin_tool in requires.get("bins", []):
            if not shutil.which(bin_tool):
                return False

        for env_var in requires.get("env", []):
            if not os.environ.get(env_var):
                return False

        return True

    def _get_missing_requirements(self, skill_meta: dict) -> str:
        """
        Generate a human-readable description of missing requirements.

        Parameters
        ----------
        skill_meta : dict
            Skill metadata containing requirements.

        Returns
        -------
        str
            Comma-separated description of missing requirements:
            "CLI: redis-cli, ENV: REDIS_HOST"
        """
        missing = []
        requires = skill_meta.get("requires", {})

        import shutil

        for b in requires.get("bins", []):
            if not shutil.which(b):
                missing.append(f"CLI: {b}")

        for env in requires.get("env", []):
            if not os.environ.get(env):
                missing.append(f"ENV: {env}")

        return ", ".join(missing)

    def _strip_frontmatter(self, content: str) -> str:
        """
        Remove YAML frontmatter from skill content.

        The frontmatter is enclosed between --- markers at the start
        of the file. This method removes it to get clean markdown content.

        Parameters
        ----------
        content : str
            Full skill content including frontmatter.

        Returns
        -------
        str
            Content with frontmatter removed.

        Example
        -------
            Input:
                ---
                description: A skill
                ---

                # Skill Content

            Output:
                # Skill Content
        """
        if content.startswith("---"):
            match = re.match(r"^---\n.*?\n---\n", content, re.DOTALL)
            if match:
                return content[match.end() :].strip()
        return content
