"""
AgentLoop API: Alternative Execution Path Endpoints

This module provides FastAPI endpoints for submitting tasks to the AgentLoop
engine, an alternative execution path to the LangGraph-based workflow.

API Overview
-----------
The AgentLoop API provides endpoints for:

    Task Management:
        - POST /agent-loop/tasks - Submit a new task
        - GET /agent-loop/tasks/{task_id}/result - Get task result

    Skills Management:
        - GET /agent-loop/skills - List available skills
        - POST /agent-loop/skills/{name}/load - Load skill content

    Tool Inspection:
        - GET /agent-loop/tools - List registered tools

Execution Modes
--------------
The AgentLoop provides an alternative execution path with different characteristics:

    LangGraph Path (Existing):
        - Complex state machine with multiple nodes
        - Rich state management with TypedDict
        - Structured output with Pydantic models
        - Sophisticated error handling and retries

    AgentLoop Path (New):
        - Simple iterative processing
        - Direct message-passing architecture
        - Dynamic tool registration
        - Skills-based progressive loading
        - Lower latency for simple tasks

Task Flow
---------
    1. Client POSTs message to /agent-loop/tasks
    2. Task is queued in Redis (key: agent_loop:queue)
    3. Worker picks up task and processes
    4. Result stored in Redis (key: agent_loop:results:{task_id})
    5. Client polls GET /agent-loop/tasks/{task_id}/result

Queue Format
-----------
Tasks are stored as JSON in the Redis queue:

    {
        "task_id": "uuid",
        "message": "User message",
        "session_id": "session-identifier",
        "context": {"instance_info": {...}}
    }

Results are stored as JSON:

    {
        "success": true,
        "result": "Agent response..."
    }
"""

import logging
from typing import Any

from fastapi import APIRouter, HTTPException

from redis_sre_agent.core.redis import get_redis_client

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/agent-loop/tasks", status_code=202)
async def create_agent_loop_task(
    message: str,
    session_id: str | None = None,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Submit a task to the AgentLoop engine.

    This endpoint queues a message for processing by the AgentLoop worker.
    The worker consumes messages from the Redis queue and processes them
    asynchronously. Results can be retrieved using the returned task_id.

    Request Body Parameters
    ----------------------
    message : str
        The user's message to process. This is the main input that
        the AgentLoop will process using available tools and skills.
    session_id : str | None, optional
        Session identifier for conversation continuity. If provided,
        messages are associated with this session for context in
        subsequent requests. Defaults to auto-generated ID.
    context : dict[str, Any] | None, optional
        Additional context such as Redis instance information. This
        is passed to the AgentLoop for enhanced responses:

            {
                "instance_info": {
                    "name": "production-redis",
                    "type": "redis_enterprise",
                    "environment": "production"
                }
            }

    Returns
    -------
    dict[str, Any]
        Response containing:
        - task_id: Unique identifier for polling
        - status: Task status ("queued")
        - execution_mode: Always "agent_loop"
        - message: Human-readable status message

    Example
    -------
        POST /api/v1/agent-loop/tasks
        {
            "message": "Analyze my Redis slowlog",
            "session_id": "analysis-session"
        }

        Response:
        {
            "task_id": "abc123-def456",
            "status": "queued",
            "execution_mode": "agent_loop",
            "message": "Task submitted to AgentLoop engine"
        }
    """
    import asyncio
    import json
    import uuid

    task_id = str(uuid.uuid4())

    try:
        redis_client = await get_redis_client()

        task_data = {
            "task_id": task_id,
            "message": message,
            "session_id": session_id or f"agent-loop-{task_id[:8]}",
            "context": context or {},
        }

        await redis_client.lpush("agent_loop:queue", json.dumps(task_data))

        logger.info(f"AgentLoop task queued: {task_id}")

        return {
            "task_id": task_id,
            "status": "queued",
            "execution_mode": "agent_loop",
            "message": "Task submitted to AgentLoop engine",
        }

    except Exception as e:
        logger.error(f"Failed to queue AgentLoop task: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/agent-loop/tasks/{task_id}/result")
async def get_agent_loop_result(task_id: str) -> dict[str, Any]:
    """
    Get the result of an AgentLoop task.

    This endpoint retrieves the processing result for a previously
    submitted task. Results are stored for 1 hour after completion.

    Path Parameters
    --------------
    task_id : str
        The unique identifier returned from the POST /agent-loop/tasks
        endpoint.

    Returns
    -------
    dict[str, Any]
        Response containing:
        - task_id: The requested task ID
        - status: "processing" or "completed"
        - result: Agent response (if completed)
        - message: Status message (if processing)

    Example
    -------
        GET /api/v1/agent-loop/tasks/abc123-def456

        Response (processing):
        {
            "task_id": "abc123-def456",
            "status": "processing",
            "message": "Task is still processing"
        }

        Response (completed):
        {
            "task_id": "abc123-def456",
            "status": "completed",
            "result": {
                "success": true,
                "result": "Analysis complete: Found 42 slow queries..."
            }
        }
    """
    import json

    try:
        redis_client = await get_redis_client()
        result_key = f"agent_loop:results:{task_id}"

        result = await redis_client.get(result_key)

        if not result:
            return {
                "task_id": task_id,
                "status": "processing",
                "message": "Task is still processing",
            }

        result_data = json.loads(result)

        await redis_client.delete(result_key)

        return {
            "task_id": task_id,
            "status": "completed",
            "result": result_data,
        }

    except Exception as e:
        logger.error(f"Failed to get AgentLoop result: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/agent-loop/skills")
async def list_agent_loop_skills() -> list[dict[str, str]]:
    """
    List available skills for AgentLoop.

    This endpoint returns all skills discovered in the workspace
    and built-in skills directories. Each skill includes its name,
    source (workspace or builtin), and file path.

    Returns
    -------
    list[dict[str, str]]
        List of skills with keys:
        - name: Skill directory name
        - source: "workspace" or "builtin"
        - path: Full path to SKILL.md file

    Example Response
    ---------------
        [
            {
                "name": "redis-memory",
                "source": "workspace",
                "path": "/workspace/skills/redis-memory/SKILL.md"
            },
            {
                "name": "slowlog-analysis",
                "source": "builtin",
                "path": "/opt/agent/skills/slowlog-analysis/SKILL.md"
            }
        ]
    """
    from pathlib import Path
    from redis_sre_agent.agent_loop.skills import SkillsLoader

    workspace = Path("/tmp/redis-sre-agent")
    loader = SkillsLoader(workspace)

    skills = loader.list_skills()

    return [
        {
            "name": s["name"],
            "source": s["source"],
            "path": s["path"],
        }
        for s in skills
    ]


@router.post("/agent-loop/skills/{skill_name}/load")
async def load_skill_for_context(skill_name: str) -> dict[str, Any]:
    """
    Load a skill's full content into context.

    This endpoint retrieves the complete content of a skill file,
    including frontmatter. The content can be provided to the
    AgentLoop for enhanced processing.

    Path Parameters
    --------------
    skill_name : str
        Name of the skill to load (directory name).

    Returns
    -------
    dict[str, Any]
        Response containing:
        - name: Skill name
        - content: Full SKILL.md content

    Raises
    ------
    HTTPException
        404 if the skill is not found.
    """
    from pathlib import Path
    from redis_sre_agent.agent_loop.skills import SkillsLoader

    workspace = Path("/tmp/redis-sre-agent")
    loader = SkillsLoader(workspace)

    content = loader.load_skill(skill_name)

    if not content:
        raise HTTPException(status_code=404, detail=f"Skill not found: {skill_name}")

    return {
        "name": skill_name,
        "content": content,
    }


@router.get("/agent-loop/tools")
async def list_agent_loop_tools() -> list[dict[str, Any]]:
    """
    List all registered tools in AgentLoop.

    This endpoint returns the OpenAI function schema definitions
    for all tools registered in the AgentLoop's ToolRegistry.

    Returns
    -------
    list[dict[str, Any]]
        List of tool definitions in OpenAI format, each containing:
        - type: Always "function"
        - function:
            - name: Tool name
            - description: Tool description
            - parameters: JSON Schema for parameters

    Example Response
    ---------------
        [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read the contents of a file",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {
                                "type": "string",
                                "description": "Path to the file"
                            }
                        },
                        "required": ["path"]
                    }
                }
            }
        ]
    """
    from redis_sre_agent.agent_loop.tools import ToolRegistry

    registry = ToolRegistry()

    return registry.get_definitions()
