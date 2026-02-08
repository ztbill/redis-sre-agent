"""
Agent Loop: Alternative Lightweight Processing Engine

This module provides a message-driven agent loop that serves as an alternative
execution path to the LangGraph-based workflow. The AgentLoop implements a
simpler, more direct approach to agent-based task processing.

Architecture Overview
--------------------
The AgentLoop follows a message-passing architecture where:

    1. Messages are consumed from a Redis queue (agent_loop:queue)
    2. Each message triggers a multi-turn conversation with the LLM
    3. Tool calls are executed through the ToolRegistry
    4. Results are accumulated until no more tool calls or max_iterations reached
    5. Session state is persisted to disk for conversation continuity

Comparison with LangGraph
--------------------------
Unlike the LangGraph workflow which uses a complex state machine with multiple
node types (agent_node, tool_node, reasoning_node, reduce_node), the AgentLoop
uses a straightforward iterative approach:

    LangGraph: StateGraph -> Nodes -> Edges -> Checkpoints
    AgentLoop: Message -> Loop -> Tools -> Response

The AgentLoop is preferable when:
    - Simpler task processing is needed
    - Dynamic tool registration is required
    - Skills-based progressive loading is desired
    - Lower latency is important
"""

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class AgentLoop:
    """
    Lightweight agent loop for processing messages.

    The AgentLoop class implements the core processing engine for the alternative
    execution path. It manages the complete lifecycle of message processing:

        Initialization:
            - Sets up workspace directory for file operations
            - Initializes ContextBuilder for prompt construction
            - Creates SessionManager for conversation history
            - Instantiates ToolRegistry for dynamic tool management

        Processing Flow:
            1. Consume message from Redis queue
            2. Retrieve or create session for conversation continuity
            3. Build initial messages with system prompt and history
            4. Enter iteration loop:
               a. Call LLM with current messages and available tools
               b. If tool calls present, execute each tool
               c. Add tool results to message history
               d. Repeat until no more tool calls or max_iterations reached
            5. Save final response to session
            6. Return response to caller

    Attributes
    ----------
    workspace : Path
        Base directory for file operations and session storage
    model : str | None
        LLM model identifier for text generation
    max_iterations : int
        Maximum number of tool calling iterations per message
    context : ContextBuilder
        Builds system prompts from bootstrap files and skills
    sessions : SessionManager
        Manages conversation history and persistence
    tools : ToolRegistry
        Registry of available tools for execution

    Example
    -------
        loop = AgentLoop(
            workspace=Path("/tmp/agent"),
            model="gpt-4",
            max_iterations=20,
        )

        response = await loop.process_direct(
            content="Analyze the Redis slowlog",
            session_id="analysis-123",
        )
    """

    def __init__(
        self,
        workspace: Path | None = None,
        model: str | None = None,
        max_iterations: int = 20,
        redis_client: Any | None = None,
    ):
        """
        Initialize the AgentLoop instance.

        This constructor sets up all required components for message processing.
        The workspace directory is created if it does not exist.

        Parameters
        ----------
        workspace : Path | None, optional
            Base directory for file operations, session storage, and skills.
            Defaults to Path("/tmp/redis-sre-agent")
        model : str | None, optional
            LLM model identifier. If not provided, uses the default model
            from the LLM configuration.
        max_iterations : int, optional
            Maximum number of tool calling iterations per message. This
            prevents infinite loops when the LLM keeps requesting tools.
            Defaults to 20.
        redis_client : Any | None, optional
            Pre-configured Redis client for message queue operations.
            If not provided, a new client is created on demand.

        Internal Components
        ------------------
        context : ContextBuilder
            Constructs system prompts from bootstrap files (AGENTS.md, SOUL.md,
            USER.md, TOOLS.md, IDENTITY.md) and available skills.
        sessions : SessionManager
            Manages conversation sessions with Redis-backed persistence.
            Each session stores message history in JSON format.
        tools : ToolRegistry
            Registry for dynamically registered tools. Tools are converted
            to OpenAI function schema format for LLM tool calling.
        """
        from redis_sre_agent.agent_loop.context import ContextBuilder
        from redis_sre_agent.agent_loop.tools import ToolRegistry
        from redis_sre_agent.agent_loop.session import SessionManager

        self.workspace = workspace or Path("/tmp/redis-sre-agent")
        self.model = model
        self.max_iterations = max_iterations
        self.redis_client = redis_client

        self.context = ContextBuilder(self.workspace)
        self.sessions = SessionManager(self.workspace, redis_client=redis_client)
        self.tools = ToolRegistry()

        self._running = False

    async def start(self) -> None:
        """
        Start the agent loop's message processing cycle.

        This method begins an infinite async loop that continuously consumes
        messages from the Redis queue and processes them. The loop runs until
        stop() is called or an unrecoverable error occurs.

        Processing Loop
        ----------------
        The loop uses asyncio.wait_for with a 1-second timeout to periodically
        check for shutdown signals. On each iteration:

            1. Attempt to consume a message from Redis (blocking with timeout)
            2. If a message is received, process it via _process_message()
            3. Handle any exceptions and continue
            4. On timeout, simply continue the loop

        Note
        ----
        This method is blocking and should be run in an async context.
        Use stop() from another task to gracefully shutdown.
        """
        self._running = True
        logger.info("Agent loop started")

        while self._running:
            try:
                msg = await asyncio.wait_for(self._consume_message(), timeout=1.0)
                if msg:
                    await self._process_message(msg)
            except asyncio.TimeoutError:
                continue

    def stop(self) -> None:
        """
        Signal the agent loop to stop processing.

        This method sets the internal _running flag to False, which causes
        the next iteration of the start() loop to exit gracefully. There is
        no blocking wait for current operations to complete.
        """
        self._running = False
        logger.info("Agent loop stopping")

    async def _consume_message(self) -> dict | None:
        """
        Consume a single message from the Redis queue.

        This method uses BLPOP (blocking left pop) to efficiently wait for
        messages without busy-waiting. The queue key is "agent_loop:queue".

        Queue Message Format
        -------------------
        Messages in the queue are JSON-encoded dictionaries with keys:

            {
                "task_id": "uuid",
                "message": "User message content",
                "session_id": "session identifier",
                "context": {...}
            }

        Returns
        -------
        dict | None
            The deserialized message dictionary, or None if the queue
            is empty or an error occurred.

        Raises
        ------
        Exception
            Any Redis-related exceptions are caught and logged. The method
            returns None on error to allow the processing loop to continue.
        """
        try:
            from redis_sre_agent.core.redis import get_redis_client

            client = self.redis_client or get_redis_client()
            result = await client.blpop("agent_loop:queue", timeout=1)
            if result:
                _, data = result
                return json.loads(data)
        except Exception as e:
            logger.debug(f"No message in queue: {e}")
        return None

    async def _process_message(self, msg: dict) -> str:
        """
        Process a single message through the agent loop.

        This is the core processing method that implements the multi-turn
        conversation logic. It manages the complete lifecycle of responding
        to a user message.

        Processing Steps
        ----------------
        1. Extract message content and metadata from the input dict
        2. Retrieve or create a session for conversation continuity
        3. Build initial message list with system prompt and history
        4. Enter the iteration loop:
           a. Call LLM with current messages and available tools
           b. If LLM returns tool calls:
              - Add assistant message with tool calls to history
              - Execute each tool via ToolRegistry
              - Add tool results to history
           c. If no tool calls, store final response and exit loop
        5. Save the conversation to the session
        6. Return the final response

        Tool Calling Flow
        -----------------
        The LLM response may contain tool calls in OpenAI format:

            {
                "content": "Let me check that...",
                "tool_calls": [
                    {
                        "id": "call_123",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": "{\"path\": \"/etc/redis.conf\"}"
                        }
                    }
                ]
            }

        Each tool call is executed asynchronously, and results are added
        to the message history as tool role messages.

        Parameters
        ----------
        msg : dict
            Message dictionary containing:
            - content: The user's message text
            - session_id: Conversation session identifier
            - channel: Source channel (e.g., "api", "cli")

        Returns
        -------
        str
            The agent's final response text. If max_iterations is reached
            without tool completion, returns "Processing complete."
        """
        content = msg.get("content", "")
        session_id = msg.get("session_id", "default")
        channel = msg.get("channel", "api")

        logger.info(f"Processing message: {content[:80]}...")

        session = self.sessions.get_or_create(session_id)

        messages = self.context.build_messages(
            history=session.get_history(),
            current_message=content,
        )

        iteration = 0
        final_content = None

        while iteration < self.max_iterations:
            iteration += 1

            response = await self._call_llm(
                messages=messages,
                tools=self.tools.get_definitions(),
            )

            if response.get("tool_calls"):
                tool_call_dicts = response["tool_calls"]
                messages = self.context.add_assistant_message(
                    messages, response.get("content", ""), tool_call_dicts
                )

                for tool_call in tool_call_dicts:
                    tool_name = tool_call["function"]["name"]
                    args = json.loads(tool_call["function"]["arguments"])
                    logger.info(f"Tool call: {tool_name}({json.dumps(args)[:200]})")

                    result = await self.tools.execute(tool_name, args)
                    messages = self.context.add_tool_result(
                        messages, tool_call["id"], tool_name, result
                    )
            else:
                final_content = response.get("content", "")
                break

        if final_content is None:
            final_content = "Processing complete."

        session.add_message("user", content)
        session.add_message("assistant", final_content)
        self.sessions.save(session)

        return final_content

    async def _call_llm(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """
        Invoke the LLM with the given messages and available tools.

        This method creates an LLM instance using the application's configuration
        and invokes it with the provided message history. The LLM response
        is normalized to a consistent dictionary format.

        LLM Integration
        ---------------
        The LLM is created using create_llm() from the core llm_helpers module.
        This respects the application's configuration for model selection,
        API keys, and other settings.

        Tool Definition Format
        ----------------------
        Tools are provided to the LLM in OpenAI function calling format:

            [
                {
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "description": "Read file contents",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "path": {
                                    "type": "string",
                                    "description": "File path"
                                }
                            },
                            "required": ["path"]
                        }
                    }
                }
            ]

        Response Format
        ---------------
        The LLM response is converted to a normalized dictionary:

            {
                "content": "LLM text response",
                "tool_calls": [
                    {
                        "id": "call_id",
                        "type": "function",
                        "function": {
                            "name": "tool_name",
                            "arguments": "{\"param\": \"value\"}"
                        }
                    }
                ]
            }

        Parameters
        ----------
        messages : list[dict[str, Any]]
            Message history in OpenAI format, including system prompts,
            conversation history, and tool results.
        tools : list[dict[str, Any]] | None
            Available tool definitions in OpenAI function format.
            If None or empty, the LLM will not make tool calls.

        Returns
        -------
        dict[str, Any]
            Normalized response dictionary with content and tool_calls.
        """
        from redis_sre_agent.core.llm_helpers import create_llm

        llm = create_llm()
        if not self.model:
            self.model = getattr(llm, "model_name", "gpt-4")

        response = await llm.ainvoke(messages)

        result = {
            "content": getattr(response, "content", str(response)),
            "tool_calls": [],
        }

        if hasattr(response, "tool_calls") and response.tool_calls:
            for tc in response.tool_calls:
                result["tool_calls"].append(
                    {
                        "id": tc.get("id", ""),
                        "type": "function",
                        "function": {
                            "name": tc.get("name", ""),
                            "arguments": json.dumps(tc.get("args", {})),
                        },
                    }
                )

        return result

    async def process_direct(
        self,
        content: str,
        session_id: str = "direct",
        channel: str = "api",
    ) -> str:
        """
        Process a message directly without using the queue.

        This convenience method allows immediate message processing without
        going through the Redis queue. It is useful for API endpoints
        and testing scenarios.

        Unlike start() which runs a continuous loop, this method processes
        a single message and returns immediately.

        Parameters
        ----------
        content : str
            The user's message content to process.
        session_id : str, optional
            Session identifier for conversation continuity. Messages with
            the same session_id share conversation history. Defaults to "direct".
        channel : str, optional
            Source channel identifier for context. Defaults to "api".

        Returns
        -------
        str
            The agent's response text.

        Example
        -------
            response = await loop.process_direct(
                content="What is the Redis memory usage?",
                session_id="user-123",
            )
        """
        msg = {
            "content": content,
            "session_id": session_id,
            "channel": channel,
        }
        return await self._process_message(msg)
