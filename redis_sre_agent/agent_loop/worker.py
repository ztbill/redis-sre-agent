"""Background worker for AgentLoop task processing.

Runs as a separate async process to consume messages from the Redis queue
and process them through the AgentLoop engine.
"""

import asyncio
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class AgentLoopWorker:
    """Background worker for processing AgentLoop tasks."""

    def __init__(
        self,
        workspace: Path | None = None,
        max_iterations: int = 20,
    ):
        """
        Initialize the worker.

        Args:
            workspace: Workspace directory
            max_iterations: Maximum iterations per task
        """
        self.workspace = workspace or Path("/tmp/redis-sre-agent")
        self.max_iterations = max_iterations
        self._running = False
        self._agent_loop = None

    async def start(self) -> None:
        """Start the worker."""
        from redis_sre_agent.agent_loop import AgentLoop
        from redis_sre_agent.core.redis import get_redis_client

        self._running = True
        logger.info("AgentLoop worker starting...")

        redis_client = await get_redis_client()

        self._agent_loop = AgentLoop(
            workspace=self.workspace,
            max_iterations=self.max_iterations,
            redis_client=redis_client,
        )

        await self._register_tools(self._agent_loop)

        while self._running:
            try:
                result = await redis_client.blpop("agent_loop:queue", timeout=1)
                if result:
                    _, data = result
                    task_data = json.loads(data)
                    await self._process_task(task_data)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error processing task: {e}")

        logger.info("AgentLoop worker stopped")

    async def _register_tools(self, agent_loop) -> None:
        """Register default tools."""
        from redis_sre_agent.agent_loop.tools import (
            ReadFileTool,
            WriteFileTool,
            ListDirTool,
        )

        agent_loop.tools.register(ReadFileTool())
        agent_loop.tools.register(WriteFileTool())
        agent_loop.tools.register(ListDirTool())

    async def _process_task(self, task_data: dict) -> None:
        """
        Process a single task.

        Args:
            task_data: Task data dict
        """
        task_id = task_data.get("task_id", "unknown")
        message = task_data.get("message", "")
        session_id = task_data.get("session_id", f"agent-loop-{task_id[:8]}")
        context = task_data.get("context", {})

        logger.info(f"Processing task {task_id}: {message[:80]}...")

        try:
            result = await self._agent_loop.process_direct(
                content=message,
                session_id=session_id,
            )

            await self._save_result(task_id, result)

            logger.info(f"Task {task_id} completed: {result[:80]}...")

        except Exception as e:
            logger.error(f"Task {task_id} failed: {e}")
            await self._save_result(task_id, f"Error: {str(e)}", success=False)

    async def _save_result(
        self,
        task_id: str,
        result: str,
        success: bool = True,
    ) -> None:
        """Save task result to Redis."""
        from redis_sre_agent.core.redis import get_redis_client

        redis_client = await get_redis_client()
        result_key = f"agent_loop:results:{task_id}"

        result_data = {
            "success": success,
            "result": result,
        }

        await redis_client.setex(result_key, 3600, json.dumps(result_data))

    def stop(self) -> None:
        """Stop the worker."""
        self._running = False


async def run_worker(workspace: Path | None = None) -> None:
    """Run the agent loop worker."""
    worker = AgentLoopWorker(workspace=workspace)
    await worker.start()


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO)

    workspace = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    asyncio.run(run_worker(workspace))
