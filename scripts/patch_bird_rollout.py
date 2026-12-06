"""Prevent reused vLLM engine IDs and outstanding work across hybrid sleep."""
from pathlib import Path
import sys
import sysconfig

site = Path(sysconfig.get_paths()["purelib"])
server = site / "verl/workers/rollout/vllm_rollout/vllm_async_server.py"
core = site / "vllm/v1/engine/core.py"

def replace_once(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f"Incompatible pinned rollout source at {before!r}")
    return text.replace(before, after, 1)

core_text = replace_once(
    core.read_text(),
    "    def reset_prefix_cache(self):\n        self.scheduler.reset_prefix_cache()",
    "    def reset_prefix_cache(self):\n        return self.scheduler.reset_prefix_cache()",
)
server_text = replace_once(server.read_text(), "import os\n", "import os\nfrom uuid import uuid4\n")
server_text = replace_once(
    server_text,
    """        generator = self.engine.generate(
            prompt=prompt, sampling_params=sampling_params, request_id=request_id, lora_request=lora_request
        )""",
    """        # The agent's request ID is a sticky rollout route, not a generation ID.
        # An asynchronously delivered stop-string abort must never hit the next turn.
        engine_request_id = f"{request_id}-{uuid4().hex}"
        generator = self.engine.generate(
            prompt=prompt, sampling_params=sampling_params,
            request_id=engine_request_id, lora_request=lora_request,
        )""",
)
server_text = replace_once(
    server_text,
    "        assert final_res is not None\n",
    """        assert final_res is not None
        # Send an explicit abort even if the front end already emitted a final
        # output for a stop string. The request ID is unique to this generation.
        await self.engine.engine_core.abort_requests_async([engine_request_id])
""",
)
server_text = replace_once(
    server_text,
    """        if self.rollout_mode == RolloutMode.HYBRID:
            if self.node_rank == 0:
                await self.engine.reset_prefix_cache()
            await asyncio.gather(*[worker.sleep.remote() for worker in self.workers])""",
    """        if self.rollout_mode == RolloutMode.HYBRID:
            if self.node_rank == 0:
                async def drain_prefix_cache():
                    while not await self.engine.engine_core.call_utility_async("reset_prefix_cache"):
                        await asyncio.sleep(0.05)

                # The core may still be processing stop-string aborts. Releasing
                # the KV buffers while referenced can cause a CUDA access fault.
                await asyncio.wait_for(drain_prefix_cache(), timeout=30)
            await asyncio.gather(*[worker.sleep.remote() for worker in self.workers])""",
)
compile(core_text, str(core), "exec")
compile(server_text, str(server), "exec")
core.write_text(core_text)
server.write_text(server_text)
print(f"Patched vLLM request cleanup and its sleep barrier in {site}", file=sys.stderr)
