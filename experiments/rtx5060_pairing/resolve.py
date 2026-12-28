"""Run once per launch file in the Windows engine environment, before the first pair.

Use the port's config builder, without starting the server or changing its
logging level. This is a reconstruction. The wrapper separately records the
actual argv and the server exposes cache configuration through /metrics.
"""

import json
import sys
from importlib.metadata import version
from pathlib import Path

from guard import cool, require, safe, snapshot

FIELDS = {
    "scheduler_config": (
        "max_num_seqs", "max_num_active_seqs", "max_num_batched_tokens",
        "max_num_scheduled_tokens", "long_prefill_token_threshold",
        "long_prefill_token_threshold_adaptive", "max_num_queued_reqs", "max_num_queued_tokens",
        "scheduler_reserve_full_isl", "watermark", "prefill_schedule_interval",
        "enable_chunked_prefill", "async_scheduling", "policy",
    ),
    "model_config": ("max_model_len", "dtype", "enforce_eager"),
    "cache_config": (
        "cache_dtype", "block_size", "kv_cache_memory_bytes", "gpu_memory_utilization",
        "enable_prefix_caching", "num_gpu_blocks_override",
    ),
    "parallel_config": ("tensor_parallel_size", "pipeline_parallel_size", "data_parallel_size"),
}  # fmt: skip


def resolve(argv):
    import vllm
    from vllm.entrypoints.common.cli_args import make_arg_parser
    from vllm.model_executor.offloader.base import create_offloader
    from vllm.usage.usage_lib import UsageContext
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    args = make_arg_parser(FlexibleArgumentParser()).parse_args(argv)
    args.model = args.model_tag
    cfg = vllm.AsyncEngineArgs.from_cli_args(args).create_engine_config(
        usage_context=UsageContext.OPENAI_API_SERVER
    )
    selected = {k: {n: getattr(getattr(cfg, k), n) for n in names} for k, names in FIELDS.items()}
    loader = create_offloader(cfg.offload_config)
    placement = dict(
        kind=type(loader).__name__,
        budget=getattr(loader, "cpu_offload_max_bytes", 0),
        mapped=getattr(loader, "uva_offloading", False),
        pinned=getattr(loader, "pin_memory", False),
    )
    return dict(
        version=version("vllm"), module=vllm.__version__, argv=argv, offload=placement, **selected
    )


if __name__ == "__main__":
    key = sys.argv[1]
    require(key in ("D", "P"), "default or plan")
    cool()
    result = resolve(json.loads(Path("argv.json").read_bytes())[key])
    safe(snapshot())
    with Path(f"settings-{key}.json").open("x", encoding="utf8", newline="\n") as f:
        print(json.dumps(result, indent=2, default=str), file=f)
