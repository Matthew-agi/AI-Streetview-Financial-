"""Trusted host subprocess in the separate nano-RLM Python environment."""

import asyncio
import json
import sys

from analyst import parser, run

if __name__ == "__main__":
    job = json.load(sys.stdin)
    args = parser().parse_args(job.pop("args"))
    asyncio.run(run(args, **job))
