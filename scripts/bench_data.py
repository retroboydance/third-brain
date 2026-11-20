"""How fast is data generation? (M1 target: 10k trajectories in seconds on GPU.)

    uv run python scripts/bench_data.py               # 10k episodes, T = 100, chunks of 1000
    uv run python scripts/bench_data.py --chunk 500   # if the GPU runs out of memory

One chunk of 1000 episodes is 1000 × 101 × 64 × 64 × 3 bytes = 1.24 GB of frames.
Timing excludes compilation (the first chunk is run once before the clock starts).
"""

from __future__ import annotations

import dataclasses
import time

import jax
import tyro

from third_brain.data import OUPolicy, generate, rollout_batch
from third_brain.env import make_params


@dataclasses.dataclass(frozen=True)
class Args:
    n: int = 10_000
    chunk: int = 1000
    stage: int = 1
    seed: int = 0


def main(args: Args) -> None:
    params = make_params(args.stage)
    policy = OUPolicy(r_agent=params.r_agent)
    print(f"devices: {jax.devices()}")
    t0 = time.perf_counter()
    jax.block_until_ready(rollout_batch(jax.random.key(99), params, policy, None, args.chunk))
    print(f"compile + first chunk: {time.perf_counter() - t0:.1f} s")
    if args.n % args.chunk:
        print("note: last chunk has a different size and compiles separately")
    t0 = time.perf_counter()
    frames = 0
    for obs, _, _ in generate(jax.random.key(args.seed), params, policy, args.n, chunk=args.chunk):
        obs.block_until_ready()
        frames += obs.shape[0] * obs.shape[1]
    dt = time.perf_counter() - t0
    print(f"{args.n} episodes ({frames / 1e6:.2f} M frames) in {dt:.1f} s: "
          f"{args.n / dt:,.0f} episodes/s, {frames / dt / 1e3:,.0f} k frames/s")


if __name__ == "__main__":
    main(tyro.cli(Args))
