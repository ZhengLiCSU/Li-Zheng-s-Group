"""Estimate first-passage probabilities for three Duffing response limits."""

import argparse
from pathlib import Path

import numpy as np

from duffing import LIMITS, SIZES, STEPS, WINDOW, response
from fit import refit
from refinement import refine
from sampling import Proposal


def solve(seed=7315, pilot_size=0):
    """Use the published fit, or fit new edges on a separate pilot sample."""
    if seed < 0 or pilot_size < 0:
        raise ValueError("Seed and pilot size must be nonnegative.")
    proposal = Proposal.load()
    gap = None
    if pilot_size:
        pilot, pilot_weights = proposal.draw(pilot_size, np.random.default_rng([seed, 0]))
        _, pilot_peak = response(pilot, 1)
        proposal, gap = refit(proposal, pilot, pilot_weights, pilot_peak, LIMITS,
                              scales=[1e-3, 1e-4, 1e-5])

    inputs, weights = proposal.draw(SIZES[0], np.random.default_rng([seed, 1]))
    result = refine(inputs, weights, seed, response, LIMITS, SIZES, WINDOW)
    result.update(seed=seed, limits=LIMITS, steps=STEPS, counts=SIZES,
                  terminal_inputs=inputs[result["selected"]], pilot_size=pilot_size)
    if gap is not None:
        result["pilot_gap"] = gap
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7315)
    parser.add_argument("--refit", type=int, default=0, metavar="N",
                        help="Refit the links and weights on N new pilot inputs.")
    parser.add_argument("--output", type=Path, help="Save the estimate to a new .npz file.")
    args = parser.parse_args()
    if args.seed < 0 or args.refit < 0:
        parser.error("Seed and pilot size must be nonnegative.")
    if args.output and (args.output.suffix != ".npz" or args.output.exists()):
        parser.error("Specify a new .npz file.")
    result = solve(args.seed, args.refit)
    if args.refit:
        print(f"Relative gap in the pilot objective: {result['pilot_gap']:.4%}")
    print("Integration steps per history:", *STEPS)
    print("Histories at each resolution:", *SIZES)
    print("     Limit    First-passage probability")
    for limit, probability in zip(LIMITS, result["probability"]):
        print(f"{limit:10.7f}    {probability:.10e}")
    if args.output:
        with args.output.open("xb") as f:
            np.savez_compressed(f, **result)


if __name__ == "__main__":
    main()
