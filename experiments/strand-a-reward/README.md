# Strand A — Reward design

Thesis Strand A of *From Sensors to Perception: Prescription, Search, and the Winner's Curse in
Pixel-Based Reinforcement Learning*.

Strand A occupies two directories because the work moved substrate mid-strand:

| Directory | Role |
|---|---|
| [`exp-0-ga-optimized-reward-weights/`](exp-0-ga-optimized-reward-weights/) | The original GA over a 5-gene intrinsic-reward-weight space. Now a **closed substrate** and a dependency supplier — Strands B.3 and C import from it. |
| [`exp-1-cross-space-optimizer-comparison/`](exp-1-cross-space-optimizer-comparison/) | The superseding study: seven thesis methods, comprising four black-box searchers and three fixed baselines, across two design spaces with paired-offset winner's-curse correction. This is where the strand's reported results come from. |

## The strand's finding

**Search does not beat not searching.** Once selected candidates are re-evaluated on fresh seeds,
a fixed extrinsic-only reward wins the 5-D reward-weight space (0.812), and the four searchers
collapse into a statistical tie beneath it. The GA carries the largest search-to-fresh gap, roughly
twice any other searcher's, but that is descriptive rather than causal.

The 13-D sensory-schedule replicate points the same way directionally, though no pair survives Holm
correction there.

Full numbers, the F11/F12 audit recomputation, and the reevaluation noise model are in
[`exp-1-cross-space-optimizer-comparison/README.md`](exp-1-cross-space-optimizer-comparison/README.md).

## Dependency direction

The optimiser comparison imports the DDQN agent, intrinsic-reward stack, and trainer from the GA
substrate as an editable dependency (`from exp0.* import ...`) rather than vendoring them. Strand C
([`../strand-c-coevo/`](../strand-c-coevo/)) does the same. That is why the GA substrate is
preserved frozen even though its own hypotheses were refuted.
