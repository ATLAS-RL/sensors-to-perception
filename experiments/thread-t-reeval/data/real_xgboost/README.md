# Real-XGBoost anchor reevaluations

This directory contains the metrics-only reevaluation records for the twelve real-XGBoost
catalogue cells: three OpenML datasets crossed with four optimisers, ten selected candidates per
cell, and two fresh offsets per candidate.

The 240 JSON files preserve the method, candidate seed, reevaluation seed and offset, source and
fresh fitness, gap, and three-sample fresh vector. Hostnames, timestamps, and wall-clock fields
were removed from the closed campaign records for anonymous release. For every file,
`gap == orig_fitness - reeval_fitness` within floating-point tolerance.
