# Autopsy: budget-matched foveation (2026-07-13)

## (a) Learned-gaze radial concentration [primary gate]
- chance (central 3x3 of 9x9) = 0.111; GO threshold = 0.222
- learned (n=110): central_frac(player)=0.117 (1.05x chance), central_frac(center)=0.112
- random: no seeds found
- fixedcentre (n=26): central_frac(player)=1.000 (9.00x chance), central_frac(center)=1.000
- trial9 (n=120): central_frac(player)=0.114 (1.03x chance), central_frac(center)=0.117

## (b) Environment entity radial + action-locality [corroboration]
- rollout steps=4141, achievement-unlock events=77
- entity presence central_frac=0.065 (chance 0.111; ~uniform expected under a random policy)
- action-locality (structural, Craftax faces Chebyshev-1 tile) = 1.00

## Verdict
- **NO-GO**  (gate a: learned central >= 2x chance = False; gate b: action-locality >= 0.80 = True)
- learned central_frac(player) = 0.117 (1.05x chance) over n=110 seeds
