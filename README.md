# HITUS — Simulation Code and Recovery Figures

Computational validation for the Hinge-Inclusion Theory of Unbounded Subjectivity (HITUS).

## What this is

Softmax likelihood fit of a hierarchical learning model (first-order learning rate α, meta-learning rate β, hinge-index H, choice stochasticity τ) over observed action sequences, N = 60 agents, no fixed seed.

## Recovery results (N = 60, Empirical Bayes prior on β)

- H recovery: r = 0.859 (primary construct)
- τ recovery: r = 0.933
- β recovery: r = 0.589 (structural identifiability limit, not an optimization artifact)

## Figures

![H Recovery](H-recovery.png)
![Beta Recovery](beta-recovery.png)
![Tau Recovery](tau-recovery.png)

## Status

This validates the instrument in simulation, not the theory about real agents. The empirical test (B₁→B₂ sensory-contingency remapping) has not been run.
