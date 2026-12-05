# TODO
...

---

# Notes & Ideas
...

---

# Latest Changes
Better population control and new input features.
- Similarity is calculated by the newer suggested formula (excluding N, c3 lowered).
- Added an adaptive compatability threshold that changes to match the target number of species in the population.
- Singletons now die out after 5 years without a mate.
- After 15 consecutive generations of no improvement in a species, its fitness for allotment is lowered by magnitude of 0.01 (so fewer offspring will be made by stale species).
- Top 20% of parents make up the mating pool instead of top 60%.
- Elites are re-evaluated after being carried over to the next generation. When re-evaluating, the new fitness is comprised of all prior evaluations.
- Elites are only allotted to species that will have at least 5 offspring in the next generation.
- Best individual is re-evaluated regardless of whether the population will include elites.
- Added 3 new input features to the Detectives FFNs.
- Updated TODO.