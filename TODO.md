# TODO
...

---

# Notes & Ideas
...

---

# Latest Changes
Bug fixes and updated initial mutation rates.
- Fixed input features 12-16 for Mr. X and feature 13 for Detectives.
- Genome no longer allows removing a neuron that would leave no links in the Genome.
- `_link_causes_cycle()` handles neurons with no links coming out of it now.
- The remove link mutation will not occur if there is only one link left in the Genome.
- If a neuron is added to a genome via split, that same split can no longer occur in the given Genome.
- Deactivation of a split link used to occur even when the mutation is not successful, this is now handled.
- Updated TODO.