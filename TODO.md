# TODO
- It's slow... Gotta fix that 😔
- Clean up folders that get created for NEAT.
- Make logs pretty.

---

# Notes & Ideas
...

---

# Latest Changes
NEAT fully implemented.
- Added `Population` to run the NEAT algorithm.
- `OffspringGenerator` now works in tandem with the Population.
- Offspring generator no longer evaluates fitness if the individuals do not have it pre-set.
- Changes in Genome:
  - Save and Load have different pathing.
  - Added variables for tracking the individual ids and what species they belong to.
- Updated TODO.