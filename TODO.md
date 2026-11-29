# TODO
...

---

# Notes & Ideas
...

---

# Latest Changes
Cleanup and speed up.
- All data that is needed for maintaining a population has its own folder now.
- Cleaned up print logs, and added more info to them.
- Made running generations faster:
  - Time between simulations was slow, this is now cut by keeping the worker processes alive until the main process dies.
  - Added chunking to the simulator.
- A list of all mean population fitnesses is added to the data file, useful for visualizing results.
- Added a option to view a progress bar when creating offspring.
- Updated TODO.