# Upstream and attribution

This repository is derived from the Apache-2.0-licensed [PyMARL](https://github.com/oxwhirl/pymarl) framework developed by the WhiRL research group at the University of Oxford.

The source archive was stored as `pymarl-master` and did not include PyMARL's Git metadata, so the exact upstream commit cannot be recovered from the supplied material. The archive also contained a nested checkout of [SMAC](https://github.com/oxwhirl/smac). That checkout, its Git history, StarCraft II maps and generated package metadata were removed because this portfolio version targets Matrix Game and MPE2 Predator-Prey only.

Leyan Li's project work includes the MAPPO learner, additive VDN-style critic, QMIX-style critic integration, custom matrix environments, Predator-Prey adapter, experiment configuration and result plotting. The 2026 portfolio pass cleaned the repository, corrected the cooperative Predator-Prey boundary, updated dependencies and added tests. Files retained from PyMARL remain covered by the repository's Apache 2.0 license.

The current Predator-Prey adapter uses [MPE2](https://github.com/Farama-Foundation/MPE2) through the PettingZoo Parallel API. Those dependencies retain their own licenses.
