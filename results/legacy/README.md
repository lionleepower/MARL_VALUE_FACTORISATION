# Legacy experiment figures

These nine PDFs came from the 2025 project archive. The PNG files were rendered from those PDFs for GitHub preview; the plotted data was not recreated because the archive did not contain the original training logs.

| Environment | Recorded horizon | Curves visible in the figures | Metrics |
| --- | ---: | --- | --- |
| `matrix_game` | about 10,000 steps | `mappo`, `mappo_qmix`, `vdn_mappo`, and one `ireinforce` curve | advantage mean, critic loss, policy loss |
| `matrixgame_penalty-100-nostate-v0` | about 10,000 steps | `mappo`, `vdn_mappo` | advantage mean, critic loss, policy loss |
| `predator_prey` | about 300,000 steps | `mappo`, `mappo_qmix`, `vdn_mappo`, and one `ireinforce` curve | advantage mean, critic loss, policy loss |

The legacy filenames and labels are preserved. They do not exactly match the cleaned public config names (`mappo_vdn` and `matrix_game_sparse`). Loss and advantage curves are training diagnostics, not evidence that one method achieves a higher task return or success rate.
