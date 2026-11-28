# Equivalent source revisions for archived simulation runs

The original manifests record the Git revision present when each run was made.
A documentation-only history rewrite assigned new commit IDs to those trees.
The Git blobs for executable source, experiment configurations, and raw
artifacts match at each pair of revisions. Use the equivalent revision for
checkout. The original run manifests retain the recorded revisions.

| Archived run | Recorded revision (prefix) | Equivalent source revision |
|---|---|---|
| S0 smoke and sweep | `9fd64ae` | [`bad02e7`](https://github.com/SamsDevForge/MESH/commit/bad02e7da0711e77383871e2466d8560eeba462b) |
| Exposure pilot | `1d770b9` | [`ec5e753`](https://github.com/SamsDevForge/MESH/commit/ec5e753a3a4c7c16fc4af55d2b52729a92a90c88) |
| Component studies | `4f101ae` | [`5ec18d3`](https://github.com/SamsDevForge/MESH/commit/5ec18d3545cfa5a7bf3522e0d97c44951c00e292) |
| Reciprocal reference, budget, and weak coupling | `e497bcc` | [`9ba6ff9`](https://github.com/SamsDevForge/MESH/commit/9ba6ff9b567cbc97d8ddcbf8f1cd407d55e075a2) |
| Lag, persistence, and perception | `92cb3fe` | [`5661099`](https://github.com/SamsDevForge/MESH/commit/566109910699db9a6874737ab893786a8930a206) |
| Multispecies survival pilot | `89413ef` | [`cffcf77`](https://github.com/SamsDevForge/MESH/commit/cffcf778c1bcef23b1cc8655cb2626c6f70c73a9) |
