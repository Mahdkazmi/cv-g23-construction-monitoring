# Element status on the laser scan (upper bound / sanity check)

Laser scan (`scan_sub100.npz`) placed in the BIM frame with the GT transform; observability from the 36 GT cameras.
Config: `configs/element_status.json`.

Finished room (`element_status.json`): 23 judged elements, 20 built, 3 deviated, 0 missing. 3 glass elements are
reported as "transparent" (not judged), and 83 are not observed (beams above the ceiling, hidden faces, etc.).
- Column 3 is 10.7 cm off along x. This is the as-built offset already seen during BIM alignment.
- WT-1 proxies 11/12 (wall-mounted boards) are 11-12 cm off.

Simulated progress (`progress_table.md`): 10 scenarios, each hiding 7 of the 22 eligible elements. Recall 1.00,
precision 0.87, **F1 0.93**, with 0 false "missing" in the finished room. (Re-run 30 Nov with the clearance fix in
`eval/progress_eval.py`: a hidden element's space is emptied within tau. The earlier F1 1.00 was optimistic; the
remaining false positives are thin neighbours of hidden elements that lose their border strip.)

Synthetic check (`../synthetic_scale_088/compare.json`, `eval/run_compare.py`): the scan turned into a fake
reconstruction with AMB3R's scale error (cloud 1.136x too small in the recon frame).

| Registration used | Mean F1 | False "missing" in the finished room | RTE |
|---|---|---|---|
| Best similarity fit (oracle sim3) | 0.93 | 0 of 23 | 0 |
| **Improved (`improved/register_bim.py`)** | **0.89** | **0 of 23** | 4 mm, scale +0.2 % |
| Best rigid fit (scale left wrong; upper bound for RAP) | 0.51 | 11 of 23 | 0 |

So the scale error alone breaks the progress output, even with perfect geometry; the improved registration fixes it.

Design fixes found while building this:
1. Only solve the shift along directions the normals constrain (rcond 0.3). Before this fix, the floor got a 20 cm sideways shift.
2. Count coverage only from points that belong to the element. Before this fix, recall on thin elements was 0.50.
3. Glass is reported as "transparent". Before this, it showed up as false "missing".
