# Element status on the laser scan (upper bound / sanity check)

Laser scan (`scan_sub100.npz`) placed in the BIM frame with the GT transform; observability from the 36 GT cameras.
Config: `configs/element_status.json`.

Finished room (`element_status.json`): 23 judged elements, 20 built, 3 deviated, 0 missing. 3 glass elements are
reported as "transparent" (not judged), and 83 are not observed (beams above the ceiling, hidden faces, etc.).
- Column 3 is 10.7 cm off along x. This is the as-built offset already seen during BIM alignment.
- WT-1 proxies 11/12 (wall-mounted boards) are 11-12 cm off.

Simulated progress (`progress_table.md`): 10 scenarios, each hiding 7 of the 22 eligible elements. Precision, recall and
F1 are all 1.00, with 0 false "missing" in the finished room.

Synthetic check (`../synthetic_scale_088/`): the scan was turned into a fake reconstruction with a 0.88 scale error.

| Registration used | Mean F1 | Elements wrongly flagged "missing" in the finished room |
|---|---|---|
| Best similarity fit (scale fixed) | 1.00 | 0 of 23 |
| Best rigid fit (scale left wrong) | 0.46 | 11 of 23 |

So the scale error alone breaks the progress output, even with perfect geometry.

Design fixes found while building this:
1. Only solve the shift along directions the normals constrain (rcond 0.3). Before this fix, the floor got a 20 cm sideways shift.
2. Count coverage only from points that belong to the element. Before this fix, recall on thin elements was 0.50.
3. Glass is reported as "transparent". Before this, it showed up as false "missing".
