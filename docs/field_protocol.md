# Field recording protocol

**Kit:** sensor unit, laptop, power bank, tape or weighted rope, 20+ identical stones or steel balls, log sheet, second person.
**Order:** test pipe, then tank, then open well, then borewell.

1. Secure the area (see `safety_checklist.md`). Fix the mount in the jig; note tube length (A or B).
2. Measure ground truth first: weighted rope or tape from the **mic reference level** to the water surface, twice; use the mean, note any difference above 5 cm.
3. Run `python scripts/recv.py --port <PORT>`; enter depth, location, noise condition.
4. Per drop: press Enter, wait about **2.5 s**, release the same stone from the same height at the same spot without touching the casing. (The first 0.5 s of the stream is discarded by `recv.py`, so the drop lands at about 2 s in the saved file.) Stay quiet for the full 10 s. Wait about 15 s before the next drop.
5. Target: **at least 5 different depths x 20 drops** each (vary using different pipes, tank levels, or wells).
6. Noise: label each recording honestly (quiet, traffic, pump, crowd, other). Plan some recordings for each condition at a few depths.
7. Reject and redo (note it): wind gust on mic, clipping warning, dropped-sample warning, touched casing.
8. Log per depth: date, time, location, tube length, mic offset, tape readings, temperature, weather.
9. After the session copy `data/raw/` to a backup.
