# HW4: Who Should Be in the Room

This repository contains the HW4 vector tables, their reproducible generator, and the supplied source CSVs.

## Reproduce

Run these commands from the repository root:

```text
python make_vectors.py
python check_tables.py stocks.csv managers.csv
```

`make_vectors.py` uses only Python's standard library. The supplied format checker also needs `numpy` and `pandas`. The default data cutoff in the generator is 2 March 2026; it writes `stocks.csv` and `managers.csv` in the repository root. No extra external data was used, so `external.parquet` is intentionally omitted.

`design.md` is included for reference. The Moodle `answers.md` is submitted separately because its first two lines must identify this repository and the code commit SHA; the student name and ID are not published in this repository.
