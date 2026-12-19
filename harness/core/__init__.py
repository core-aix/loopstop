"""The loop itself, shared by every benchmark.

* ``mechanisms`` -- one round of a loop under each mechanism: every proposal applied
                    (none), an evaluator that accepts or rejects it (gate), and an
                    inspector that names a location for a fixer and rejects nothing.
* ``record``     -- the result folder of a family and its scenarios, the row schema,
                    and appending, resuming and repairing the rows files.
* ``curves``     -- the per-bin rates of a control run, written beside its rows.
"""
