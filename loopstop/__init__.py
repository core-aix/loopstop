"""LoopStop, the sketch it reads, and the quality-blind rules it is compared with.

* ``detect``  -- LoopStop (``adapt_stop``), its family-of-views form (``adapt_family``),
                 the coherence, the constants derived from the two settings
                 (``settings_from``), and every published rule of the comparison.
                 Nothing here touches the quality.
* ``sketch``  -- the parts of an artifact, the signed hashing, the update of a round
                 (``update``) and the path of a loop (``path``).
* ``example`` -- the traced session of the paper's worked example (no data needed).

The package depends on numpy alone and on nothing else in this repository.
"""
