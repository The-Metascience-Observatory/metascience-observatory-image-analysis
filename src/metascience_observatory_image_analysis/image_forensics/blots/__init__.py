"""Western blot / gel instruments, in one place.

Every pairwise tier in this package compares two panels, and a blot
manipulation is rarely a panel: it is one protein ROW reused as another, a
lane cut out of a membrane, or a region a generator filled in. Three
reference-free or row-level instruments answer those three questions:

    strips.py      band rows found directly in a parent image (no splitter),
                   matched row to row over offset x identity/mirror/rot180 x
                   scale; band SHAPE agreement plus shared GRAIN on flat
                   pixels. The only instrument here that proposes candidate
                   pairs.
    seams.py       straight full-height discontinuities (a lane cut or paste)
                   within one panel, the panel as its own control. A
                   LOCALISER on a region already under suspicion, not a screen
                   (docs/datasets/blot-seam-*.md).
    frequency.py   per-patch upsampling-lattice descriptors for synthetic /
                   inpainted blots. Chance on real splices; research only,
                   opt-in.
    common.py      what the three share: the within-panel robust z.

The three residual kernels (a 3x3 median for grain, Mandelli's 4-neighbour
mean for frequency, a first difference along the line for seams) are NOT
shared on purpose: each was chosen by its own measurement.

None of this is in `retain.FINGERPRINT_FILES` and nothing in the detector
imports it: a blot change cannot make a retained image run stale. The old
paths `image_forensics.blot_strips`, `.blot_seam` and `.blot_frequency` are
sys.modules aliases of these modules.

No eager imports: `strips` needs OpenCV/SciPy only when called, and an
alias must import first in a fresh interpreter.
"""
