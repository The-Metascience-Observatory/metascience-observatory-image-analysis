"""Numbers shared by more than one image-forensics module.

A constant lives here only when two modules need the SAME number and
importing one from the other would be a cycle. Everything else stays beside
the code that calibrated it, with the measurement that justifies it.
"""

#: Saturation above which paint is an overlay rather than photographic tone.
#: Calibrates `image_analysis._overlay_split` and `chrome_mask`'s overlay
#: channel; the two must not drift apart, which is why there is one number.
OVERLAY_SAT_MIN = 60
