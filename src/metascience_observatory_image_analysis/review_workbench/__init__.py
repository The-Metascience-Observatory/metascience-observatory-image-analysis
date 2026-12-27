"""The image half of the review workbench.

Local image review (store, import, queue, decisions), the image service
methods, geometry recovery, evidence equivalence, match-region filters, the
text-region reader, video jobs, thumbnails and the content-support reader.
The storage these stand on -- the workbench's SQLite `Catalog`, its run
projection `Repository` and its JSON-lines `Service` -- is lent by the host
workbench through `host.bind`; see `host` for the seam. Modules that need no
host storage (geometry, regions, thumbnails, videos, ...) work standalone.
"""
