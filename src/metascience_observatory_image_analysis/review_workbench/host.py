"""The storage a host workbench lends the image review backend.

The local image review database is the host workbench's SQLite store
(`Catalog`: records, details, state, roots, files, notifications) with the
image tables added; its runs are selected and its items rendered by the
host's run projection (`Repository`); it is served over the host's JSON-lines
`Service` (media resolution, thumbnails, sources, jobs). Those three also run
the statistical workbench and its database cache, so they stay with the
host. This package owns the IMAGE behaviour as mixins, and the host lends its
three bases once, through `bind`. The concrete classes -- `ImageCatalog`,
`ImageRepository`, `LocalImageService` -- are assembled here from the two, so
the method resolution order is exactly what the host used to declare.

Nothing in this module imports the host. A store nobody bound refuses BY NAME
(`HostUnavailable`) rather than half-working.
"""
from __future__ import annotations

#: The host's SQLite store class (`forensic_metascience_ai_toolkit.workbench.catalog.Catalog`).
Catalog = None
#: The host's run projection class (`forensic_metascience_ai_toolkit.workbench.repository.Repository`).
Repository = None
#: The host's JSON-lines service class (`forensic_metascience_ai_toolkit.workbench.service.Service`).
Service = None
#: () -> a findings-database reader, for `local_image_import --from-db`. Connections stay host-side.
remote = None
#: (root) -> dict: tell the shared workbench's landing page about a corpus root.
register_shared = None


class HostUnavailable(RuntimeError):
    """The review backend needs storage a host lends, and none was bound."""


def unbound(name):
    return HostUnavailable(
        f"{name} needs the host workbench's storage (its Catalog, Repository and Service), "
        "and no host has bound them. Import it through forensic_metascience_ai_toolkit.workbench, or call "
        "metascience_observatory_image_analysis.review_workbench.host.bind(...) first.")


def require(name):
    value = globals().get(name)
    if value is None:
        raise unbound(name)
    return value


def bind(*, catalog, repository, remote=None, register_shared=None):
    """Lend the storage bases. Idempotent for the same bases: rebinding to
    DIFFERENT ones would leave two generations of `ImageCatalog` alive."""
    g = globals()
    if g['Catalog'] is not None and (g['Catalog'], g['Repository']) != (catalog, repository):
        raise ValueError('The image review backend is already bound to different storage bases')
    g.update(Catalog=catalog, Repository=repository)
    if remote is not None:
        g['remote'] = remote
    if register_shared is not None:
        g['register_shared'] = register_shared
    from . import local_images
    local_images._assemble(catalog, repository)


def bind_service(service):
    """Lend the JSON-lines service base; `bind` must have run first."""
    g = globals()
    if g['Service'] is not None and g['Service'] is not service:
        raise ValueError('The image review backend is already bound to a different service base')
    require('Catalog')
    g['Service'] = service
    from . import local_image_service
    local_image_service._assemble(service)
