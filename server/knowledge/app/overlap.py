"""The overlap of a source with the other registrations of its upstream tenant
(docs/architecture/document-sources.md, "Covered items and duplicate registrations").

After a turn of a source whose kind reports a tenant that ended a full and complete
listing, the items it and each other central registration of the tenant both hold are
counted, one statement per registration that reads the other's copies only at the
source's own item addresses (`documents.shared_items`), and kept in the source's sync
state (`OVERLAPS_KEY`), where `knowledge.source.inspect` reads them; any other turn
leaves the counts the state holds. A source holding its own credential whose options hold
no tenant yet learns it here, asked of the upstream once and written into its row
(`source_covering.shared_tenant`); a connected source's turn keeps its own in the turn's
state. The counts hold no person data; a read that fails leaves the counts the state
holds.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from server.auth import authz
from server.core.ch import sequential_reads
from server.core.logging_config import log_value
from server.knowledge.api.models_sources import KnowledgeSourceOverlap
from server.knowledge.app import source_covering
from server.knowledge.domain.sources import (
    MIRRORED_ACCESS,
    KnowledgeSource,
    copy_tag,
    mirror_uri_suffix,
)
from server.knowledge.store import documents
from server.knowledge.store import sources as source_store

if TYPE_CHECKING:
    from server.knowledge.app.source_sync import TurnResult

log = logging.getLogger("loom.knowledge.overlap")

# The sync-state key of the counts: {other registration's source id: items both hold}.
OVERLAPS_KEY = "overlaps"
# The other registrations one turn counts, the first by namespace and name.
MAX_REGISTRATIONS = 20  # not a setting: bounds one turn's statements and its stored state


async def after_turn(src: KnowledgeSource, turn: TurnResult, *, deadline: float) -> None:
    """Count `src`'s overlaps into `turn`'s kind state (`OVERLAPS_KEY`) after a turn that
    ended a full and complete listing; first learn and keep its tenant when its options
    hold none. The turn's `mirror` names a mirrored source's home. Never raises."""
    if not (src.credential_mode == "connected" or source_covering.central(src)):
        return
    if not (turn.full and turn.complete):
        return
    try:
        if src.credential_mode == "connected":
            # Its turn kept it in its state, learned with the token the turn held.
            tenant = str(turn.kind_state.get(source_covering.TENANT_STATE) or "")
        else:
            tenant = await source_covering.shared_tenant(src, deadline=deadline)
            if tenant and not src.tenant_key:
                await _keep_tenant(src, tenant)
        own = _copies(src, turn.mirror)
        if not tenant or own is None:
            return
        found = await source_covering.registrations_of(src.org, tenant)
        others = [r for r in found if r.source_id != src.source_id][:MAX_REGISTRATIONS]
        with sequential_reads():
            homes = await source_covering.live_homes(
                src.org, (r.namespace for r in others if r.access == MIRRORED_ACCESS)
            )
        counts: dict[str, int] = {}
        for other in others:
            theirs = _copies(other, homes.get(other.namespace, ""))
            if theirs is not None:
                counts[other.source_id] = await documents.shared_items(src.org, own, theirs)
    except Exception as e:  # noqa: BLE001 — a count that does not read keeps the stored one
        log.warning(
            "source %s: overlaps not counted: %s", log_value(src.source_id), type(e).__name__
        )
        return
    turn.kind_state[OVERLAPS_KEY] = counts


def _copies(src: KnowledgeSource, mirror: str) -> documents.CopySet | None:
    """Where `src`'s live copies are and how its addresses end: its namespace, or for a
    mirrored source `mirror`, its namespace's mirror; None for a mirrored one whose
    mirror is not known."""
    if src.access != MIRRORED_ACCESS:
        return documents.CopySet(src.namespace, copy_tag(src), "")
    if not mirror:
        return None
    return documents.CopySet(mirror, copy_tag(src), mirror_uri_suffix(src.source_id))


async def _keep_tenant(src: KnowledgeSource, tenant: str) -> None:
    """Write `tenant` into the options of `src`'s row under the namespace's sources lease,
    while the row is still the same active registration and holds none."""
    from server.knowledge.app import sources as source_ops  # it imports this module

    async with source_ops.sources_lease(src.org, src.namespace):
        with sequential_reads():
            current = await source_store.latest_source(src.org, src.namespace, src.name)
        if (
            current is not None
            and current.active
            and current.source_id == src.source_id
            and not current.tenant_key
        ):
            await source_store.insert_source(dataclasses.replace(current, tenant_key=tenant))


async def shown(
    src: KnowledgeSource, detail: Mapping[str, Any]
) -> list[KnowledgeSourceOverlap] | None:
    """`src`'s overlaps as its sync-state `detail` holds them, the most first, each other
    registration that is still active named where the caller reads its namespace and
    unnamed elsewhere; None before a turn counted them."""
    stored = detail.get(OVERLAPS_KEY)
    if not isinstance(stored, dict):
        return None
    counts = {str(k): v for k, v in stored.items() if type(v) is int and v >= 0}
    rows = await source_store.latest_by_id(src.org, sorted(counts))
    live = [r for r in rows if r.active and r.source_id in counts]
    readable = set(
        await authz.readable_among(
            src.org, [r.namespace for r in live], unverified="source_overlaps_unverified"
        )
    )
    out = [
        KnowledgeSourceOverlap(
            namespace=r.namespace if r.namespace in readable else "",
            name=r.name if r.namespace in readable else "",
            items=counts[r.source_id],
        )
        for r in live
    ]
    return sorted(out, key=lambda o: (-o.items, o.namespace, o.name))
