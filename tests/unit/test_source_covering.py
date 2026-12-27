"""A person's connected source leaves to a central copy of the same upstream tenant the
items that copy admits its owner to, and an add of a registered tenant warns
(`server.knowledge.app.source_covering`)."""

from __future__ import annotations

import dataclasses
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from server.auth import aliases, authz, sharing
from server.knowledge.app import source_access, source_covering
from server.knowledge.domain import access_list
from server.knowledge.domain.connected_accounts import ConnectedAccount
from server.knowledge.domain.kinds import linear as linear_kind
from server.knowledge.domain.sources import MIRRORED_ACCESS, KnowledgeSource, mirror_uri
from server.knowledge.store import connected_accounts as account_store
from server.knowledge.store import mirrors as mirrors_repo
from server.knowledge.store import source_access as access_store
from server.knowledge.store import sources as source_store
from server.operations.base import Role

ORG = "acme"
OWNER = "ada@example.com"
TENANT = "linear:org-1"
PERSON_SID = "00000000-0000-0000-0000-00000000000a"
WIDE_SID = "00000000-0000-0000-0000-00000000000b"
ITEM_SID = "00000000-0000-0000-0000-00000000000c"
MIRROR = "acl-" + "e" * 24
NOW = datetime(2026, 12, 1, 12, tzinfo=UTC)

PERSON = KnowledgeSource(
    ORG,
    "ada-notes",
    "issues",
    "linear",
    PERSON_SID,
    access=MIRRORED_ACCESS,
    credential_mode="connected",
    owner_subject=OWNER,
    connection_id="conn-1",
)
# The sync state of the person's source once its tenant is known.
DETAIL = {"tenant_key": TENANT}
# A central copy read collection-wide, and one read per item in its namespace's mirror.
WIDE = KnowledgeSource(ORG, "eng", "wiki", "linear", WIDE_SID, tenant_key=TENANT)
PER_ITEM = KnowledgeSource(
    ORG, "support", "tickets", "linear", ITEM_SID, access=MIRRORED_ACCESS, tenant_key=TENANT
)
# A person's connected page store, whose tenant its connection names.
PAGES = dataclasses.replace(PERSON, name="ada-pages", kind="notion")


def _uri(address: str) -> str:
    """The copy address the person's turn hands its cover."""
    return mirror_uri(address, PERSON_SID)


def _row(namespace: str, uri: str, tag: str, access: str = "", **extra: Any) -> dict[str, Any]:
    return {
        "namespace": namespace,
        "source_uri": uri,
        "tags": [tag],
        "access_json": access,
        "superseded_at": None,
        **extra,
    }


def _listed(**kw: Any) -> str:
    return access_list.to_json(access_list.AccessList(**kw))


class _World:
    """The store and directory the cover reads, faked: the org's sources, the copies by
    (namespace, source_uri), the owner's role and spellings, the mirror's listing."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.sources: list[KnowledgeSource] = [PERSON, WIDE]
        self.rows: dict[tuple[str, str], dict[str, Any]] = {}
        self.role: Role | None = Role.VIEWER
        self.spellings = [OWNER, "Ada.L@Example.com"]
        self.listed_at: datetime | None = NOW - timedelta(seconds=60)
        self.reads: list[list[tuple[str, str]]] = []
        self.fail: set[str] = set()
        monkeypatch.setattr(source_store, "active_sources_of", self._active)
        monkeypatch.setattr(source_access, "evidence_rows", self._evidence)
        monkeypatch.setattr(source_access, "now", lambda: NOW)
        monkeypatch.setattr(sharing, "person_role", self._role)
        monkeypatch.setattr(aliases, "aliases_of", self._aliases)
        monkeypatch.setattr(mirrors_repo, "mirrors_of", self._mirrors)
        monkeypatch.setattr(access_store, "listings", self._listings)

    async def _active(self, org: str, **_kw: Any) -> list[KnowledgeSource]:
        assert org == ORG
        return list(self.sources)

    async def _evidence(
        self, org: str, pairs: list[tuple[str, str]]
    ) -> tuple[list[dict[str, Any]], dict[Any, Any]]:
        if "evidence" in self.fail:
            raise RuntimeError("store down")
        self.reads.append(list(pairs))
        return [self.rows[p] for p in pairs if p in self.rows], {}

    async def _role(self, org: str, person: str, namespace: str) -> Role | None:
        if "role" in self.fail:
            raise RuntimeError("grants down")
        assert (org, person) == (ORG, OWNER)
        return self.role

    async def _aliases(self, org: str, subject: str) -> list[str]:
        if "aliases" in self.fail:
            raise RuntimeError("directory down")
        return list(self.spellings)

    async def _mirrors(self, org: str, namespaces: list[str], **_kw: Any) -> dict[str, str]:
        return {MIRROR: "support"} if "support" in namespaces else {}

    async def _listings(self, org: str, pairs: list[tuple[str, str]]) -> list[dict[str, Any]]:
        if self.listed_at is None:
            return []
        return [
            {"namespace": ns, "source_id": sid, "started_at": self.listed_at} for ns, sid in pairs
        ]

    def wide_copy(self, address: str, **extra: Any) -> None:
        self.rows[("eng", address)] = _row("eng", address, "source:wiki", **extra)

    def item_copy(self, address: str, access: str) -> None:
        uri = mirror_uri(address, ITEM_SID)
        self.rows[(MIRROR, uri)] = _row(MIRROR, uri, "source-id:" + ITEM_SID, access)


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> _World:
    return _World(monkeypatch)


async def _cover() -> source_covering.Cover:
    cover = await source_covering.cover_for(PERSON, DETAIL)
    assert cover is not None
    return cover


async def test_a_collection_wide_copy_covers_an_owner_whose_grants_read_its_namespace(
    world: _World,
) -> None:
    world.wide_copy("https://linear.app/acme/issue/a")
    cover = await _cover()
    assert await cover.covers(_uri("https://linear.app/acme/issue/a"))
    assert not await cover.covers(_uri("https://linear.app/acme/issue/b"))
    assert cover.covered == 1


async def test_no_role_on_the_central_namespace_covers_nothing(world: _World) -> None:
    world.role = None
    world.wide_copy("https://linear.app/acme/issue/a")
    cover = await _cover()
    assert not await cover.covers(_uri("https://linear.app/acme/issue/a"))
    assert world.reads == []  # no central copy left to read


async def test_a_failed_role_read_covers_nothing_that_pass(world: _World) -> None:
    world.fail.add("role")
    world.wide_copy("https://linear.app/acme/issue/a")
    cover = await _cover()
    assert not await cover.covers(_uri("https://linear.app/acme/issue/a"))


async def test_a_retired_or_foreign_copy_at_the_address_covers_nothing(world: _World) -> None:
    world.wide_copy("https://linear.app/acme/issue/a", superseded_at=NOW)
    world.rows[("eng", "https://linear.app/acme/issue/b")] = _row(
        "eng", "https://linear.app/acme/issue/b", "source:other"
    )
    cover = await _cover()
    assert not await cover.covers(_uri("https://linear.app/acme/issue/a"))
    assert not await cover.covers(_uri("https://linear.app/acme/issue/b"))


async def test_a_failed_copy_read_covers_nothing_that_pass(world: _World) -> None:
    world.wide_copy("https://linear.app/acme/issue/a")
    cover = await _cover()
    world.fail.add("evidence")
    assert not await cover.covers(_uri("https://linear.app/acme/issue/a"))
    assert cover.covered == 0


@pytest.mark.parametrize(
    ("access", "covered"),
    [
        (_listed(emails=("ada.l@example.com",)), True),
        (_listed(emails=("bob@example.com",)), False),
        (_listed(groups=("support@example.com",)), False),
        (_listed(domains=("example.com",)), False),
        (_listed(anyone=True), False),
        ("", False),
    ],
    ids=["named", "someone_else", "group", "domain", "link", "unread"],
)
async def test_a_per_item_copy_covers_only_an_owner_its_list_names(
    world: _World, access: str, covered: bool
) -> None:
    world.sources = [PERSON, PER_ITEM]
    world.item_copy("https://linear.app/acme/issue/a", access)
    cover = await _cover()
    assert await cover.covers(_uri("https://linear.app/acme/issue/a")) is covered


async def test_a_per_item_copy_past_the_permission_bound_covers_nothing(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from server.settings import settings

    monkeypatch.setattr(settings, "knowledge_source_acl_stale_seconds", 30)
    world.sources = [PERSON, PER_ITEM]
    world.item_copy("https://linear.app/acme/issue/a", _listed(emails=(OWNER,)))
    cover = await _cover()
    assert not await cover.covers(_uri("https://linear.app/acme/issue/a"))


async def test_a_failed_spelling_read_drops_only_the_per_item_copies(world: _World) -> None:
    world.sources = [PERSON, WIDE, PER_ITEM]
    world.fail.add("aliases")
    world.wide_copy("https://linear.app/acme/issue/a")
    world.item_copy("https://linear.app/acme/issue/b", _listed(emails=(OWNER,)))
    cover = await _cover()
    assert await cover.covers(_uri("https://linear.app/acme/issue/a"))
    assert not await cover.covers(_uri("https://linear.app/acme/issue/b"))


async def test_a_page_of_addresses_is_decided_in_one_read_per_parameter(world: _World) -> None:
    addresses = [f"https://linear.app/acme/issue/p{i}" for i in range(1_200)]
    for address in addresses[:1_000]:
        world.wide_copy(address)
    cover = await _cover()
    await cover.prefetch(_uri(a) for a in addresses)
    assert len(world.reads) == 3  # 500 addresses a decision
    hits = [await cover.covers(_uri(a)) for a in addresses]
    assert sum(hits) == 1_000 and cover.covered == 1_000
    assert len(world.reads) == 3  # every address was decided by the prefetch


async def test_a_cover_is_bound_for_a_connected_turn_alone(world: _World) -> None:
    assert await source_covering.cover_for(WIDE, DETAIL) is None
    other = dataclasses.replace(PERSON, kind="gdrive")
    assert await source_covering.cover_for(other, DETAIL) is None
    cover = await _cover()
    with source_covering.bound(cover):
        assert source_covering.current() is cover
    assert source_covering.current() is None


def test_a_page_store_workspace_has_one_tenant_key_however_it_is_spelled() -> None:
    assert source_covering.key_of("notion", "AB12-cd34") == "notion:ab12cd34"
    assert source_covering.key_of("linear", "Org-1") == "linear:Org-1"
    assert source_covering.key_of("notion", "") == ""


@pytest.mark.parametrize(
    ("account", "tenant"),
    [
        (
            ConnectedAccount(
                ORG, OWNER, "notion", "conn-1", workspace_id="WS-1", credential_enc="x", active=True
            ),
            "notion:ws1",
        ),
        (
            ConnectedAccount(
                ORG, OWNER, "notion", "conn-2", workspace_id="WS-1", credential_enc="x", active=True
            ),
            "",
        ),
        (
            ConnectedAccount(
                ORG, OWNER, "notion", "conn-1", workspace_id="WS-1", credential_enc="x"
            ),
            "",
        ),
        (None, ""),
    ],
    ids=["granted", "replaced", "stopped", "none"],
)
async def test_a_page_store_tenant_is_the_workspace_its_connection_was_granted_in(
    monkeypatch: pytest.MonkeyPatch, account: ConnectedAccount | None, tenant: str
) -> None:
    async def get(org: str, subject: str, kind: str, **_kw: Any) -> ConnectedAccount | None:
        assert (org, subject, kind) == (ORG, OWNER, "notion")
        return account

    monkeypatch.setattr(account_store, "get", get)
    assert await source_covering.connected_tenant(PAGES, {}) == tenant
    assert (
        await source_covering.connected_tenant(PAGES, {"tenant_key": "notion:ws1"}) == "notion:ws1"
    )
    assert await source_covering.connected_tenant(PERSON, {}) == ""  # a tracker asks its turn
    # A tracker's team turn keeps the organization it read.
    assert (
        await source_covering.connected_tenant(PERSON, {linear_kind.ORG_STATE: "org-1"}) == TENANT
    )


async def test_a_tracker_learns_its_tenant_with_the_token_its_turn_holds(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[str] = []

    async def tenant_id(kind: str, credential: str, config: dict[str, Any]) -> str:
        asked.append(credential)
        return "ws-1"

    monkeypatch.setattr(source_covering, "tenant_id", tenant_id)
    tracker = PERSON
    world.sources = [tracker, dataclasses.replace(WIDE, tenant_key="linear:ws-1")]
    world.wide_copy("https://linear.app/acme/issue/A-1")
    cover = await source_covering.cover_for(tracker, {})
    assert cover is not None and cover.tenant == ""
    with source_covering.bound(cover):
        await source_covering.prefetch(
            [_uri("https://linear.app/acme/issue/A-1")], credential="token-1"
        )
    assert asked == ["token-1"] and cover.tenant == "linear:ws-1"
    assert await cover.covers(_uri("https://linear.app/acme/issue/A-1"))


async def test_a_tenant_not_yet_known_covers_nothing(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def tenant_id(kind: str, credential: str, config: dict[str, Any]) -> str:
        raise AssertionError("no central source of the kind: the upstream is not asked")

    monkeypatch.setattr(source_covering, "tenant_id", tenant_id)
    tracker = PERSON
    world.sources = [PERSON, dataclasses.replace(WIDE, kind="notion")]
    world.wide_copy("https://linear.app/acme/issue/A-1")
    cover = await source_covering.cover_for(tracker, {})
    assert cover is not None
    await cover.prefetch([_uri("https://linear.app/acme/issue/A-1")], credential="token-1")
    assert not await cover.covers(_uri("https://linear.app/acme/issue/A-1"))
    assert cover.tenant == "" and world.reads == []


async def test_registrations_are_the_central_copies_of_the_tenant(world: _World) -> None:
    worker = dataclasses.replace(WIDE, source_id="w", credential_mode="worker")
    elsewhere = dataclasses.replace(WIDE, source_id="x", tenant_key="linear:org-2")
    world.sources = [PERSON, WIDE, PER_ITEM, worker, elsewhere]
    found = await source_covering.registrations_of(ORG, TENANT)
    assert [s.source_id for s in found] == [WIDE_SID, ITEM_SID]
    assert await source_covering.registrations_of(ORG, "") == []


async def test_the_warning_names_only_registrations_the_caller_reads(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    hidden = dataclasses.replace(WIDE, namespace="finance", name="ledger", source_id="h")
    world.sources = [WIDE, hidden]

    async def readable(org: str, namespaces: list[str], *, unverified: str) -> list[str]:
        return [ns for ns in namespaces if ns == "eng"]

    monkeypatch.setattr(authz, "readable_among", readable)
    warning = await source_covering.warning_for(ORG, TENANT)
    assert warning is not None and warning.code == "already_registered"
    assert [(r.namespace, r.name) for r in warning.registrations] == [("eng", "wiki")]
    assert warning.hidden == 1
    assert "eng/wiki" in warning.message and "finance" not in warning.message
    assert "another registration (an org admin can see where)" in warning.message
    assert await source_covering.warning_for(ORG, "linear:org-9") is None


class _Covers:
    """A cover that covers every address it is asked about."""

    covered = 0

    async def covers(self, uri: str) -> bool:
        self.covered += 1
        return True


@pytest.mark.parametrize("stored", [True, False])
async def test_a_covered_item_is_never_fetched_and_its_stored_copy_is_retired(
    monkeypatch: pytest.MonkeyPatch, stored: bool
) -> None:
    import time

    from server.code.app.index.pass_budget import PassBudget
    from server.knowledge.app import source_sync

    retired: list[tuple[str, str]] = []

    async def retire(
        src: KnowledgeSource, uri: str, run: Any, turn: Any, *, mechanism: str = "lookup"
    ) -> None:
        retired.append((uri, mechanism))

    async def fetch() -> str:
        raise AssertionError("a covered item is not fetched")

    monkeypatch.setattr(source_sync, "_retire_moved", retire)
    uri = _uri("https://linear.app/acme/issue/a")
    f = {"id": "page-a", "modifiedTime": "2026-11-30T00:00:00.000Z"}
    prior = {"source_uri": uri, "source_revision": "2026-11-01T00:00:00.000Z"} if stored else None
    start = time.monotonic()
    run = source_sync.Pass(budget=PassBudget(start, start + 60.0), left=5)
    turn = source_sync.TurnResult()
    cover = _Covers()
    with source_covering.bound(cover):  # type: ignore[arg-type]
        assert await source_sync.sync_item(PERSON, f, uri, prior, run, turn, fetch)
    assert retired == ([(uri, "scope_change")] if stored else [])
    assert cover.covered == 1 and run.left == 5 and turn.unchanged == 0
