"""Pure (DB-free) guard allocation / override helpers.

Every function mutates the passed Guard objects in place and returns the list
of guards that changed so the caller can persist exactly those rows."""
from typing import Dict, Iterable, List, Optional, Tuple

from src.database.models import Guard

AVAILABLE = "AVAILABLE"
ASSIGNED = "ASSIGNED"


def _unassign(g: Guard) -> None:
    g.assigned_zone = None
    g.status = AVAILABLE
    g.manual_override = False


def _assign(g: Guard, zone_id: str, override: bool = False) -> None:
    g.assigned_zone = zone_id
    g.status = ASSIGNED
    g.manual_override = override


def overridden_zones(guards: Iterable[Guard]) -> set:
    return {g.assigned_zone for g in guards if g.manual_override and g.assigned_zone}


def reconcile_guard_count(guards: List[Guard], total: int) -> Tuple[List[Guard], List[Guard]]:
    """Make the roster size equal `total`.

    Returns (new_guards_to_insert, guards_to_delete). When shrinking, guards
    are removed unassigned-first, then non-override, highest id first."""
    total = max(0, int(total))
    cur = len(guards)
    to_add: List[Guard] = []
    to_del: List[Guard] = []
    if total > cur:
        existing = {g.id for g in guards}
        n = 1
        while len(to_add) < total - cur:
            gid = f"GUARD_{n:02d}"
            n += 1
            if gid in existing:
                continue
            to_add.append(Guard(id=gid, name=f"Guard Unit {gid.split('_')[1]}",
                                status=AVAILABLE, assigned_zone=None, manual_override=False))
    elif total < cur:
        order = sorted(
            guards,
            key=lambda g: (g.assigned_zone is not None, g.manual_override, _neg_id(g.id)),
        )
        to_del = order[: cur - total]
    return to_add, to_del


def _neg_id(gid: str):
    # sort so that highest ids come first inside an otherwise equal group
    return tuple(-ord(c) for c in gid)


def apply_auto_allocation(guards: List[Guard], allocation: Dict[str, int]) -> List[Guard]:
    """Reset every non-overridden guard to AVAILABLE, then assign exactly the
    recommended count to each zone (capped by the free pool). Zones that hold
    manually-overridden guards keep exactly their manual guards."""
    changed: Dict[str, Guard] = {}
    locked_zones = overridden_zones(guards)

    for g in guards:
        if not g.manual_override and (g.assigned_zone is not None or g.status != AVAILABLE):
            _unassign(g)
            changed[g.id] = g

    pool = sorted((g for g in guards if not g.manual_override and g.status == AVAILABLE),
                  key=lambda g: g.id)
    for zone_id, count in allocation.items():
        if zone_id in locked_zones:
            continue
        for _ in range(max(0, int(count))):
            if not pool:
                break
            g = pool.pop(0)
            _assign(g, zone_id, override=False)
            changed[g.id] = g
    return list(changed.values())


def apply_manual_override(guards: List[Guard], zone_id: str, n: int) -> Tuple[List[Guard], int]:
    """Assign exactly `n` guards to `zone_id` (as far as the roster allows).

    Source order when growing: AVAILABLE guards first, then guards from zones
    that are NOT manually overridden (never from another overridden zone).
    When n is lower than the current count, surplus guards are released.
    Returns (changed_guards, actual_count_in_zone)."""
    n = max(0, int(n))
    changed: Dict[str, Guard] = {}
    in_zone = sorted((g for g in guards if g.assigned_zone == zone_id), key=lambda g: g.id)

    if len(in_zone) > n:
        # release non-flagged guards first, keep guards that were already overridden
        release = sorted(in_zone, key=lambda g: (g.manual_override, g.id))[: len(in_zone) - n]
        for g in release:
            _unassign(g)
            changed[g.id] = g
        in_zone = [g for g in in_zone if g not in release]
    elif len(in_zone) < n:
        need = n - len(in_zone)
        locked = overridden_zones(guards) - {zone_id}
        free = sorted((g for g in guards
                       if g.assigned_zone is None and g.status == AVAILABLE and not g.manual_override),
                      key=lambda g: g.id)
        stealable = sorted((g for g in guards
                            if g.assigned_zone not in (None, zone_id)
                            and g.assigned_zone not in locked and not g.manual_override),
                           key=lambda g: g.id)
        for g in (free + stealable)[:need]:
            _assign(g, zone_id, override=True)
            changed[g.id] = g
            in_zone.append(g)

    for g in in_zone:
        if not g.manual_override:
            g.manual_override = True
        changed[g.id] = g
    return list(changed.values()), len(in_zone)


def clear_override(guards: List[Guard], zone_id: str) -> List[Guard]:
    """Return a zone to automatic mode (guards stay put until next re-allocation)."""
    changed = []
    for g in guards:
        if g.assigned_zone == zone_id and g.manual_override:
            g.manual_override = False
            changed.append(g)
    return changed


def latest_risk_by_zone(records: Iterable, newest_first: bool = True) -> Dict[str, object]:
    """Pick the newest risk record per zone from a list ordered newest-first
    (default) or oldest-first."""
    out: Dict[str, object] = {}
    for r in records:
        if newest_first:
            out.setdefault(r.zone_id, r)
        else:
            out[r.zone_id] = r
    return out
