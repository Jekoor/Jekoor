"""Data-mix quotas and resume planning.

Weights are token shares of the target. Quotas are allocated with the largest
remainder method so they sum exactly to the target. Actual tokens may exceed a
quota from an older waterfall run; those shards are preserved, not discarded.
"""

from __future__ import annotations

DEFAULT_WEIGHTS = {
    "fineweb2_hq": 0.55,
    "common_corpus": 0.25,
    "hplt3": 0.15,
    "wikidata": 0.05,
}

PRIORITY_ORDER = ["fineweb2_hq", "common_corpus", "hplt3", "wikidata"]
FALLBACK_ORDER = ["fineweb2_hq", "hplt3", "common_corpus", "wikidata"]


def normalize_weights(weights: dict[str, float]) -> dict[str, float]:
    if not weights:
        raise ValueError("weights must not be empty")
    out = {str(k): float(v) for k, v in weights.items()}
    if any(v < 0 for v in out.values()):
        raise ValueError("weights must be non-negative")
    total = sum(out.values())
    if total <= 0:
        raise ValueError("weights must sum to a positive value")
    return {k: v / total for k, v in out.items()}


def allocate_quotas(target_tokens: int, weights: dict[str, float]) -> dict[str, int]:
    """Allocate integer token quotas summing exactly to target_tokens."""
    if target_tokens < 0:
        raise ValueError("target_tokens must be non-negative")
    if target_tokens == 0:
        return {k: 0 for k in weights}
    norm = normalize_weights(weights)
    raw = {k: target_tokens * v for k, v in norm.items()}
    quotas = {k: int(v // 1) for k, v in raw.items()}  # floor
    remainder = target_tokens - sum(quotas.values())
    # Largest fractional parts first; deterministic tie-break by weight/name.
    order = sorted(
        norm,
        key=lambda k: (raw[k] - quotas[k], norm[k], k),
        reverse=True,
    )
    for i in range(remainder):
        quotas[order[i % len(order)]] += 1
    return quotas


def source_actual_tokens(manifest: dict, name: str) -> int:
    """Read a source's token total, including old manifest shapes.

    Old manifests sometimes have only docs/texts. If there is a single source and
    a manifest total, use that total; otherwise 0 (unknown, so resume reprocesses
    with dedup rather than silently skipping).
    """
    sources = manifest.get("sources") or {}
    rec = sources.get(name) or {}
    for key in ("actual_tokens", "tokens", "produced_tokens"):
        if key in rec and rec[key] is not None:
            try:
                return max(0, int(rec[key]))
            except (TypeError, ValueError):
                pass
    if len(sources) == 1:
        only = next(iter(sources))
        # A legacy aggregate manifest has one total, not four source totals.
        # Applying it to every source would make resume think all quotas are
        # already met; only the single recorded source may use it.
        if only == name:
            try:
                return max(0, int(manifest.get("tokens", 0)))
            except (TypeError, ValueError):
                return 0
        return 0
    return 0


def plan_source_needs(
    target_tokens: int,
    quotas: dict[str, int],
    actuals: dict[str, int],
    fill_shortfall: bool = True,
    priority_order: list[str] | None = None,
    fallback_order: list[str] | None = None,
    exhausted_sources: set[str] | None = None,
) -> dict[str, int]:
    """Return additional tokens needed per source.

    Quota deficits are filled first. If fill_shortfall and the total is still
    below target, the remaining budget is assigned to fallback sources and may
    exceed their nominal quotas (spillover). Old shards above quota are kept.
    """
    priority_order = priority_order or PRIORITY_ORDER
    fallback_order = fallback_order or FALLBACK_ORDER
    exhausted = set(exhausted_sources or ())
    existing = sum(max(0, int(actuals.get(s, 0))) for s in quotas)
    remaining = max(0, int(target_tokens) - existing)
    needs = {s: 0 for s in quotas}
    if remaining == 0:
        return needs

    for name in priority_order:
        if remaining <= 0 or name in exhausted:
            continue
        quota_need = max(0, int(quotas.get(name, 0)) - int(actuals.get(name, 0)))
        take = min(quota_need, remaining)
        if take > 0:
            needs[name] += take
            remaining -= take

    if remaining > 0 and fill_shortfall:
        # Spillover: the fallback source may exceed its quota to reach target.
        for name in fallback_order:
            if remaining <= 0 or name in exhausted:
                continue
            needs[name] += remaining
            remaining = 0
    return needs