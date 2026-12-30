from src.mixing import (
    allocate_quotas,
    plan_source_needs,
    source_actual_tokens,
)


def test_quotas_55_25_15_5_at_2b():
    quotas = allocate_quotas(2_000_000_000, {
        "fineweb2_hq": 0.55,
        "common_corpus": 0.25,
        "hplt3": 0.15,
        "wikidata": 0.05,
    })
    assert quotas == {
        "fineweb2_hq": 1_100_000_000,
        "common_corpus": 500_000_000,
        "hplt3": 300_000_000,
        "wikidata": 100_000_000,
    }
    assert sum(quotas.values()) == 2_000_000_000


def test_quotas_are_integer_and_sum_to_target():
    quotas = allocate_quotas(1001, {"a": 0.5, "b": 0.3, "c": 0.2})
    assert all(isinstance(v, int) for v in quotas.values())
    assert sum(quotas.values()) == 1001


def test_resume_skips_only_sources_at_or_above_quota():
    actuals = {"fineweb2_hq": 1_100_000_000, "common_corpus": 0, "hplt3": 0, "wikidata": 0}
    needs = plan_source_needs(
        2_000_000_000,
        allocate_quotas(2_000_000_000, {
            "fineweb2_hq": 0.55,
            "common_corpus": 0.25,
            "hplt3": 0.15,
            "wikidata": 0.05,
        }),
        actuals,
        fill_shortfall=False,
    )
    assert needs["fineweb2_hq"] == 0
    assert needs["common_corpus"] == 500_000_000
    assert needs["hplt3"] == 300_000_000
    assert needs["wikidata"] == 100_000_000
    assert sum(needs.values()) == 900_000_000


def test_spillover_moves_remaining_from_exhausted_source():
    quotas = allocate_quotas(1000, {"a": 0.5, "b": 0.3, "c": 0.2})
    actuals = {"a": 100, "b": 0, "c": 0}
    needs = plan_source_needs(1000, quotas, actuals, fill_shortfall=True,
                             priority_order=["a", "b", "c"],
                             fallback_order=["a", "b", "c"],
                             exhausted_sources={"a"})
    # a is exhausted at 100; b/c quotas are 300/200, remaining 400 spills to b.
    assert needs["a"] == 0
    assert needs["b"] == 700
    assert needs["c"] == 200
    assert sum(needs.values()) + sum(actuals.values()) == 1000


def test_old_manifest_single_source_uses_manifest_total():
    manifest = {"tokens": 198_656, "sources": {"fineweb2_hq": {"docs": 256, "texts": 232}}}
    assert source_actual_tokens(manifest, "fineweb2_hq") == 198_656
    # A legacy aggregate manifest must not leak its total into every source.
    assert source_actual_tokens(manifest, "common_corpus") == 0
    # Multiple sources without token totals are unknown; reprocess with dedup.
    multi = {"tokens": 10, "sources": {"a": {}, "b": {}}}
    assert source_actual_tokens(multi, "a") == 0