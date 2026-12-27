"""Guard the two distinct comparisons in the 1.9.1 result."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_changelog_lists_only_sizes_that_clear_the_null_with_the_lower_bound():
    cells = json.loads((ROOT / "papers/paper1/figures/lif_edge_null_n50.json").read_text())
    passing = set()
    for size, data in cells["verdict"].items():
        lower = data["real_ci95"][0]
        threshold = data["null_abs_p95"]
        assert (lower > threshold) == data["real_ci_lo_above_null_p95"]
        if lower > threshold:
            passing.add(int(size))
    edge = cells["verdict"]["32"]
    assert 0 < edge["real_ci95"][0] < edge["null_abs_p95"] < edge["real_mean_edge"]

    entry = (ROOT / "CHANGELOG.md").read_text().split("## [1.9.1]", 1)[1].split("## [1.9.0]", 1)[0]
    claim = entry.split("`real_ci_lo_above_null_p95` holds", 1)
    assert len(claim) == 2
    sizes = {int(n) for n in re.findall(r"N=(\d+)", re.split(r"[.;]", claim[1], maxsplit=1)[0])}
    assert sizes == passing
