#!/usr/bin/env python3
"""Self-contained tests for update_changelog.py.

Runs without network or the ``google-genai`` package (the LLM import in the
script is lazy). Exercises the deterministic pieces that keep the changelog
safe: section splitting, duplicate detection, prefix handling, the fallback
classifier, and the validator that guards LLM output.

Run locally with either:
    python .github/scripts/test_update_changelog.py
    pytest .github/scripts/test_update_changelog.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import update_changelog as uc  # noqa: E402

SAMPLE = """\
# RocketPy Change Log

## [Unreleased] - yyyy-mm-dd

### Added

### Changed

### Fixed

## [v1.13.0] - 2026-07-21

### Added

- ENH: something old [#100](https://github.com/RocketPy-Team/RocketPy/pull/100)
"""


def test_split_roundtrips():
    before, block, after = uc.split_changelog(SAMPLE)
    assert before + block + after == SAMPLE
    assert block.startswith("## [Unreleased]")
    assert "## [v1.13.0]" not in block
    assert "## [v1.13.0]" in after


def test_already_present():
    _, block, after = uc.split_changelog(SAMPLE)
    assert uc.already_present(after, 100) is True
    assert uc.already_present(block, 100) is False
    assert uc.already_present(block, 999) is False


def test_detect_prefix():
    assert uc.detect_prefix("BUG: fix a thing") == "BUG"
    assert uc.detect_prefix("BUG/MNT: pre-release review fixes") == "BUG/MNT"
    assert uc.detect_prefix("Add a shiny feature") is None


def test_no_double_prefix():
    # The historical bug: a title already carrying a prefix must not gain another.
    entry = uc.build_entry("BUG/MNT: pre-release fixes", 1074, "ENH", "BUG/MNT")
    assert entry.startswith("- BUG/MNT: pre-release fixes ")
    assert "ENH:" not in entry
    assert "[#1074](https://github.com/RocketPy-Team/RocketPy/pull/1074)" in entry


def test_build_entry_adds_prefix_when_missing():
    entry = uc.build_entry("Add a shiny feature", 200, "ENH", None)
    assert entry.startswith("- ENH: Add a shiny feature ")


def test_fallback_routing():
    # Bug label -> Fixed
    section, prefix, _ = uc.fallback_section_and_prefix("Fix crash", "Bug,Flight")
    assert section == "### Fixed" and prefix == "BUG"
    # Refactor label -> Changed
    section, _, _ = uc.fallback_section_and_prefix("Tidy internals", "Refactor")
    assert section == "### Changed"
    # Existing prefix wins the routing even without a matching label
    section, prefix, existing = uc.fallback_section_and_prefix("BUG: oops", "")
    assert section == "### Fixed" and existing == "BUG"
    # Default
    section, prefix, _ = uc.fallback_section_and_prefix("New capability", "Enhancement")
    assert section == "### Added" and prefix == "ENH"


def test_fallback_update_inserts_once_under_right_section():
    _, block, _ = uc.split_changelog(SAMPLE)
    updated = uc.fallback_update(block, "BUG: fix a thing", 321, "Bug")
    assert updated.count("[#321]") == 1
    fixed = updated.split("### Fixed", 1)[1]
    assert "- BUG: fix a thing" in fixed
    # Not misplaced under Added.
    added = updated.split("### Added", 1)[1].split("### Changed", 1)[0]
    assert "[#321]" not in added


def test_ensure_section_inserts_in_canonical_order():
    _, block, _ = uc.split_changelog(SAMPLE)
    # SAMPLE has Added/Changed/Fixed but no Removed subsection.
    lines = uc.ensure_section(block.splitlines(keepends=True), "### Removed")
    joined = "".join(lines)
    # Removed must sit after Changed and before Fixed.
    assert (
        joined.index("### Changed")
        < joined.index("### Removed")
        < joined.index("### Fixed")
    )


def test_validator_accepts_good_output():
    _, block, _ = uc.split_changelog(SAMPLE)
    good = block.replace(
        "### Fixed\n",
        "### Fixed\n\n- BUG: fix it [#500](https://github.com/RocketPy-Team/RocketPy/pull/500)\n",
    )
    assert uc.validate_llm_block(block, good, 500) is None


def test_validator_rejects_dropped_entry():
    old = block_with_entry()
    # New block loses the pre-existing entry.
    new = "## [Unreleased] - yyyy-mm-dd\n\n### Fixed\n\n- BUG: new [#500](https://github.com/RocketPy-Team/RocketPy/pull/500)\n\n"
    assert uc.validate_llm_block(old, new, 500) is not None


def test_validator_rejects_dropped_breaking_changes():
    # The PR is also linked under Fixed, so its link survives there.
    old = block_with_breaking_change()
    new = add_fixed_entry(old).replace(BREAKING_SECTION, "")
    assert uc.validate_llm_block(old, new, 500) is not None


def test_validator_rejects_entry_moved_to_another_subsection():
    old = block_with_breaking_change()
    new = add_fixed_entry(old).replace("### Breaking changes", "### Changed")
    assert uc.validate_llm_block(old, new, 500) is not None


def test_validator_accepts_new_entry_next_to_breaking_changes():
    old = block_with_breaking_change()
    assert uc.validate_llm_block(old, add_fixed_entry(old), 500) is None


def test_validator_rejects_reworded_entry():
    # Every link survives, but the description of an old entry does not.
    old = block_with_two_entries()
    new = add_fixed_entry(old).replace("BUG: first", "BUG: something else")
    assert uc.validate_llm_block(old, new, 500) is not None


def test_validator_rejects_reworded_second_line():
    old = block_with_two_entries()
    new = add_fixed_entry(old).replace("  More details.", "  Other details.")
    assert uc.validate_llm_block(old, new, 500) is not None


def test_validator_rejects_rewording_while_appending_link():
    old = block_with_two_entries()
    new = old.replace(FIRST_ENTRY, f"- BUG: reworded {link(201)} {link(500)}\n")
    assert uc.validate_llm_block(old, new, 500) is not None


def test_validator_rejects_extra_entry_without_link():
    old = block_with_two_entries()
    new = add_fixed_entry(old).replace(FIRST_ENTRY, FIRST_ENTRY + "- BUG: extra\n")
    assert uc.validate_llm_block(old, new, 500) is not None


def test_validator_accepts_link_appended_to_existing_entry():
    old = block_with_two_entries()
    new = old.replace(link(201), f"{link(201)} {link(500)}")
    assert uc.validate_llm_block(old, new, 500) is None


def test_validator_rejects_link_appended_outside_a_bullet():
    old = block_with_two_entries().replace(
        "### Fixed\n\n", "<!-- Newest first -->\n\n### Fixed\n\n<!-- Bugs -->\n"
    )
    for line in (
        "## [Unreleased] - yyyy-mm-dd",
        "<!-- Newest first -->",
        "<!-- Bugs -->",
    ):
        new = old.replace(line, f"{line} {link(500)}")
        assert new != old
        assert uc.validate_llm_block(old, new, 500) is not None, line


def test_validator_rejects_new_entry_outside_a_bullet():
    _, old, _ = uc.split_changelog(SAMPLE)
    entry = f"- BUG: x {link(500)}\n"
    for header, line in (
        ("### Added\n", entry + "\n### Added\n"),
        ("### Fixed\n", f"### Fixed {link(500)}\n"),
        ("### Fixed\n", f"### Fixed\n\n<!-- {link(500)} -->\n"),
    ):
        new = old.replace(header, line)
        assert new != old
        assert uc.validate_llm_block(old, new, 500) is not None, line


def test_validator_accepts_link_appended_to_second_line():
    old = block_with_two_entries()
    new = old.replace("  More details.\n", f"  More details. {link(500)}\n")
    assert new != old
    assert uc.validate_llm_block(old, new, 500) is None


def test_validator_rejects_link_inserted_inside_an_entry():
    old = block_with_two_entries().replace("More details.", "<!-- More details. -->")
    for before, after in (
        ("/pull/201)", f"/pull/ {link(500)}201)"),
        ("BUG: first", f"BUG: fi {link(500)}rst"),
        ("More details.", f"More details. {link(500)}"),
    ):
        new = old.replace(before, after)
        assert new != old
        assert uc.validate_llm_block(old, new, 500) is not None, after


def test_validator_rejects_entry_moved_out_of_unknown_subsection():
    header = "### Performance\n\n"
    old = block_with_two_entries().replace(SECOND_ENTRY, f"\n{header}{SECOND_ENTRY}")
    new = old.replace(f"\n{header}{SECOND_ENTRY}", f"{SECOND_ENTRY}\n{header}")
    assert new != old
    assert uc.validate_llm_block(old, add_fixed_entry(new), 500) is not None
    assert uc.validate_llm_block(old, add_fixed_entry(old), 500) is None


def test_validator_rejects_reordered_comment_lines():
    comment, swapped = (
        "<!-- Add changes\nNewest first -->\n",
        "Newest first -->\n<!-- Add changes\n",
    )
    for header in ("## [Unreleased] - yyyy-mm-dd\n\n", "### Fixed\n\n"):
        old = block_with_two_entries().replace(header, f"{header}{comment}\n")
        good = old.replace(SECOND_ENTRY, f"- BUG: x {link(500)}\n{SECOND_ENTRY}")
        assert uc.validate_llm_block(old, good, 500) is None
        new = good.replace(comment, swapped)
        assert new != good
        assert uc.validate_llm_block(old, new, 500) is not None, header


def test_validator_rejects_new_entry_that_leaves_its_bullet():
    old = block_with_two_entries()
    for line in (" ## [v9.9.9] - 2030-01-01", " <!--", " ```", "  # Title", "  <!-- x"):
        new = add_fixed_entry(old).replace(f"{link(500)}\n", f"{link(500)}\n{line}\n")
        assert new != add_fixed_entry(old)
        assert uc.validate_llm_block(old, new, 500) is not None, line


def test_validator_rejects_new_entry_that_starts_a_comment_or_header():
    old = block_with_two_entries()
    for start in ("<!-- ", "<!-- x --> ", "# ", "### "):
        new = add_fixed_entry(old).replace("- BUG: x", f"- {start}BUG: x")
        assert new != add_fixed_entry(old)
        assert uc.validate_llm_block(old, new, 500) is not None, start


def test_validator_rejects_bullets_inside_a_comment():
    entry = f"- BUG: x {link(500)}\n"
    old = block_with_two_entries().replace(
        FIRST_ENTRY, f"<!-- a\n\nb -->\n{FIRST_ENTRY}"
    )
    good = old.replace(FIRST_ENTRY, entry + FIRST_ENTRY)
    assert uc.validate_llm_block(old, good, 500) is None
    hidden_new = old.replace("<!-- a\n", f"<!-- a\n{entry}")
    assert uc.validate_llm_block(old, hidden_new, 500) is not None
    hidden_old = good.replace(FIRST_ENTRY, "").replace(
        "<!-- a\n", f"<!-- a\n{FIRST_ENTRY}"
    )
    assert uc.validate_llm_block(old, hidden_old, 500) is not None


def test_validator_accepts_new_entry_after_a_quoted_comment_marker():
    old = block_with_entry().replace("keep me", "support `<!--` in names")
    assert "`<!--`" in old
    assert uc.validate_llm_block(old, add_fixed_entry(old), 500) is None
    fallback = uc.fallback_update(old, "BUG: x", 500, "Bug")
    assert uc.validate_llm_block(old, fallback, 500) is None
    new = old.replace("### Fixed\n", f"### Fixed {link(500)}\n")
    assert new != old
    assert uc.validate_llm_block(old, new, 500) is not None


def test_validator_accepts_new_entry_with_second_line():
    old = block_with_two_entries()
    for entry in (f"- BUG: x {link(500)}\n  Details.\n", f"- BUG: x\n  {link(500)}\n"):
        new = old.replace(FIRST_ENTRY, entry + FIRST_ENTRY)
        assert uc.validate_llm_block(old, new, 500) is None, entry


def test_validator_rejects_new_entry_under_breaking_changes():
    old = block_with_breaking_change()
    for before, after in (
        ("- Results change.", f"- BUG: x {link(500)}\n- Results change."),
        (
            f"- Results change. {link(200)}",
            f"- Results change. {link(200)} {link(500)}",
        ),
    ):
        new = old.replace(before, after)
        assert new != old
        assert uc.validate_llm_block(old, new, 500) is not None, after


def test_validator_rejects_subsections_out_of_order():
    old = block_with_breaking_change()
    new = add_fixed_entry(old).replace(BREAKING_SECTION, "") + BREAKING_SECTION
    assert uc.validate_llm_block(old, new, 500) is not None
    new = new.replace("### Breaking changes\n", "### Breaking changes \n")
    assert uc.validate_llm_block(old, new, 500) is not None


def test_validator_accepts_reordered_entries():
    old = block_with_two_entries()
    new = old.replace(FIRST_ENTRY + SECOND_ENTRY, SECOND_ENTRY + FIRST_ENTRY)
    assert new != old
    assert uc.validate_llm_block(old, add_fixed_entry(new), 500) is None


def test_fallback_update_keeps_breaking_changes_first():
    old = "## [Unreleased] - yyyy-mm-dd\n\n" + BREAKING_SECTION
    updated = uc.fallback_update(old, "ENH: new thing", 500, "")
    assert BREAKING_SECTION in updated
    assert updated.index("### Breaking changes") < updated.index("### Added")


def test_validator_rejects_missing_new_ref():
    _, block, _ = uc.split_changelog(SAMPLE)
    assert uc.validate_llm_block(block, block, 500) is not None  # no new ref at all


def test_validator_rejects_leaked_version_header():
    _, block, _ = uc.split_changelog(SAMPLE)
    leaked = (
        "## [Unreleased] - yyyy-mm-dd\n\n### Fixed\n\n"
        "- BUG: x [#500](https://github.com/RocketPy-Team/RocketPy/pull/500)\n\n"
        "## [v1.13.0] - 2026-07-21\n"
    )
    assert uc.validate_llm_block(block, leaked, 500) is not None


def test_validator_rejects_runaway_growth():
    _, block, _ = uc.split_changelog(SAMPLE)
    huge = (
        "## [Unreleased] - yyyy-mm-dd\n\n### Fixed\n\n"
        "- BUG: x [#500](https://github.com/RocketPy-Team/RocketPy/pull/500)\n"
        + ("x" * (uc.MAX_BLOCK_GROWTH + 50))
    )
    assert uc.validate_llm_block(block, huge, 500) is not None


BREAKING_SECTION = (
    "### Breaking changes\n\n"
    "- Results change. [#200](https://github.com/RocketPy-Team/RocketPy/pull/200)\n\n"
)


def link(number):
    return f"[#{number}](https://github.com/RocketPy-Team/RocketPy/pull/{number})"


FIRST_ENTRY = f"- BUG: first {link(201)}\n"
SECOND_ENTRY = f"- BUG: second {link(202)}\n  More details.\n"


def block_with_two_entries():
    return (
        "## [Unreleased] - yyyy-mm-dd\n\n### Fixed\n\n"
        + FIRST_ENTRY
        + SECOND_ENTRY
        + "\n"
    )


def block_with_breaking_change():
    return (
        "## [Unreleased] - yyyy-mm-dd\n\n" + BREAKING_SECTION + "### Fixed\n\n"
        "- BUG: old [#200](https://github.com/RocketPy-Team/RocketPy/pull/200)\n\n"
    )


def add_fixed_entry(block):
    entry = "- BUG: x [#500](https://github.com/RocketPy-Team/RocketPy/pull/500)\n"
    return block.replace("### Fixed\n\n", "### Fixed\n\n" + entry)


def block_with_entry():
    return (
        "## [Unreleased] - yyyy-mm-dd\n\n### Added\n\n"
        "- ENH: keep me [#200](https://github.com/RocketPy-Team/RocketPy/pull/200)\n\n"
        "### Fixed\n\n"
    )


def _run_all():
    tests = [
        v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)
    ]
    failures = 0
    for test in tests:
        try:
            test()
            print(f"  ok   {test.__name__}")
        except AssertionError as exc:
            failures += 1
            print(f"  FAIL {test.__name__}: {exc}")
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(_run_all())
