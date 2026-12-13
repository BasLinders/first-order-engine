# Changelog fragments

Every pull request with a change a user of FOE can see adds one file here. At release time
`python tools/changelog.py build <version>` turns the fragments into the release section of
`CHANGELOG.md` and deletes them. The release notes are written as the work lands, not
reconstructed afterwards.

## One fragment per change

- **Name:** `<slug>.<kind>.md`, e.g. `settings-echo.added.md`. The slug is lowercase letters,
  digits and hyphens. Name it for the change, not the branch.
- **Kind**, in the order a release lists them:

  | Kind | Use for |
  |---|---|
  | `breaking` | a field, key, name or flag code removed or renamed; a type or meaning changed (major release only) |
  | `removed` | something taken out that was deprecated before |
  | `changed` | different output or behaviour for the same call, e.g. new numbers after a method fix |
  | `deprecated` | still works, will go in the next major release |
  | `added` | a new field, function, flag code or option |
  | `fixed` | a bug fix |

- **Content:** the first line is `# <title>`, a short phrase that starts in lowercase. The release
  section renders it as `### Added: <title>`. Below it, the text for users: what changed, who is
  affected and what to do. Headings inside the body start at `####`.
- Write for users of the package and name no other tools (ground rule 2). Internal changes (tests,
  CI, refactors) need no fragment.

## Checks

- `python tools/changelog.py check` validates every fragment; `tests/test_changelog.py` runs it.
- On every pull request, CI checks that the title is a conventional title
  (`<type>(<scope>): <summary>`) and that the pull request adds or changes a fragment. Titles of type
  `docs`, `refactor`, `test`, `ci`, `build`, `chore` or `style` need no fragment (add one anyway when
  users should hear about it). A `!` before the colon
  marks a breaking change and always needs one.

## Releasing

1. `python tools/changelog.py build 2.3.0` (the date defaults to today; `--date` overrides it).
2. Add a summary paragraph under the new heading if the release needs one, and set the version in
   `pyproject.toml` and `foe/core/version.py`.
3. Open the pull request as `chore(release): 2.3.0`.
