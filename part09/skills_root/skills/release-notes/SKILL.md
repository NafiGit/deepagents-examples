---
name: release-notes
description: Write user-facing release notes from a list of merged pull requests. Use when the user asks for a changelog or release notes.
license: MIT
metadata:
  owner: docs-team
---

# Release notes

## Steps
1. Read the PR list the user gives you, or `/changes.txt` if it exists.
2. Group changes into: New, Improved, Fixed. Drop internal refactors.
3. Write one plain sentence per change. Lead with what the user can now do.
4. Save the result to `/release-notes.md`.

## Style
- No marketing words. No exclamation marks.
- Link each line to its PR number, like (#123).
- If a change breaks something, put it first under "Breaking".

## Example
New
- You can export reports as CSV. (#412)
Fixed
- Search no longer drops results with accents. (#398)
