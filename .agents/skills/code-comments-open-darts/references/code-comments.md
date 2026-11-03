## Code comments vs commit messages
- Keep history and evidence OUT of code comments: when a bug appeared, which commit
  introduced it, what the old code did, measurements, timings, test results,
  before/after numbers. That belongs in the commit message.
- Code comments explain the current code: what it does, why it is needed, and which
  requirements or invariants it preserves.
- Do not describe the past or removed versions of the code.
  Put comparisons with earlier implementations in the commit message.
- Simple example:
  - Avoid: "The old code allowed empty names" or "Without this check, empty names would pass."
  - Prefer: "Names must not be empty."
