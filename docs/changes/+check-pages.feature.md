A new `check:` suite page runs a project's own check: `check: {call: "package.module:function", args: {...}}` imports the function, calls it with `args`, and draws the check records it returns as a table; they go into `checks.json` and the verdict with the built-in checks.
* `args` take `{placeholders}` from `defaults:` and `for_each`, so a workflow can hand a check its paths (`{logs}`).
* A function that cannot be imported, raises, or returns no check records makes the page `unevaluated`, never a pass. See "Adding a check" in the checks guide.
* Each run imports the check's module afresh, so an edited check, or one of the same name in another folder now first on `sys.path`, is the one that runs; `checks.json` lists each check's call, file and the file's sha256 under `hooks`.
