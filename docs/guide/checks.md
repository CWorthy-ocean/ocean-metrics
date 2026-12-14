# Checks and the verdict

A check judges something about a run or its inputs: NaN in the output, a value out of
range, a forcing field that stopped changing. Every check reports what it found the
same way, as check records, and a suite run gives one verdict from all of them. A
workflow such as a C-Star workplan reads the verdict to decide whether a run goes on.

## Check records

[`om.health`, `om.rivers` and `om.input_health`](run-health.md) each return their
findings as records:

```python
import ocean_metrics as om
from ocean_metrics import checks

h = om.health("my_run")
records = h.checks()
checks.verdict(records)        # "pass", "info", "report", "unevaluated" or "stop"
for r in records:
    if r.level != "pass":
        print(checks.describe(r))
```

A record ({class}`~ocean_metrics.checks.CheckRecord`) has these fields:

| Field | What it holds |
|---|---|
| `id` | the check that made it: `health.range`, `inputs.nonfinite`, `rivers.placement` |
| `source` | what it read: a catalog source, a file or a folder |
| `quantity` | the variable judged (`temp`, `KE`, `river_volume`), or `(all)` |
| `value` | the number judged: a share of cells in percent, a count, a ratio. `None` when the check has no number; a NaN is kept as `None` and makes the record `unevaluated`, unless its check said `stop` |
| `where` | where the finding is: `time`, `lon`, `lat`, `depth` of the worst case |
| `when` | the window the check covered, `start/end` |
| `limit` | the limit that judged it, with its `basis` (why that number) |
| `level` | `pass`, `info`, `report`, `stop`, or `unevaluated` |
| `message` | what was found, in words |

A check also writes a `pass` record for each variable it looked at and found nothing
wrong with, so "checked and fine" is never confused with "not checked".

## Levels and the verdict

| Level | Means |
|---|---|
| `pass` | checked, within its limit |
| `info` | worth knowing, not wrong (a forcing field that is constant everywhere) |
| `report` | outside the report limit: someone should look |
| `stop` | outside the stop limit: a run that gates on its checks should not go on |
| `unevaluated` | the check could not say: its value was NaN, its data could not be read, or the page failed |

The verdict is the worst level of all records, in the order `pass`, `info`, `report`,
`unevaluated`, `stop`. A check that could not say anything is never a pass, and never
stops a run by itself.

The built-in levels:

- **`stop`:** NaN or Inf in an ocean cell, in model output, an input file or the river forcing.
- **`info`:** an input field that is constant at every cell and step.
- **`report`:** everything else a check finds: values out of range in more than 0.1% of ocean cells, copies, all-zero fields, repeated restarts, sudden steps, rivers without a grid cell.

## In a suite

Every `health:`, `rivers:` and `inputs:` page adds its scan's records once, however many
of its figures the suite draws. A run writes them to `checks.json` in the report folder:

```json
{
  "complete": true,
  "verdict": "report",
  "counts": {"pass": 212, "info": 1, "report": 3, "unevaluated": 0, "stop": 0},
  "limits": {"profile": "built-in", "file": null, "sha256": null},
  "modes": null,
  "checks": [{"id": "health.range", "source": "my_run", "quantity": "NO3", "...": "..."}]
}
```

The records are listed worst first. `modes` says whether the run was a test (`--smoke`,
`--only`), so a test-mode verdict is never taken for a real one. A run removes the previous
run's `checks.json` as it starts, and a run that stops partway leaves `"complete": false`,
no verdict, and the records it had made, so a `stop` found before the failure is kept. The run log ends
with the verdict and one line per record that is not `pass` or `info`.

From Python, {func}`~ocean_metrics.suites.run.run_suite` returns the same:

```python
from ocean_metrics.suites.run import run_suite

result = run_suite("mid-run-check.yaml")
result.verdict        # the worst level; None for a suite with no check page
result.checks         # the records
result.checks_file    # <report folder>/checks.json
result.exit_code      # whether the pages drew: not the verdict
```

A check page that fails, or whose source cannot be read, adds an `unevaluated` record
(`id` `health.page`, `inputs.page` or `rivers.page`). The exit code keeps its meaning: it
says whether the pages drew (see [Running a report](suites.md#running-a-report)), and
the verdict says what the checks found.
