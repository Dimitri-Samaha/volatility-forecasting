"""The walk forward calendar shared by every model that is estimated on data.

Walk forward means: at a date T, estimate the model with what is known at T, forecast the next days
without touching the estimation, then move the date forward and estimate again.

Positions are row numbers (0 is the first trading day). For a table of ``n`` rows:

- the first estimation is done at the end of day ``first_train - 1`` (so ``first_train`` rows are known);
- the model is estimated again every ``refit_every`` rows;
- between two estimations the parameters stay fixed, and a forecast is produced for every row from the
  estimation date up to the day before the next estimation.

A model whose training needs a target that looks ``horizon`` days ahead (HAR, ridge, boosting) can only
use the rows whose target is completely known at T: the rows up to ``T - horizon``. This gap is the
embargo, see ``last_trainable_row``.
"""


def refit_schedule(n: int, first_train: int, refit_every: int) -> list[tuple[int, int]]:
    """List of (estimation row, end row): estimate at the end of row ``pos``, then forecast the rows
    ``pos, pos + 1, ..., end - 1``. The last row of the table is never an estimation row, so it may get no
    forecast; it has no target anyway, since its future is unknown."""
    if first_train < 1 or refit_every < 1:
        raise ValueError("first_train and refit_every must be at least 1")
    if first_train >= n:
        raise ValueError("first_train must be smaller than the number of rows")
    return [(pos, min(pos + refit_every, n)) for pos in range(first_train - 1, n - 1, refit_every)]


def last_trainable_row(pos: int, horizon: int) -> int:
    """Last row that can be used to train a model whose target is the sum over the next ``horizon`` days,
    when the estimation is done at the end of row ``pos``.

    The target of row t uses rows t+1, ..., t+horizon, which are all known only if t + horizon <= pos.
    """
    return pos - horizon
