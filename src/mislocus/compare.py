"""Place evaluated settings next to the paper's settings, metric by metric, with ranks (1 = best)."""
from __future__ import annotations

import pandas as pd

LOWER_IS_BETTER = {'control_rate'}


def table(res: pd.DataFrame, paper: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    """Rows: every paper setting (its published values) and every non-paper setting of ``res``; one column per task/metric
    plus its rank among all rows."""
    mine = res[~res['paper']] if 'paper' in res else res
    rows = pd.concat([paper.assign(source='paper'), mine.assign(source='yours')], ignore_index=True)
    keep = ['setting', 'task', 'source'] + [m for m in metrics if m in rows.columns]
    wide = rows[keep].pivot_table(index=['setting', 'source'], columns='task', values=[m for m in metrics if m in rows.columns], aggfunc='first')
    wide.columns = [f'{task}_{metric}' for metric, task in wide.columns]
    wide = wide.reset_index()
    for c in [c for c in wide.columns if c not in ('setting', 'source')]:
        wide[c + '_rank'] = wide[c].rank(ascending=c.split('_', 1)[1] in LOWER_IS_BETTER, method='min')
    order = [c for m in metrics for t in ('xgb', 'pa') for c in (f'{t}_{m}', f'{t}_{m}_rank') if c in wide.columns]
    return wide[['setting', 'source'] + order].sort_values(['source', 'setting'], ascending=[False, True]).reset_index(drop=True)
