# lynxon-quant

A backtesting framework for learning quant finance.

市场数据统一从仓库内的冻结数据集读取，不在测试或研究报告运行时联网：

```python
from data import load_series, load_universe

msft = load_series("MSFT")       # 已复权、USD、统一 OHLCV
tencent = load_series("0700.HK") # 已复权、HKD，成交量已从手数转为股数
universe = load_universe()       # 28 只 AI 上下游港美股标的
```

数据快照与字段说明在 [`data/frozen/README.md`](data/frozen/README.md)。仅在有意更新
快照时运行 `uv run python scripts/build_frozen_data.py`；正常的 pytest、z02 或 z04
报告均只读取已提交的冻结 CSV。

```bash
uv sync            # install deps into .venv
uv run pytest      # run tests
uv run ruff check  # lint
uv run pyright     # type check
```
