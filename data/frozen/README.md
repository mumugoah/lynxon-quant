# 冻结 AI 港美股 OHLCV

本目录是研究、测试和报告唯一使用的市场数据源，覆盖 2021-01-04 至
2024-12-31 的 28 只 AI 上下游标的。`universe.json` 固定标的、市场、板块、
港股每手股数及 CSV 文件名；CSV 文件是提交到仓库的快照，加载时绝不联网。

价格由一次性下载的 Yahoo Finance `Adj Close / Close` 因子同步调整 OHLC，
以消除拆股和现金分红的机械跳空。美股 CSV 保留 Yahoo 风格字段，港股 CSV
使用交易所风格字段并以 `volume_lots` 保存手数；相应适配器会把港股手数转换为
股数。更新快照只能显式运行 `uv run python scripts/build_frozen_data.py`，并同时
审阅 `universe.json` 与 z02 的容差回归基线。
