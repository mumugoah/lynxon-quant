"""运行 p-hacking 演示器，打印 FDR 对照表并写入 samples/phacking_report.md。"""

from __future__ import annotations

from pathlib import Path

from research.phacking import format_fdr_report, run_phacking

ROOT = Path(__file__).resolve().parents[1]
OUT_MD = ROOT / "samples" / "phacking_report.md"

# 演示默认：M 足够大以便 raw FPR 贴近 5%，N 模拟约一年交易日
M = 2000
N = 252
ALPHA = 0.05
SEED = 42


def main() -> None:
    report = run_phacking(m=M, n=N, alpha=ALPHA, seed=SEED)
    text = format_fdr_report(report)
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text(text, encoding="utf-8")
    print(text)
    print(f"wrote {OUT_MD}")


if __name__ == "__main__":
    main()
