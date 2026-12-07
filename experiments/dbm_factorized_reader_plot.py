"""Figure for experiments/dbm_factorized_reader.py: deep weight scale each rule reaches, against how unsure a string leaves its level-1 code.
Usage: python experiments/dbm_factorized_reader_plot.py   (reads reports/dbm-factorized-reader.json, writes reports/dbm-factorized-reader.png)"""
import json, pathlib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]; res = json.loads((ROOT / "reports" / "dbm-factorized-reader.json").read_text())["cells"]
B1S = sorted({float(k.split(",")[0][3:]) for k in res}); SS = sorted({float(k.split(",")[1][2:]) for k in res})
ARMS = (("exact", "teacher only, exact posterior", "C7", "-"), ("means_opt", "teacher only, reader passes means (best)", "C3", "-"), ("means_1pass", "teacher only, reader passes means (one pass)", "C3", "--"),
        ("chain_opt", "teacher only, reader passes a sample (best)", "C1", "-"), ("chain_1pass", "teacher only, reader passes a sample (one pass)", "C1", "--"),
        ("judge_opt", "judge + own samples read back (best)", "C0", "-"), ("judge_1pass", "judge + own samples read back (one pass)", "C0", "--"))
w, h = plt.rcParams["figure.figsize"]; fig, axes = plt.subplots(1, len(SS), sharey=True, figsize=(2.6 * w, 1.1 * h), layout="constrained")
for ax, s in zip(axes, SS):
    cells = [res[f"b1={b1},s={s}"] for b1 in B1S]; kappa = [c["kappa"] for c in cells]
    for arm, label, color, ls in ARMS: ax.plot(kappa, [c[arm]["c"] for c in cells], marker="o", color=color, ls=ls, label=label)
    ax.set_title(f"deep strength $s$ = {s:g}"); ax.set_xlabel(r"uncertainty of the level-1 code, $\kappa$")
axes[0].set_ylabel("deep weight scale reached (world = 1)"); fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
out = ROOT / "reports" / "dbm-factorized-reader.png"; fig.savefig(out, dpi=150); print(out)
