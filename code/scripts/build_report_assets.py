"""Build report tables/plots from saved evidence; never runs training/evaluation."""
from pathlib import Path
import csv
import hashlib
import json
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".cache/report-tools/python"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

OUT = ROOT / "project_records/academic_report"
FIG = OUT / "figures"
EV = OUT / "evidence"
TABLE = OUT / "tables"
for p in (FIG, EV, TABLE):
    p.mkdir(parents=True, exist_ok=True)
R = ROOT / "project_records/reports/results"
M = ROOT / ".cache/github-merged-20261031/project_records/reports/results"
inputs = [
    R / "G3_full_training_review.json",
    R / "G7_holdout_seed42_20261027.json",
    R / "G7_external20_evaluation_20261027.json",
    R / "G7_merged_run_20261031.md",
    R / "G7_cpu_benchmark_20261026.json",
    R / "G7_cpu_memory_benchmark_20261027.json",
    R / "G7_improvement_round1_20261029.md",
    R / "G7_improvement_round2_20261029.md",
    R / "G7_synthetic_ensembles_20261029.json",
    R / "G7_v2_prompt_changes_20261030/result.json",
    M / "G7_itm_gate_holdout_20261030.md",
    M / "G7_itm_gate_holdout_20261030/result.json",
    M / "G7_itm_gate_full_20261030.md",
    ROOT / "project_records/result/tables/training_history_seed42.csv",
]
# Keep the user's formatting rules with the evidence snapshot.
guidelines = ROOT / "writing_guidelines.md"
shutil.copy2(guidelines, EV / "writing_guidelines.md")
manifest = []
for i,p in enumerate(inputs):
    dest = EV / (f"{i:02d}_" + p.name)
    shutil.copy2(p, dest)
    manifest.append({"source":p.relative_to(ROOT).as_posix(), "copy":dest.relative_to(OUT).as_posix(),
                     "sha256":hashlib.sha256(p.read_bytes()).hexdigest()})
(EV / "sources.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

validation = json.loads(inputs[0].read_text(encoding="utf-8"))
holdout = json.loads(inputs[1].read_text(encoding="utf-8"))
def number(x):
    return r"\NA" if x is None else f"{x:.4f}".replace(".", ",")

def write_tabular(name, columns, header, rows):
    # Keep the entire alignment in one input file. LaTeX \input between rows
    # and \bottomrule can leave tokens that break \noalign in newer kernels.
    content = ("\\begin{tabular}{" + columns + "}\n\\toprule\n" +
               header + r" \\" + "\n\\midrule\n" +
               "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    (TABLE / (name + ".tex")).write_text(content, encoding="utf-8")

v = validation["cpu_metrics"]["42"]
for name, values in [("validation", [(k,v[k]) for k in ("mean","ridge","mlp")] + [("clip_cosine",validation["baseline"]["M1"])]),
                     ("test", list(holdout["models"].items()))]:
    labels = {"mean":"Mean","ridge":"Ridge","mlp":"MLP (seed 42)","clip_cosine":"Cosine CLIP"}
    rows = [f'{labels[k]} & {number(x.get("mae"))} & {number(x.get("rmse"))} & {number(x.get("spearman"))} & {number(x["pairwise"]["accuracy"])} \\\\' for k,x in values]
    write_tabular(name, "lrrrr", "Mô hình & MAE & RMSE & Spearman & Pairwise", rows)
seed_rows=[]
for seed in ("42","43","44"):
    row=validation["cpu_metrics"][seed]["mlp"]
    seed_rows.append(f'{seed} & {number(row["mae"])} & {number(row["rmse"])} & {number(row["spearman"])} \\\\')
write_tabular("seeds", "rrrr", "Seed & MAE & RMSE & Spearman", seed_rows)
gate = json.loads((M/"G7_itm_gate_holdout_20261030/result.json").read_text(encoding="utf-8"))["results"]["test"]
gate_rows = []
for key,label in [("mlp","MLP local"),("gate_sqrt","MLP local + gate")]:
    values = [f'{gate[key][metric]:.6f}'.replace(".",",") for metric in ("mae","rmse","spearman")]
    values.append(f'{gate[key]["pairwise"]["accuracy"]:.6f}'.replace(".",","))
    gate_rows.append(label+" & "+" & ".join(values)+r" \\")
write_tabular("gate", "lrrrr", "Phương pháp & MAE & RMSE & Spearman & Pairwise", gate_rows)

plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10, "axes.spines.top":False,"axes.spines.right":False})
with inputs[-1].open(encoding="utf-8-sig") as f:
    hist=list(csv.DictReader(f))
epochs=[int(x["epoch"]) for x in hist]
fig,axs=plt.subplots(1,2,figsize=(9.4,3.6))
for ax,key,label,color in [(axs[0],"train_mse_before_step","MSE train (trước cập nhật)","#236999"),(axs[1],"val_mae","MAE validation","#b55632")]:
    ax.plot(epochs,[float(x[key]) for x in hist],color=color,linewidth=2)
    ax.set_xlabel("Epoch"); ax.set_ylabel(label); ax.grid(alpha=.2)
best=min(hist,key=lambda x:float(x["val_mae"]))
axs[1].axvline(int(best["epoch"]),color="#444444",linestyle="--",label=f'Epoch tốt nhất: {best["epoch"]}')
axs[1].legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG/"learning_curve.pdf"); plt.close(fig)

fig, ax=plt.subplots(figsize=(7.8,3.8))
keys=["mean","ridge","mlp"]
xx=list(range(3))
ax.bar([x-.18 for x in xx],[v[k]["mae"] for k in keys],.36,label="Validation",color="#236999")
ax.bar([x+.18 for x in xx],[holdout["models"][k]["mae"] for k in keys],.36,label="Test gốc",color="#c16d40")
ax.set_xticks(xx,["Mean","Ridge","MLP seed 42"]);ax.set_ylabel("MAE (thấp hơn tốt hơn)")
ax.set_ylim(0,1.12);ax.legend();ax.grid(axis="y",alpha=.2)
fig.tight_layout();fig.savefig(FIG/"baseline_mae.pdf");plt.close(fig)

# Preserve screenshot pixels, attach print-resolution metadata; no content editing.
for p in FIG.glob("web_*.png"):
    im=Image.open(p)
    im.save(p,dpi=(300,300))
    assert im.width >= 300/2.54*15.5
print("PASS: evidence snapshot, source-derived tables, vector plots, 300-DPI screenshot metadata")
