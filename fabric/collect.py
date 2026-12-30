# Gathers the summary table of each Caliper report into results/summary.csv (needs pandas, lxml).
import glob, pathlib, pandas as pd
root = pathlib.Path(__file__).parent / "results"
frames = []
for f in sorted(glob.glob(str(root / "report_*.html"))):
    t = next(t for t in pd.read_html(f) if {"Name", "Succ", "Fail"} <= set(t.columns))
    frames.append(t.assign(rep=pathlib.Path(f).stem.split("_")[1]))
if not frames:
    raise SystemExit("no reports found")
a = pd.concat(frames).drop_duplicates(["rep", "Name"])
a.to_csv(root / "summary_all.csv", index=False)
a.drop(columns="rep").groupby("Name", sort=False).agg(["mean", "std"]).round(3).to_csv(root / "summary.csv")
print("wrote", root / "summary.csv")
