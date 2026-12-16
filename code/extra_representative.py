"""Patient-clustered bootstrap CIs on the prevalence-representative test sets (cohort test images plus the
'unknown'-diagnosis benign images of the same test patients). Run from the results folder."""
import json, numpy as np, pandas as pd, sasc_lib as L
from sklearn.metrics import roc_auc_score, average_precision_score
N = ["A_image", "B_seg", "C_meta", "D_seg_meta", "E_convnext_only", "F_vit_only"]
load = lambda n, part: pd.concat([pd.read_csv(f"cv/{n}/fold{k}/{part}_predictions.csv") for k in range(1, 6)], ignore_index=True)
D = {n: pd.concat([load(n, "test"), load(n, "test_extra")], ignore_index=True).sort_values("image").reset_index(drop=True) for n in N}
W = D["A_image"][["image", "patient_id", "y_true"]].copy()
for n in N: W[n] = D[n].y_prob.values
g = W.groupby("patient_id").indices; keys = list(g); idx = [g[k] for k in keys]; rg = np.random.default_rng(42)
S = [np.concatenate([idx[i] for i in rg.integers(0, len(keys), len(keys))]) for _ in range(1000)]
y = W.y_true.values; out = {"images": len(W), "melanomas": int(y.sum()), "patients": len(keys), "prevalence": float(y.mean()), "models": {}, "differences": {}}
for n in N:
    bs = np.array([(roc_auc_score(y[i], W[n].values[i]), average_precision_score(y[i], W[n].values[i])) for i in S])
    out["models"][n] = {"AUROC": roc_auc_score(y, W[n]), "AUROC_CI": L.ci(bs[:, 0]), "AP": average_precision_score(y, W[n]), "AP_CI": L.ci(bs[:, 1])}
for a, b in [("B_seg", "A_image"), ("D_seg_meta", "C_meta"), ("C_meta", "A_image"), ("D_seg_meta", "B_seg"), ("F_vit_only", "A_image"), ("E_convnext_only", "A_image")]:
    f = lambda i: roc_auc_score(y[i], W[a].values[i]) - roc_auc_score(y[i], W[b].values[i])
    bs = np.array([f(i) for i in S]); out["differences"][f"{a}-{b}"] = {"estimate": f(np.arange(len(y))), "CI": L.ci(bs), "p": L.boot_p(bs)}
ex, te = load("A_image", "test_extra"), load("A_image", "test")
out["mean_prob_model_A"] = {"unknown_dx_benign": float(ex.y_prob.mean()), "specific_dx_benign": float(te[te.y_true == 0].y_prob.mean()), "melanoma": float(te[te.y_true == 1].y_prob.mean())}
L.save_json(out, "stats/T5b_representative_test_bootstrap.json"); print(json.dumps(out, indent=1, default=float))
