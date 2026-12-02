"""Parity check: sdm.models.TabICLv2 / KumoTabular against soda-inria/tabicl.

Runs on CPU in float32. Writes journal/02-parity-check/results.json.
"""

import json
import os
import platform
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits, make_classification
from sklearn.model_selection import train_test_split

import sdm
import sdm.processing as sp
from sdm import Task
from tabicl import TabICLClassifier, TabICLRegressor

warnings.filterwarnings("ignore")
torch.manual_seed(0)
OUT = Path(__file__).parent / "journal" / "02-parity-check"
OUT.mkdir(parents=True, exist_ok=True)
R = {}


def stats(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    d = np.abs(a - b)
    return {
        "max_abs_diff": float(d.max()),
        "mean_abs_diff": float(d.mean()),
        "ref_abs_max": float(np.abs(a).max()),
    }


def datasets():
    X, y = load_breast_cancer(return_X_y=True)
    yield "breast_cancer (2 classes, 30 cols)", "clf", *train_test_split(X, y, test_size=0.3, random_state=0)
    X, y = load_digits(return_X_y=True)
    X, y = X[:800], y[:800]  # keep peak memory well below the 15 GB limit
    yield "digits (10 classes, 64 cols)", "clf", *train_test_split(X, y, test_size=0.3, random_state=0)
    X, y = make_classification(
        n_samples=1000, n_features=20, n_informative=15, n_classes=25, n_clusters_per_class=1, random_state=0
    )
    yield "synthetic (25 classes, 20 cols)", "clf", *train_test_split(X, y, test_size=0.3, random_state=0)
    X, y = load_diabetes(return_X_y=True)
    yield "diabetes (regression, 10 cols)", "reg", *train_test_split(X, y, test_size=0.3, random_state=0)


def fit_upstream(kind, Xtr, ytr):
    cls = TabICLClassifier if kind == "clf" else TabICLRegressor
    est = cls(device="cpu", use_amp=False, use_fa3=False, n_estimators=8, random_state=42)
    est.fit(Xtr, ytr)
    return est


# --- 1. Network parity on identical preprocessed tensors -------------------
sdm_models = {
    "clf": sdm.models.TabICLv2(task="classification", device="cpu"),
    "reg": sdm.models.TabICLv2(task="regression", device="cpu"),
}
nets = {
    "clf": sdm_models["clf"].models[Task.classification],
    "reg": sdm_models["reg"].models[Task.regression],
}

R["network_parity"] = {}
R["cls_columns"] = {}
upstream = {}
for name, kind, Xtr, Xte, ytr, yte in datasets():
    est = fit_upstream(kind, Xtr, ytr)
    upstream[name] = (est, kind, Xtr, Xte, ytr, yte)
    data = est.ensemble_generator_.transform(Xte, mode="both")

    # Count column sequences entering the first upstream column block.
    seen = []
    blk = est.model_.col_embedder.tf_col.blocks[0].multihead_attn1
    hook = blk.register_forward_hook(lambda m, args, out: seen.append(tuple(out.shape)))

    res = []
    for norm, (Xs, ys) in data.items():
        Xs_t = torch.from_numpy(Xs).float()
        ys_t = torch.from_numpy(ys).float()
        with torch.no_grad():
            up = est.model_(
                X=Xs_t, y_train=ys_t, return_logits=True, softmax_temperature=0.9,
                inference_config=est.inference_config_,
            ).float()
        if kind == "clf":
            ncls = int(ys.max()) + 1
            y_in, kw = ys_t.long(), {"num_classes": ncls}
        else:
            y_in, kw = ys_t, {}
        with torch.no_grad():
            mine = nets[kind](Xs_t.clone(), y_in, **kw)
        # The autograd (out-of-place) path keeps all activations: one member only.
        with torch.enable_grad():
            mine_grad = nets[kind](Xs_t[:1].clone(), y_in[:1], **kw).detach()
        if kind == "clf":
            mine, mine_grad = mine[..., :ncls], mine_grad[..., :ncls]
        entry = {
            "norm": norm,
            "members": int(Xs.shape[0]),
            "sdm_nograd_vs_tabicl": stats(up, mine),
            "sdm_grad_vs_tabicl": stats(up[:1], mine_grad),
            "sdm_nograd_vs_sdm_grad": stats(mine_grad, mine[:1]),
        }
        if kind == "clf":
            pu = torch.softmax(up / 0.9, -1)
            pm = torch.softmax(mine / 0.9, -1)
            entry["prob_sdm_vs_tabicl"] = stats(pu, pm)
            entry["argmax_agreement"] = float((pu.argmax(-1) == pm.argmax(-1)).float().mean())
            if ncls > 10:
                # Upstream returns T*log(p + 1e-6); sdm returns T*log(p).
                p_up = torch.exp(up / 0.9) - 1e-6
                p_me = torch.exp(mine / 0.9)
                entry["hier_prob_after_removing_floor"] = stats(p_up, p_me)
                entry["hier_prob_raw_exp"] = stats(torch.exp(up / 0.9), p_me)
        res.append(entry)
    hook.remove()
    R["network_parity"][name] = res
    R["cls_columns"][name] = {
        "real_columns_after_filter": int(next(iter(data.values()))[0].shape[-1]),
        "column_sequences_in_first_block_per_table": int(seen[0][-3]) if len(seen[0]) > 3 else int(seen[0][0]),
        "first_block_output_shape": list(seen[0]),
    }
    print(name, json.dumps(res, indent=1)[:1500], flush=True)

# --- 2. sdm KV cache: fit/predict vs forward, and FP8 cache ----------------
R["sdm_cache"] = {}
for name, (est, kind, Xtr, Xte, ytr, yte) in upstream.items():
    cols = [f"c{i}" for i in range(Xtr.shape[1])]
    dtr = pd.DataFrame(Xtr, columns=cols).astype("float32")
    dte = pd.DataFrame(Xte, columns=cols).astype("float32")
    st = {c: "numerical" for c in cols}
    xtr = sdm.TableTensor.from_pandas(dtr, st)
    xte = sdm.TableTensor.from_pandas(dte, st)
    ydf = pd.DataFrame({"t": ytr if kind == "reg" else ytr.astype("int64")})
    if kind == "reg":
        ydf = ydf.astype("float32")
    yt = sdm.TableTensor.from_pandas(ydf, {"t": "numerical" if kind == "reg" else "categorical"})
    model = sdm_models[kind]
    g = lambda: torch.Generator().manual_seed(0)
    out = model(x_context=xtr, y_context=yt, x_query=xte, num_estimators=8, generator=g())
    model.fit(xtr, yt, num_estimators=8, generator=g())
    pred = model.predict(xte)
    entry = {"predict_vs_forward": stats(out.numerical, pred.numerical)}
    try:
        model.fit(xtr, yt, num_estimators=8, generator=g(), kv_cache_dtype="fp8_per_head")
        p8 = model.predict(xte)
        entry["fp8_cache_vs_forward"] = stats(out.numerical, p8.numerical)
        if kind == "clf":
            entry["fp8_argmax_agreement"] = float(
                (out.numerical.argmax(-1) == p8.numerical.argmax(-1)).float().mean()
            )
    except Exception as e:  # noqa: BLE001
        entry["fp8_cache_error"] = f"{type(e).__name__}: {e}"[:300]
    model.clear()

    # --- 3. End to end, default pipelines on both sides --------------------
    if kind == "clf":
        up = est.predict_proba(Xte)
        classes = [int(c) for c in out.numerical_columns]
        mine = out.numerical.numpy()[:, np.argsort(classes)]
        entry["end_to_end_prob"] = stats(up, mine)
        entry["end_to_end_argmax_agreement"] = float((up.argmax(1) == mine.argmax(1)).mean())
        entry["accuracy_tabicl"] = float((est.classes_[up.argmax(1)] == yte).mean())
        entry["accuracy_sdm"] = float((np.sort(classes)[mine.argmax(1)] == yte).mean())
        # Same seed, different ensemble draws inside tabicl, as a noise reference.
        est2 = TabICLClassifier(device="cpu", use_amp=False, use_fa3=False, n_estimators=8, random_state=7)
        up2 = est2.fit(Xtr, ytr).predict_proba(Xte)
        entry["tabicl_seed42_vs_seed7_prob"] = stats(up, up2)
    else:
        up = est.predict(Xte, output_type="mean")
        mine = out.numerical.numpy().mean(-1)
        entry["end_to_end_mean"] = stats(up, mine)
        entry["rmse_tabicl"] = float(np.sqrt(((up - yte) ** 2).mean()))
        entry["rmse_sdm"] = float(np.sqrt(((mine - yte) ** 2).mean()))
        est2 = TabICLRegressor(device="cpu", use_amp=False, use_fa3=False, n_estimators=8, random_state=7)
        up2 = est2.fit(Xtr, ytr).predict(Xte, output_type="mean")
        entry["tabicl_seed42_vs_seed7_mean"] = stats(up, up2)
    R["sdm_cache"][name] = entry
    print(name, json.dumps(entry, indent=1), flush=True)

# --- 4. Preprocessing drift: Yeo-Johnson on the same standardized input ----
est, kind, Xtr, Xte, ytr, yte = upstream["breast_cancer (2 classes, 30 cols)"]
pp = est.ensemble_generator_.preprocessors_["power"]
Xf = est.ensemble_generator_.unique_filter_.transform(Xtr)
Xs = pp.standard_scaler_.transform(Xf)
ref = pp.normalizer_.transform(Xs)
R["power_transform"] = {}
for dt in (torch.float32, torch.float64):
    t = sdm.TableTensor.from_tensor(torch.from_numpy(Xs).to(dt))
    proc = sp.PowerTransform()
    rec = sp.Recipe(features=[proc], target=[], output=[])
    try:
        ex = sp.execution.RecipeExecution(rec)
        yy = sdm.TableTensor.from_tensor(torch.from_numpy(ytr).long().unsqueeze(-1))
        ctx = ex.fit_transform(x=t, y=yy, related_tables=None, num_members=1, context_only_columns=None, generator=None)
        got = ctx[0].x.numerical.numpy()
        R["power_transform"][str(dt)] = {
            "output": stats(ref, got),
            "lambda": stats(pp.normalizer_.lambdas_, proc.lambdas.double().numpy().ravel()),
        }
    except Exception as e:  # noqa: BLE001
        R["power_transform"][str(dt)] = {"error": f"{type(e).__name__}: {e}"[:300]}
print(json.dumps(R["power_transform"], indent=1), flush=True)

# --- 5. Kumo Tabular small: internal consistency ---------------------------
R["kumo_small"] = {}
try:
    kumo = sdm.models.KumoTabular(size="small", device="cpu")
    for name, (est, kind, Xtr, Xte, ytr, yte) in upstream.items():
        cols = [f"c{i}" for i in range(Xtr.shape[1])]
        st = {c: "numerical" for c in cols}
        xtr = sdm.TableTensor.from_pandas(pd.DataFrame(Xtr, columns=cols).astype("float32"), st)
        xte = sdm.TableTensor.from_pandas(pd.DataFrame(Xte, columns=cols).astype("float32"), st)
        ydf = pd.DataFrame({"t": ytr if kind == "reg" else ytr.astype("int64")})
        if kind == "reg":
            ydf = ydf.astype("float32")
        yt = sdm.TableTensor.from_pandas(ydf, {"t": "numerical" if kind == "reg" else "categorical"})
        g = lambda: torch.Generator().manual_seed(0)
        out = kumo(x_context=xtr, y_context=yt, x_query=xte, num_estimators=4, generator=g())
        kumo.fit(xtr, yt, num_estimators=4, generator=g())
        pred = kumo.predict(xte)
        kumo.clear()
        entry = {"predict_vs_forward": stats(out.numerical, pred.numerical)}
        if kind == "clf":
            classes = [int(c) for c in out.numerical_columns]
            p = out.numerical.numpy()[:, np.argsort(classes)]
            entry["accuracy"] = float((np.sort(classes)[p.argmax(1)] == yte).mean())
        else:
            entry["rmse"] = float(np.sqrt(((out.numerical.numpy().mean(-1) - yte) ** 2).mean()))
        R["kumo_small"][name] = entry
        print("kumo", name, entry, flush=True)
    R["kumo_small"]["parameters"] = {
        str(k): sum(p.numel() for p in m.parameters()) for k, m in kumo.models.items()
    }
except Exception as e:  # noqa: BLE001
    R["kumo_small"]["error"] = f"{type(e).__name__}: {e}"[:500]
    print("kumo error", R["kumo_small"]["error"], flush=True)

R["tabiclv2_parameters"] = {k: sum(p.numel() for p in n.parameters()) for k, n in nets.items()}
R["environment"] = {
    "python": sys.version.split()[0],
    "torch": torch.__version__,
    "numpy": np.__version__,
    "scipy": scipy.__version__,
    "scikit-learn": sklearn.__version__,
    "pandas": pd.__version__,
    "device": "cpu",
    "cpu": platform.processor() or platform.machine(),
    "cores": os.cpu_count(),
    "torch_threads": torch.get_num_threads(),
    "sdm_commit": "9eb03956c861bf1468a3fe209fa6e49259ab7cbc",
    "tabicl_commit": "f8bfc761d736ab2cd4cc20334454a443bdcf2c07",
    "command": "pixi run parity",
}
(OUT / "results.json").write_text(json.dumps(R, indent=2))
print("written", OUT / "results.json")
