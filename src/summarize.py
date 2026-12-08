"""Collect the four pair results into one table (Markdown + JSON)."""
import json, glob, os, statistics

NAMES = {"qwen05": "Qwen2.5-0.5B", "qwen15": "Qwen2.5-1.5B", "smol360": "SmolLM2-360M"}
rows, out = [], []
for p in sorted(glob.glob("../results/*_to_*.json")):
    d = json.load(open(p))
    t = d["test"]
    best_ctrl = max(t[c]["acc"] for c in ("random_rotation", "shuffled_rotation", "mean_key"))
    r = {
        "pair": f'{NAMES[d["donor"]]} -> {NAMES[d["recipient"]]}',
        "facts_kept": d["kept"], "dropped_first_token": d["dropped_first_token"],
        "dropped_answer_in_subject": d["dropped_answer_in_subject"],
        "train": d["facts_per_split"]["train"], "test_swaps": t["rotation"]["n"],
        "layers": d["selected_layers"], "depth": d["selected_depth"],
        "rotation": t["rotation"]["acc"], "rotation_hits": t["rotation"]["hits"],
        "self_swap": t["self_swap"]["acc"], "self_swap_hits": t["self_swap"]["hits"],
        "retention": d["retention_vs_self_swap"], "retention_ci": d["retention_ci95_cluster"],
        "rotation_ci_cluster": d["rotation_ci95_cluster"],
        "random": t["random_rotation"]["acc"], "shuffled": t["shuffled_rotation"]["acc"], "mean_key": t["mean_key"]["acc"],
        "best_control": best_ctrl,
        "ridge": t["ridge"]["acc"], "ridge_rescaled": t["ridge_rescaled"]["acc"],
        "mknn_layers": d["mknn_layers"], "mknn_depth": d["mknn_depth"],
        "rotation_at_mknn": t["rotation_at_mknn_layers"]["acc"], "rotation_at_mknn_hits": t["rotation_at_mknn_layers"]["hits"],
        "macro_rotation": d["macro_rotation"], "macro_self_swap": d["macro_self_swap"],
        "val_acc_selected": d["val_acc_selected"], "seconds": d["seconds"],
        "per_relation": d["per_relation"],
    }
    rows.append(r)

for r in rows:
    print(json.dumps({k: v for k, v in r.items() if k != "per_relation"}))
    print("   per relation:", {k: f'{v["rotation"]}/{v["self_swap"]}/{v["n"]}' for k, v in r["per_relation"].items()})

if rows:
    med = lambda k: statistics.median(r[k] for r in rows)
    print("MEDIANS rotation", med("rotation"), "self", med("self_swap"), "retention", med("retention"),
          "best_control", med("best_control"), "at_mknn", med("rotation_at_mknn"))
json.dump(rows, open("../results/summary.json", "w"), indent=1)
