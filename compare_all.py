# ============================================================
# compare_all.py
#
# Combines evaluate_error_jax.py's output (analytical FF, BP-NN) and
# evaluate_error_nequip.py's output (NequIP) -- all three scored
# against the SAME 1000-config held-out DFT test set -- into one
# table + bar chart, and prints how much better each model is than
# the next.
#
# Run after both evaluate_error_jax.py (.venv) and
# evaluate_error_nequip.py (mlpot env) have produced their JSON files.
# This script itself only needs numpy/matplotlib, so .venv is fine.
# ============================================================
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import common as C

DISPLAY_NAMES = {
    "analytical": "Classical FF\n(harmonic bond+angle)",
    "bp_nn": "Descriptor NN\n(Behler-Parrinello)",
    "nequip": "NequIP\n(equivariant GNN)",
}
ORDER = ["analytical", "bp_nn", "nequip"]


def load_results():
    jax_results = json.loads((C.RESULTS_DIR / "error_jax_models.json").read_text())
    nequip_results = json.loads((C.RESULTS_DIR / "error_nequip.json").read_text())
    return {**jax_results, **nequip_results}


def main():
    results = load_results()
    rows = [results[k] for k in ORDER]

    print(f"\n{'model':<12} {'E MAE (kcal/mol)':>18} {'F MAE (kcal/mol/A)':>20}")
    print("-" * 52)
    for k in ORDER:
        r = results[k]
        print(f"{k:<12} {r['energy_mae_kcal_mol']:>18.4f} {r['force_mae_kcal_mol_A']:>20.4f}")

    best_e = min(rows, key=lambda r: r["energy_mae_kcal_mol"])
    best_f = min(rows, key=lambda r: r["force_mae_kcal_mol_A"])
    print(f"\nBest energy accuracy: {best_e['name']} ({best_e['energy_mae_kcal_mol']:.4f} kcal/mol)")
    print(f"Best force accuracy:  {best_f['name']} ({best_f['force_mae_kcal_mol_A']:.4f} kcal/mol/A)")

    print("\nRelative to the best model:")
    lines = []
    for k in ORDER:
        r = results[k]
        e_ratio = r["energy_mae_kcal_mol"] / best_e["energy_mae_kcal_mol"]
        f_ratio = r["force_mae_kcal_mol_A"] / best_f["force_mae_kcal_mol_A"]
        line = (f"  {k:<12} energy error is {e_ratio:5.2f}x the best "
                f"({'best' if r is best_e else f'+{(e_ratio-1)*100:.0f}%'});  "
                f"force error is {f_ratio:5.2f}x the best "
                f"({'best' if r is best_f else f'+{(f_ratio-1)*100:.0f}%'})")
        print(line)
        lines.append(line)

    # ---- bar chart: energy MAE and force MAE side by side ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    colors = ["tab:blue", "tab:orange", "tab:green"]

    e_vals = [results[k]["energy_mae_kcal_mol"] for k in ORDER]
    f_vals = [results[k]["force_mae_kcal_mol_A"] for k in ORDER]
    labels = [DISPLAY_NAMES[k] for k in ORDER]

    ax = axes[0]
    bars = ax.bar(labels, e_vals, color=colors)
    ax.set_ylabel("Energy MAE vs. DFT (kcal/mol)")
    ax.set_title("Energy error (lower = better)")
    ax.bar_label(bars, fmt="%.3f")
    ax.set_yscale("log")

    ax = axes[1]
    bars = ax.bar(labels, f_vals, color=colors)
    ax.set_ylabel("Force MAE vs. DFT (kcal/mol/Å)")
    ax.set_title("Force error (lower = better)")
    ax.bar_label(bars, fmt="%.3f")
    ax.set_yscale("log")

    fig.suptitle(f"Ethanol force-field competition vs. rMD17 DFT "
                 f"(N={results['analytical']['n_test']} held-out test configs)")
    fig.tight_layout()
    png = C.RESULTS_DIR / "error_comparison.png"
    fig.savefig(png, dpi=150)
    print(f"\nWrote {png}")

    summary = {
        "results": results,
        "best_energy_model": best_e["name"],
        "best_force_model": best_f["name"],
        "notes": lines,
    }
    out = C.RESULTS_DIR / "comparison_summary.json"
    out.write_text(json.dumps(summary, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
