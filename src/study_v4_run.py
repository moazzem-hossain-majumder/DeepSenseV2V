"""Sequential Study V4 orchestrator (F15 -> F16 -> conditional F17) enforcing the strict 2-miss / 3-family stop rule."""
import pandas as pd

from src.study_v2_common import build_crossfit_cache, load_val_bundle, update_status
from src.study_v4_common import V4_ROOT, load_f14_picks
from src.study_v4_f15 import run_f15
from src.study_v4_f16 import run_f16
from src.study_v4_f17_gpu import run_f17


def main():
    V4_ROOT.mkdir(parents=True, exist_ok=True)
    cache = build_crossfit_cache()
    val_bundle = load_val_bundle(verify_stage44=True)

    champ_name = "f14_power_aware_f11"
    champ_picks = load_f14_picks()
    consec_misses = 0
    ledger = []
    stop_reason = "completed_3_family_cap"

    # Family 15
    agg15, picks15 = run_f15(cache, val_bundle, champ_picks, champ_name)
    if agg15["v4_win"]:
        champ_name, champ_picks, consec_misses = agg15["method"], picks15, 0
    else:
        consec_misses += 1
    agg15.update(champ_after=champ_name, consec_misses_v4=consec_misses, step=1)
    ledger.append(agg15)
    pd.DataFrame(ledger).to_csv(V4_ROOT / "v4_ledger.csv", index=False)

    # Family 16
    agg16, picks16 = run_f16(cache, val_bundle, champ_picks, champ_name)
    if agg16["v4_win"]:
        champ_name, champ_picks, consec_misses = agg16["method"], picks16, 0
    else:
        consec_misses += 1
    agg16.update(champ_after=champ_name, consec_misses_v4=consec_misses, step=2)
    ledger.append(agg16)
    pd.DataFrame(ledger).to_csv(V4_ROOT / "v4_ledger.csv", index=False)

    # Automatic 2-miss stop check before Family 17
    if consec_misses >= 2:
        stop_reason = "stopped_early_2_consecutive_misses"
        print(f"\n[STOP RULE TRIGGERED] consec_misses={consec_misses} >= 2 after f15 & f16. Skipping f17.", flush=True)
    else:
        agg17, picks17 = run_f17(cache, val_bundle, champ_picks, champ_name)
        if agg17["v4_win"]:
            champ_name, champ_picks, consec_misses = agg17["method"], picks17, 0
        else:
            consec_misses += 1
        agg17.update(champ_after=champ_name, consec_misses_v4=consec_misses, step=3)
        ledger.append(agg17)
        pd.DataFrame(ledger).to_csv(V4_ROOT / "v4_ledger.csv", index=False)

    update_status(active_job=f"study_v4_{stop_reason}", v4_champion=champ_name, consec_misses_v4=consec_misses)
    print(f"\n=== Study V4 Complete ({stop_reason}) | Final Champion: {champ_name} ===", flush=True)


if __name__ == "__main__":
    main()
