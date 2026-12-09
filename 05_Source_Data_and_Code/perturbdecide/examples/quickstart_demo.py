"""5-minute quickstart demonstration of PerturbDecide on CD4 (Phase II/IV) vs CF (Phase I)."""
import json
import numpy as np
from perturbdecide import audit_pilot, linear_estimand_variance


def main():
    print("=== PerturbDecide Quickstart Demo ===\n")

    # 1. Saturated high-coverage CD4 screen (400 targets, 1/400 disagreement on Rest->8h)
    a4_actions = ["equivalent"] * 399 + ["defer"]
    a6_actions = ["equivalent"] * 400
    cd4_report = audit_pilot(
        v_treatment=np.full(400, 1.61e-3),
        v_shared_ntc=2.48e-5,
        delta_v_treatment=4.0e-4,
        delta_v_shared_ntc=2.0e-6,
        estimand_use="equivalence",
        actions_baseline=a4_actions,
        actions_candidate=a6_actions,
        power_anchor=0.01045828,
    )
    print("1) Primary CD4 T-cell screen (high-coverage saturated NTC):")
    print(json.dumps(cd4_report, indent=2))

    # 2. Weak-control mouse cardiac fibroblast screen (GSM8151754 ECM, held-out E values)
    cf_report = audit_pilot(
        v_treatment=np.full(5, 0.045),
        v_shared_ntc=0.019272059,
        delta_v_treatment=0.0073428125,
        delta_v_shared_ntc=0.0029588074,
        estimand_use="equivalence",
    )
    print("\n2) Mouse cardiac fibroblast OP2 (GSM8151754 ECM, weak NTC):")
    print(json.dumps(cf_report, indent=2))

    # 3. Zero-sum contrast check (shared NTC cancels identically)
    zero_sum = linear_estimand_variance(
        weights=np.array([0.5, 0.5, -0.5, -0.5]),
        v_treatment=np.full(4, 0.045),
        v_shared_ntc=0.019272059,
    )
    print("\n3) Zero-sum contrast variance decomposition:")
    print(json.dumps(zero_sum, indent=2))


if __name__ == "__main__":
    main()
