import numpy as np
import matplotlib.pyplot as plt

import Ising
import mcmc

T_list = [0.5, 2.5, 5.0]  
N_list = [10, 25, 100]       
burn_in = 20000             
samples = 1               
wait = 20                     

# Qui salviamo i risultati, incluse le traiettorie di costo
results = []

# -------------------------------
# LOOP PRINCIPALE MCMC
# -------------------------------
for N in N_list:
    for T in T_list:
        beta = 1.0 / T
        print(f"Running N={N}, T={T}, burn_in={burn_in}")

        # modello Ising
        model = Ising.Ising(N, seed=None)

        # run MCMC
        snaps, stats = mcmc.mcmc(
            model,
            burn_in=burn_in,
            samples=samples,
            wait=wait,
            beta=beta,
            seed=None,
            debug_delta_cost=False,
            track_cost=True,   # necessario per avere cost_history
            return_stats=True,
        )

        acc_burn = stats["acc_burn"]           # acceptance media sul burn-in
        acc_meas = stats["acc_meas"]
        cost_samples = stats["cost_samples"]
        cost_history = stats["cost_history"]   # H(s) per ogni step MCMC

        results.append(
            {
                "N": N,
                "T": T,
                "burn_in": burn_in,
                "acc_burn": acc_burn,
                "acc_meas": acc_meas,
                "cost_samples": cost_samples,
                "cost_history": cost_history,
            }
        )

# ------------------------------------------------------------
# GRAFICI ENERGIA vs MCMC STEP
# per ogni N, una figura con 3 curve (una per ciascuna T)
# e acceptance in legenda
# ------------------------------------------------------------
for N in N_list:
    entries_N = [r for r in results if r["N"] == N]
    if len(entries_N) == 0:
        continue

    plt.figure()

    for e in entries_N:
        T = e["T"]
        acc_burn = e["acc_burn"]
        cost_history = e["cost_history"]
        steps = np.arange(len(cost_history))   # 0 .. burn_in + samples*wait - 1

        # linea "rumorosa" completa nel tempo, come ti piaceva nello screenshot
        plt.plot(
            steps,
            cost_history,
            label=f"T={T}, acc={acc_burn:.3f}",
        )

    plt.xlabel("MCMC step")
    plt.ylabel("Energy H(s)")
    plt.title(f"Energy vs MCMC step (N={N}, burn_in={burn_in})")
    plt.legend(title="Temperature, acceptance")
    plt.tight_layout()
    plt.savefig(f"energy_traj_N{N}_burn{burn_in}.png", dpi=150)
    plt.show()