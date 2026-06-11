import numpy as np
import matplotlib.pyplot as plt
import Clusters_Ising #the function to find clusters 
from Isingrun import run   #we use the run function to make all the simulation start

Temp=np.array([0.5, 2.5, 5.0])
N_list=np.array([10, 50, 100, 200])
samples = 1 
def compute_clusters_for_task3_3(
    Temp= Temp,
    N_list= N_list,
    burn_in= 2000000,
    wait=1 , #actially this is not needed i'm holding it as 1 as this value will be passed to the function, removing it will give the function a default setting on mcmc
    samples=samples,
    seed=123
):
    
    beta_list = 1.0 / Temp
    clusters_results = {}

    for T, b in zip(Temp, beta_list):
        for N in N_list:
            print(f"\n= Simulating for T={T}, N={N} =")

            # usiamo la tua run di Isingrun.py, senza compute_clusters interno
            snaps, mags = run(
                N=N,
                samples=samples,
                wait=wait,
                burn_in=burn_in,
                beta=b,
                seed=seed,
                debug_delta_cost=False,
                compute_clusters=False,
                verbose=False  # niente display per non riempire la console
            )

            # we're taking the single configuration (samples=1 -> snaps[0] it's a matrix N x N)
            snap = snaps[0]

            # we're using the function defined before
            cluster_sizes = Clusters_Ising.find_clusters(snap)

            clusters_results[(T, N)] = cluster_sizes

            print(f"Number of Clusters: {len(cluster_sizes)}")
            print(f"Cluster Dimension(first 10): {cluster_sizes[:10]}")

    return clusters_results


def plot_loglog_by_T(clusters_results, Temp=Temp, N_fixed=200, bins=30):

    #put together clusters dimension
    all_sizes = []
    for T in Temp:
        all_sizes.extend(clusters_results[(T, N_fixed)])
    all_sizes = np.array(all_sizes, dtype=float)
    #removing zeros reduces errors
    all_sizes = all_sizes[all_sizes > 0]

    if all_sizes.size == 0:
        return

    s_min, s_max = all_sizes.min(), all_sizes.max()

    # se min e max coincidono, allarghiamo un po' il range per evitare problemi
    if s_min == s_max:
        s_min = s_min / 2.0
        s_max = s_max * 2.0

    # bins logaritmici COMUNI a tutti i pannelli
    bin_edges = np.logspace(np.log10(s_min), np.log10(s_max), bins)

    #making a figure for each T 
    fig, axes = plt.subplots(1, len(Temp), figsize=(18, 4), sharey=True)

    for ax, T in zip(axes, Temp):
        sizes = np.array(clusters_results[(T, N_fixed)], dtype=float)
        sizes = sizes[sizes > 0]

        if sizes.size == 0:
            ax.text(0.5, 0.5, "no clusters",
                    transform=ax.transAxes, ha="center", va="center")
        else:
            ax.hist(sizes, bins=bin_edges, edgecolor="black")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(bin_edges[0], bin_edges[-1])

        ax.set_xlabel("Cluster size (log scale)")
        ax.set_title(f"Cluster-size distribution at T = {T:.2f}")

    axes[0].set_ylabel("Count (log scale)")
    plt.tight_layout()
    plt.show()
    
if __name__ == "__main__":
    clusters_results = compute_clusters_for_task3_3()

    #plot the hist for the N chosen
    plot_loglog_by_T(clusters_results, Temp=Temp, N_fixed=100, bins=30)
                