import numpy as np 
import mcmc
import Ising
import Clusters_Ising

def run(N, samples, wait, burn_in, beta, seed=None, debug_delta_cost=False,
        compute_clusters=False, verbose=True):

    # Istanza del problema di Ising
    probl = Ising.Ising(N, seed=seed)

    if verbose:
        print("Initial configuration:")
        print(probl.s)
        probl.display()

    # Running the MCMC with the paramethers choosen
    snaps = mcmc.mcmc(
        probl,
        samples=samples,
        wait=wait,
        burn_in=burn_in,
        beta=beta,
        seed=seed,
        debug_delta_cost=debug_delta_cost
    )  #this is a list of arrays NxN

    snaps = np.asarray(snaps)  # shape: (samples, N, N)

    if verbose: #makes you decide whether to show first config or not 
        print("Final configuration:")
        print(snaps[-1])
        probl.display()


    mags = snaps.mean(axis=(1, 2)) #making the magnetization for each observation

    if compute_clusters: #computing clusters
        clusters_list = [Clusters_Ising.find_clusters(snap) for snap in snaps]
        return snaps, mags, clusters_list

    return snaps, mags
#run(50, 1, 20, 2000000, 1/2.5) #used for task 2.1 of showing the burn in phase respect to T 
#THE LINE UP HEAD WAS USED TO TEST 
