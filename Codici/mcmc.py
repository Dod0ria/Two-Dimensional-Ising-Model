import numpy as np

## Stochastically determine whether to acccept a move according to the
## Metropolis rule (valid for symmetric proposals)
def accept(delta_c, beta):
    ## If the cost doesn't increase, we always accept
    if delta_c <= 0:
        return True
    ## If the cost increases and beta is infinite, we always reject
    if beta == np.inf:
        return False
    ## Otherwise the probability is going to be somwhere between 0 and 1
    p = np.exp(-beta * delta_c)
    ## Returns True with probability p
    return np.random.rand() < p

def mcmc(probl,
    burn_in = 2000, samples = 2000, wait = 10, beta=0.5,         
    seed = None, debug_delta_cost = False,
    track_cost = False, return_stats = False):
    
    ## Optionally set up the random number generator state
    if seed is not None:
        np.random.seed(seed)

    # init
    probl.init_config()
    E = probl.cost()

    # There are two acceptances that can be considered for traking the sampling efficiency:
    # 1) acc_burn: acceptance during the burn-in phase
    cost_history = []
    # 2) acc_meas: acceptance during the measurement phase
    cost_samples = []
    # Both are reported at the end of the function.

    # burn-in phase of the Markov chain
    acc_burn = 0
    for _ in range(burn_in):
        move = probl.propose_move()
        dE = probl.compute_delta_cost(move)
        if debug_delta_cost:
            chk = probl.copy(); 
            chk.accept_move(move)
            assert abs(E + dE - chk.cost()) < 1e-10
        if accept(dE, beta):
            probl.accept_move(move); 
            E += dE; 
            acc_burn += 1
        if track_cost:
            cost_history.append(E) #i want to store the system's enery when it is being burned

    acc_burn /= burn_in

    # Measurement phase with correct waiting time between samples
    snaps = []
    acc_meas = 0
    for t in range(samples):
        for _ in range(wait):
            move = probl.propose_move()
            dE = probl.compute_delta_cost(move)
            if accept(dE, beta):
                probl.accept_move(move); 
                E += dE; 
                acc_meas += 1
            if track_cost:
                cost_history.append(E)

        s = np.asarray(probl.s)
        snaps.append(s.copy())
        if track_cost:
            cost_samples.append(E)
            
    acc_meas /= samples * wait
    
    if return_stats: #we want a readable output to analyze the results of our sample
        stats = {
            "acc_burn" : acc_burn,
            "acc_meas" : acc_meas,
        }
        if track_cost:
            stats["cost_history"] = np.array(cost_history)
            stats["cost_samples"] = np.array(cost_samples)
        return snaps, stats
            
    # print(f"[MCMC] beta={beta:.6f}  acc_burn={acc_burn:.3f}  acc_meas={acc_meas:.3f}")
    return snaps
