import numpy as np

def find_clusters(sample):
    N = sample.shape[0]
    mask = np.ones(N**2, dtype=bool)

    done = set()          
    todo = set()
    cluster_sizes = []
    while mask.sum() > 0:
        S = np.arange(N**2)[mask]
        s0 = np.random.choice(S) #i'm choosing a random site
        i0 = s0 // N ; j0 = s0 % N #we get row and column of the site

        # we want to get the sign of the spin we wanna analyze 
        sign = sample[i0, j0]

        # we start to explore...
        todo = {s0}
        count = 1  # ibviously we wanna count in the first spin we are starting from 

        # crescita del cluster
        while len(todo) > 0:
            s = todo.pop() #take the last site in the to do, remove it and analyze it
            i = s // N
            j = s % N

            for di, dj in [(0, 1), (1, 0), (-1, 0), (0, -1)]: #look the adjacent
                ii = (i + di) % N
                jj = (j + dj) % N
                ss = N * ii + jj  #find the spin adjacent

                if sample[ii, jj] != sign: #if i have different sign i skip 
                    continue

                if (ss not in done) and (ss not in todo) and mask[ss]: #if it's the first time encountering the site 
                    todo.add(ss) #we account that we need to analyze ss
                    count += 1 #add to the cluster ss
            done.add(s) #s has been analyzed so add it to done 
            mask[s] = False #also remove it from the mask 
        #we completed a cluster, when the todo, adjacent to the random picked ends (in the while)
        cluster_sizes.append(count)
    return cluster_sizes