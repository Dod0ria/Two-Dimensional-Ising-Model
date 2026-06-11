import numpy as np
from copy import deepcopy
from matplotlib import pyplot as plt
import mcmc
class Ising:
    def __init__(self, N, seed = None):
        self.N = N

        ## Optionally set up the random number generator state
        if seed is not None:
            np.random.seed(seed)
    
        # s is the initial configuration vector
        # The spins are arranged over a NxN lattice
        s = np.ones((N,N), dtype=int)
        self.s = s
        self.init_config()

        pass

    ## Initialize (or reset) the current configuration
    def init_config(self):
        N = self.N
        self.s = np.random.choice([-1,1], size=(N,N))
        
        neighbors = np.array([
            (0, 1),   # right
            (0, -1),  # left
            (1, 0),   # down
            (-1, 0)   # up
                ])
        self.neighbors = neighbors
                

    ## Definition of the cost function
    # Here you need to complete the function computing the cost as described in the pdf file
    # The cost function depends on the value of the spins and the values of their nearest neighbors
    def cost(self):
        s = self.s
        neighbors = self.neighbors
        cost = 0
        for dr, dc in neighbors:
            shifted = np.roll(s, shift=(dr, dc), axis=(0, 1))  #i'm creating one matrix for each direction, so that 
            cost += shifted * s #i can do a element-element multiplication for each direction (thanks to np the "rolled" matrix is also NxN)

        return np.sum(cost) / -2  #total cost of the system
   
    ## Compute the extra cost of the move (new-old, negative means convenient)
    # Here you need complete the compute_delta_cost function as explained in the pdf file
    # Check the constant in front of the delta cost
    def compute_delta_cost(self, move):
        n = self.N
        r, c = move
        s = self.s
        new_spin = -s[r, c] 
        neighbors = self.neighbors
        cost = 0
        new_cost = 0
        for dr, dc in neighbors:
            cost -= s[r, c] * s[(r+dr)%n , (c+dc)%n]
            new_cost -=  new_spin * s[(r+dr)%n , (c+dc)%n] #this can be unecessary as the delta can be calcolated as bellow
        return (new_cost) - (cost) #it's the same as writing 2*cost
        #return 2*cost

    ## Propose a valid random move. 
    def propose_move(self):
        N = self.N
        move = (np.random.choice(N), np.random.choice(N))
        return move
    
    ## Modify the current configuration, accepting the proposed move
    def accept_move(self, move):
        self.s[move] *= -1

    
    ## Make an entirely independent duplicate of the current object.
    def copy(self):
        return deepcopy(self)
    
    ## The display function is used for having a graphical representation of the configurations in white and black
    def display(self):
        plt.clf()
        plt.imshow(self.s, cmap='gray', vmin=-1, vmax=1)
        plt.show()
        
