import numpy as np
import Isingrun
import matplotlib.pyplot as plt

N = 25
samples = 50
#betas = np.arange(0.201, 1.001, 0.001)   # array di β
betas = np.arange(0.200, 1.000, 0.05)
all_mags = np.zeros((len(betas), samples))  # per memorizzare le magnetizzazioni
average_mag = np.zeros(len(betas))

def choose_burnin_wait(T, N):
    n = N*N  # mosse per sweep

    # Critic zone we need accept as much as we can before sampling and even after we need to wait a lot to get uncorrelated 
    if 1.8 < T < 2.8:
        burn_in_sweeps = 400 #500
        wait_sweeps    = 100 #100
        
    # mid T zone, needs more mix
    elif 1.2 < T < 3.5:
        burn_in_sweeps = 200 #300
        wait_sweeps    = 50 #50
        
    # if T is high or low then the mixing is faster
    else:
        burn_in_sweeps = 200
        wait_sweeps    = 20 #20

    return burn_in_sweeps * n, wait_sweeps * n

for i, b in enumerate(betas):
    print(f"Running MCMC for beta={b:.3f} (T={1.0/b:.3f})")
    T = 1.0 / b
    burn_in, wait = choose_burnin_wait(T, N)

    snaps, mags = Isingrun.run(
        N = N,
        samples = samples,
        wait = wait,
        burn_in = burn_in,
        beta = b,
        seed = None,
        debug_delta_cost = False,
        compute_clusters = False,
        verbose = False #don't wanna print the grid everytime
    )

    all_mags[i, :] = mags
    average_mag[i] = np.mean(np.abs(mags)) #hold in an array the mag value for beta[i]
T = 1.0 / betas

# - PLOT THE GRAPH OF MAGNITUDE AND TEMP - 
idx = np.argsort(T)[::-1]
plt.plot(T[idx], average_mag[idx], color="red")
plt.xlabel("T")
plt.ylabel("<|m|>")
plt.grid(True)
plt.title(f"Samples: {samples} N: {N} w: adaptive , b: adaptive")
plt.axvline(x=2.26, color = "blue")

# - linear regression for estimating beta -
Tc = 2.269
mask = (T < Tc) & (T > 1.2) #better to not taking the saturated status of ferromagnetic
T_fit = T[mask]
m_fit = average_mag[mask]
x_raw = (Tc - T_fit) / Tc
valid = (x_raw > 0) & (m_fit > 0)
x = np.log(x_raw[valid])
y = np.log(m_fit[valid])
#use linear regression to take the value of beta given our samples
coeffs = np.polyfit(x, y, deg=1)
beta_fit = coeffs[0]        # la pendenza = l'esponente critico

# - IF WE WANT TO SHOW THE LINEAR REGRESSION - 
plt.figure()
plt.scatter(x, y, s=20, color="red", label="data")
plt.plot(x, coeffs[0]* x + coeffs[1], color="blue", label="fit")
plt.xlabel("log((Tc - T) / Tc)")
plt.ylabel("log(<|m|>)")
plt.title(f"Fitted beta is: {beta_fit}")
plt.legend()
plt.grid()
plt.show()

# - We want also to estimate Tc with suscettibility so... -
susceptibilities = np.zeros(len(betas))
for i, b in enumerate(betas):
    mags_i = all_mags[i, :]              # magnetizzazioni per questa beta
    avg_m2 = np.mean(mags_i**2)          # <m^2>
    #avg_m  = np.mean(mags_i)             # <m>
    #susceptibilities[i] = b * (N**2) * (avg_m2 - avg_m**2)
    #IN CASE WE HAVE PROBLEMS WITH THE INSTABILITY OF M
    avg_abs_m = np.mean(np.abs(mags_i))         # <|m|> 
    susceptibilities[i] = b * (N**2) * (avg_m2 - avg_abs_m**2) #for the report is better to have a stabilized simulation of susc.
idx_max = np.argmax(susceptibilities)
Tc_chi = T[idx_max] #this in theory is the point were suscettibility is higher, should be near Tc

# - IF WE WANT TO SHOW THE SUSCETTIBILITY -
plt.figure()
plt.plot(T, susceptibilities, marker="o")
plt.xlabel("T")
plt.ylabel("χ(T)")
plt.title(f"Susceptibility vs T (N={N}, samples={samples})")
plt.axvline(x=2.26, color="red", label="Theoretical TC = 2.26")
plt.grid()
plt.legend()
plt.show()

# - Linear regression for estimating gamma -
delta_T_max = 0.8  #we need to analyze close to the transition 
mask_gamma = (T > Tc_chi) & (T < Tc_chi + delta_T_max)
#mask_gamma = T > Tc_chi
T_gamma = T[mask_gamma]
chi_gamma = susceptibilities[mask_gamma] #we take into consideration only chis that are in our T range
# it's not our case but it could be good to filter for positive as we work with logs
valid = chi_gamma > 0 
T_gamma = T_gamma[valid]
chi_gamma = chi_gamma[valid]

xg = np.log((T_gamma - Tc_chi) / Tc_chi)   # log | (T - Tc) / Tc |
yg = np.log(chi_gamma)                     # log χ(T)

coeffs_gamma = np.polyfit(xg, yg, deg=1)
slope_gamma = coeffs_gamma[0]
intercept_gamma = coeffs_gamma[1]
gamma_fit = -slope_gamma #as it is reported ad -gamma

print(f"[RESULT] Estimated gamma (from susceptibility): γ ≈ {gamma_fit:.4f}")

# - SHOW the linear regression for gamma -
plt.figure()
plt.scatter(xg, yg, color="blue", label="data")
plt.plot(xg, slope_gamma * xg + intercept_gamma, color="red",
         label=f"fit: γ ≈ {gamma_fit:.3f}")
plt.xlabel("log((T - Tc) / Tc)")
plt.ylabel("log(χ(T))")
plt.title("Fit of susceptibility for γ (T > Tc)")
plt.grid()
plt.legend()
plt.show()

