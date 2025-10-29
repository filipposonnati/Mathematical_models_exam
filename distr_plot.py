import numpy as np
import matplotlib.pyplot as plt
import train

# Plot sampled distributions to verify

z_types = ['laplace', 'bimodal', 'gamma', 'gumbel']  # Options: 'norm', 'laplace', 'gumbel', 'gamma', 'bimodal'
y_types = ['norm', 'norm', 'norm', 'norm']  # Options: 'norm', 'laplace', 'gumbel', 'bimodal'

label_fontsize = 20
title_fontsize = 30
tick_fontsize = 14

plt.rc('axes', titlesize=title_fontsize, labelsize=label_fontsize)
plt.rc('xtick', labelsize=tick_fontsize)
plt.rc('ytick', labelsize=tick_fontsize)

fig, axs = plt.subplots(2, 2, figsize=(14, 10))

for z_type, y_type in zip(z_types, y_types):
    mu_z = 0.0
    sigma_z = 2.0
    sigma_y = 1.0

    if z_type == 'gamma':
        mu_z = 3.0
        sigma_z = 2.0

    params = [mu_z, sigma_z, sigma_y]

    z, y = train.generate_data(z_type, y_type, 100000, mu_z, sigma_z, sigma_y)

    # Estimate mean and variance of the sampled data
    z_mean = np.mean(z)
    z_var = np.var(z)

    print(f"{z_type} - mean: {z_mean:.4f}, variance: {z_var:.4f}")

    # Plot the graphs in a 2x2 grid a shistogram
    ax = axs[z_types.index(z_type) // 2, z_types.index(z_type) % 2]

    # Plot histogram of z
    ax.hist(z, bins=100, density=True, alpha=1, label='Histogram of the distribution', zorder=2)
    ax.set_title(f'{z_type.capitalize()}(0, 4)', fontsize=16)
    ax.set_ylabel('Density', fontsize=14)
    ax.grid(True, zorder=1)


plt.savefig("images/all_distributions.png")
plt.show()
    



