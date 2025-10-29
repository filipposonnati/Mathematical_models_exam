import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import train
from scipy.stats import gaussian_kde

# Plot sampled distributions to verify

z_type = 'gumbel'  # Options: 'norm', 'laplace', 'gumbel', 'gamma', 'bimodal'
y_type = 'norm'  # Options: 'norm', 'laplace', 'gumbel', 'bimodal'
x_init = 'norm'  # Options: 'lin', 'norm', 'zero'

mu_z = 0.0
sigma_z = 2.0
sigma_y = 1.0

if z_type == 'gamma':
    mu_z = 3.0
    sigma_z = 2.0

params = [mu_z, sigma_z, sigma_y]

#insider = tf.keras.models.load_model('Models/part_2_insider_model_{}.h5'.format(z_type))
#market_maker = tf.keras.models.load_model('Models/part_2_market_maker_model_{}.h5'.format(z_type))
insider = tf.keras.models.load_model('Models/insider_model_{}.h5'.format(z_type))
market_maker = tf.keras.models.load_model('Models/market_maker_model_{}.h5'.format(z_type))

z, y = train.generate_data(z_type, y_type, 100000, mu_z, sigma_z, sigma_y)
x = insider.predict(z, verbose=0)

total_order = x + y

# Compute mean and variance of the sampled data
z_mean = np.mean(z)
z_var = np.var(z)
z_skewness = np.mean((z - z_mean)**3) / (np.std(z)**3)
y_mean = np.mean(y)
y_var = np.var(y)
y_skewness = np.mean((y - y_mean)**3) / (np.std(y)**3)

print(f"z mean: {z_mean:.4f}, z variance: {z_var:.4f}, z skewness: {z_skewness:.4f}")
print(f"y mean: {y_mean:.4f}, y variance: {y_var:.4f}, y skewness: {y_skewness:.4f}")

# Compute and print mean, variance, skewness and kurtosis of total order
total_mean = np.mean(total_order)
total_var = np.var(total_order)
total_skewness = np.mean((total_order - total_mean)**3) / (np.std(total_order)**3)
total_kurtosis = np.mean((total_order - total_mean)**4) / (np.std(total_order)**4)

print(f"Total order mean: {total_mean:.4f}, variance: {total_var:.4f}, skewness: {total_skewness:.4f}, kurtosis: {total_kurtosis:.4f}")

alpha_star = -sigma_y * mu_z / sigma_z
lambda_star = 0.5 * sigma_z / sigma_y
mu_star = mu_z
beta_star = sigma_y / sigma_z

# Visualize the sampled z and y in histograms
plt.figure(figsize=(12, 5))

label_fontsize = 16
title_fontsize = 18
tick_fontsize = 14
legend_fontsize = 14

plt.subplot(1, 2, 1)
plt.grid()
plt.hist(z, bins=60, alpha=0.7, color='blue', edgecolor='black', density=True, zorder=2)
plt.title(f'z samples', fontsize=title_fontsize)
plt.xlabel('z', fontsize=label_fontsize)
plt.ylabel('Frequency', fontsize=label_fontsize)
plt.xticks(fontsize=tick_fontsize)
plt.yticks(fontsize=tick_fontsize)

plt.subplot(1, 2, 2)
plt.grid(zorder=0)
"""
# Plot KDE for insider order
kde_x = gaussian_kde(x.ravel())
x_range = np.linspace(np.min(x), np.max(x), 500)
plt.plot(x_range, kde_x(x_range), color='green', label='Insider order', zorder=2)
"""

# Plot KDE for total order
kde_total = gaussian_kde(total_order.ravel())
total_range = np.linspace(-10, 10, 500)
plt.plot(total_range, kde_total(total_range), color='purple', label='Total order', zorder=2)

"""
# Plot KDE for noise trader order
kde_y = gaussian_kde(y.ravel())
y_range = np.linspace(np.min(y), np.max(y), 500)
plt.plot(y_range, kde_y(y_range), color='orange', label='Noise trader order', zorder=1)
plt.title('Order', fontsize=title_fontsize)
plt.xlabel('Size', fontsize=label_fontsize)
plt.ylabel('Frequency', fontsize=label_fontsize)
plt.xticks(fontsize=tick_fontsize)
plt.yticks(fontsize=tick_fontsize)
"""
# Plot a normal distribution with mean alpha + beta * mu_z and variance beta^2 * sigma_z^2 + sigma_y^2
mean_theory = alpha_star + beta_star * mu_z
var_theory = beta_star**2 * sigma_z**2 + sigma_y**2
std_theory = np.sqrt(var_theory)
theory_range = np.linspace(-10, 10, 500)
pdf_theory = (1 / (std_theory * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((theory_range - mean_theory) / std_theory)**2)
plt.plot(theory_range, pdf_theory, color='red', linestyle='--', label='Theoretical total order', zorder=3)
plt.title('Order', fontsize=title_fontsize)

plt.tight_layout()
plt.legend(fontsize=legend_fontsize, loc='upper right', bbox_to_anchor=(1, 1))

# Save the figure
plt.savefig("images/part_2/part_2_sampled_z_{}.png".format(z_type))
#plt.savefig("images/part_3/part_3_sampled_z_{}.png".format(z_type))
plt.show()