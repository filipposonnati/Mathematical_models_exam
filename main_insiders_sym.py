import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import matplotlib.pyplot as plt

import train

num_insiders = 4

# Parameters to generate the value of the traded asset
mu_z = 0.5
sigma_z = 2.0

# Noisy trader parameter, the mean is always 0
sigma_y = 1.0

params = [mu_z, sigma_z, sigma_y]

# Data distribution types
z_type = 'norm'  # Options: 'norm', 'laplace', 'gumbel', 'gamma', 'bimodal'
y_type = 'norm'  # Options: 'norm', 'laplace', 'gumbel', 'bimodal'
x_init = 'lin'  # Options: 'lin', 'norm', 'zero'

# Theoretical values for comparison in the case of 1 insider
alpha_star = -sigma_y * mu_z / sigma_z
lambda_star = 0.5 * sigma_z / sigma_y
mu_star = mu_z
beta_star = sigma_y / sigma_z

insiders, market_maker = train.train_insiders(
        num_insiders=num_insiders,
        z_type=z_type,
        y_type=y_type,
        params=params,
        num_loops=50,
        num_samples=5000,
        epochs=5
)

# Test predictions
z_test = np.linspace(-10, 10, 10000).reshape(-1, 1)
x_test = [insider.predict(z_test, verbose=0) for insider in insiders]

total_order_test = np.linspace(-10, 10, 10000).reshape(-1, 1)
price_test = market_maker.predict(total_order_test, verbose=0)

# Print alpha, beta, lambda, mu
print(f"alpha: {alpha_star}, beta: {beta_star}")
print(f"lambda: {lambda_star}, mu: {mu_star}")

# Plot learned vs theoretical insider strategy
x_theory = beta_star * z_test + alpha_star

# Set font sizes
label_fontsize = 16
title_fontsize = 18
tick_fontsize = 14
legend_fontsize = 14

plt.rc('axes', labelsize=label_fontsize, titlesize=title_fontsize)
plt.rc('xtick', labelsize=tick_fontsize)
plt.rc('ytick', labelsize=tick_fontsize)
plt.rc('legend', fontsize=legend_fontsize)

fig, axs = plt.subplots(1, 2, figsize=(16, 6))

# Plot learned insider strategies and theoretical insider strategy
for i in range(num_insiders):
    axs[0].plot(z_test, x_test[i], label=f"Learned Insider {i + 1}")
axs[0].plot(z_test, beta_star * z_test / np.sqrt(num_insiders) + alpha_star / np.sqrt(num_insiders),
            '--', label=f"Theoretical, {num_insiders} insiders")

axs[0].plot(z_test, x_theory, ':', label="Theoretical, 1 insider")

axs[0].set_xlabel("z (True Value)")
axs[0].set_ylabel("x (Insiders Order)")
axs[0].set_title("Insiders Strategies")
axs[0].legend()
axs[0].grid()

# Plot learned and theoretical market maker pricing
axs[1].plot(total_order_test, price_test, label="Learned Price", color='black', alpha=0.7)
axs[1].plot(total_order_test, lambda_star * total_order_test * 2 * np.sqrt(num_insiders) / (num_insiders + 1) + mu_star,
            '--', label=f"Theoretical, {num_insiders} insiders", color='red')

axs[1].plot(total_order_test, lambda_star * total_order_test + mu_star, ':', label="Theoretical, 1 insider", color='blue')

axs[1].set_xlabel("Total Order Flow")
axs[1].set_ylabel("Price")
axs[1].set_title("Market Maker Pricing")
axs[1].legend()
axs[1].grid()

plt.tight_layout()
plt.savefig("images/part_5/combined_sym_" + str(num_insiders) + ".png")
plt.show()
