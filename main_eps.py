import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import matplotlib.pyplot as plt

import train

# Script to train insider and market maker models in a financial market simulation
# 1 insider 

mu_z = 0.5
sigma_z = 2.0
sigma_y = 1.0

epsilon = 0.2

# Gamma
#mu_z = 0.0
#sigma_z = np.sqrt(2.0)

params = [mu_z, sigma_z, sigma_y]

z_type = 'norm'  # Options: 'norm', 'laplace', 'gumbel', 'gamma', 'bimodal'
y_type = 'norm'  # Options: 'norm', 'laplace', 'gumbel', 'bimodal'
x_init = 'norm'  # Options: 'lin', 'norm', 'zero'

alpha_star = -sigma_y * mu_z / sigma_z
lambda_star = 0.5 * sigma_z / sigma_y
mu_star = mu_z
beta_star = sigma_y / sigma_z

insider, market_maker, insider_profits, market_maker_losses = train.train_models(
        z_type,
        y_type,
        x_init,
        params=params,
        num_loops=50,
        num_samples=5000,
        epochs=5,
        epsilon=epsilon
)

# Test predictions
z_test = np.linspace(-10, 10, 10000).reshape(-1, 1)
x_test = insider.predict(z_test, verbose=0)

total_order_test = np.linspace(-10, 10, 10000).reshape(-1, 1)
price_test = market_maker.predict(total_order_test, verbose=0)


# Plot learned vs theoretical insider strategy
x_theory = beta_star * z_test + alpha_star
fig, axs = plt.subplots(1, 3, figsize=(18, 5))

# Set font sizes
label_fontsize = 16
title_fontsize = 18
tick_fontsize = 14
legend_fontsize = 14

# 1. Market maker pricing: Learned vs. Theory
price_theory = lambda_star * total_order_test + mu_star
axs[0].plot(total_order_test, price_test, label="Learned Price")
axs[0].plot(total_order_test, price_theory, '--', label="Theoretical")
axs[0].set_xlabel("Total Order Flow", fontsize=label_fontsize)
axs[0].set_ylabel("Price", fontsize=label_fontsize)
axs[0].set_title("Market Maker Pricing", fontsize=title_fontsize)
axs[0].legend(fontsize=legend_fontsize)
axs[0].grid()
axs[0].tick_params(axis='both', labelsize=tick_fontsize)

# 2. Insider strategy: Learned vs. Theory
axs[1].plot(z_test, x_test, label="Learned Insider")
axs[1].plot(z_test, x_theory, '--', label="Theoretical")
axs[1].set_xlabel("z (True Value)", fontsize=label_fontsize)
axs[1].set_ylabel("x (Insider Order)", fontsize=label_fontsize)
axs[1].set_title("Insider Strategy", fontsize=title_fontsize)
axs[1].legend(fontsize=legend_fontsize)
axs[1].grid()
axs[1].tick_params(axis='both', labelsize=tick_fontsize)

# 3. Zoomed-in Insider strategy
zoom_range = (mu_z - 2 * epsilon, mu_z + 2 * epsilon)
mask = (z_test >= zoom_range[0]) & (z_test <= zoom_range[1])
line = np.linspace(min(x_theory[mask]), max(x_theory[mask]), 100)

axs[2].plot(z_test[mask], x_test[mask], label="Learned Insider")
axs[2].plot(z_test[mask], x_theory[mask], label="Theoretical")
axs[2].plot(np.full(line.shape, mu_z - epsilon), line, '--', color='green')
axs[2].plot(np.full(line.shape, mu_z + epsilon), line, '--', color='green')
axs[2].set_xlabel("z (True Value, Zoom)", fontsize=label_fontsize)
axs[2].set_ylabel("x (Insider Order)", fontsize=label_fontsize)
axs[2].set_title("Insider Strategy (Zoomed)", fontsize=title_fontsize)
axs[2].legend(fontsize=legend_fontsize)
axs[2].grid()
axs[2].tick_params(axis='both', labelsize=tick_fontsize)
axs[2].set_ylim(min(x_theory[mask]), max(x_theory[mask]))

plt.tight_layout()
plt.savefig("images/part_4/part_4_mu_z_{}_eps_{}.png".format(mu_z, epsilon))
plt.show()
