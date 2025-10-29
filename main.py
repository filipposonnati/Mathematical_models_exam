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

epsilon = 0.0

# Gamma
#mu_z = 2.0
#sigma_z = np.sqrt(2.0)

params = [mu_z, sigma_z, sigma_y]

z_type = 'bimodal'  # Options: 'norm', 'laplace', 'gumbel', 'gamma', 'bimodal'
y_type = 'bimodal'  # Options: 'norm', 'laplace', 'gumbel', 'bimodal'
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
        num_loops=100,
        num_samples=5000,
        epochs=10,
        epsilon=epsilon
)

# Save the models in the models directory
insider.save('models/part_2_insider_model_{}.h5'.format(z_type))
market_maker.save('models/part_2_market_maker_model_{}.h5'.format(z_type))

# Test predictions
z_test = np.linspace(-10, 10, 10000).reshape(-1, 1)
x_test = insider.predict(z_test, verbose=0)

total_order_test = np.linspace(-10, 10, 10000).reshape(-1, 1)
price_test = market_maker.predict(total_order_test, verbose=0)


# Plot learned vs theoretical insider strategy
x_theory = beta_star * z_test + alpha_star
fig, axs = plt.subplots(1, 2, figsize=(12, 5))

# Set font sizes
label_fontsize = 16
title_fontsize = 18
tick_fontsize = 14
legend_fontsize = 14

# Insider strategy: Learned vs. Theory
axs[0].plot(z_test, x_test, label="Learned Insider")
axs[0].plot(z_test, x_theory, '--', label="Theoretical")
axs[0].set_xlabel("z (True Value)", fontsize=label_fontsize)
axs[0].set_ylabel("x (Insider Order)", fontsize=label_fontsize)
axs[0].set_title("Insider Strategy", fontsize=title_fontsize)
axs[0].legend(fontsize=legend_fontsize)
axs[0].grid()
axs[0].tick_params(axis='both', labelsize=tick_fontsize)

# Market maker pricing: Learned vs. Theory
price_theory = lambda_star * total_order_test + mu_star
axs[1].plot(total_order_test, price_test, label="Learned Price")
axs[1].plot(total_order_test, price_theory, '--', label="Theoretical")
axs[1].set_xlabel("Total Order Flow", fontsize=label_fontsize)
axs[1].set_ylabel("Price", fontsize=label_fontsize)
axs[1].set_title("Market Maker Pricing", fontsize=title_fontsize)
axs[1].legend(fontsize=legend_fontsize)
axs[1].grid()
axs[1].tick_params(axis='both', labelsize=tick_fontsize)

plt.tight_layout()
#plt.savefig("images/part_3/part_3_z_{}_x_{}_y_{}.png".format(z_type, x_init, y_type))
#plt.savefig("images/part_4/part_4_mu_z_{}_eps_{}.png".format(mu_z, epsilon))

plt.show()
