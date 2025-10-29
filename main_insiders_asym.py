import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import matplotlib.pyplot as plt

import train

num_insiders = 2
insiders_error = [1.0, 1.0]

# Parameters to generate the value of the traded asset
mu_z = 0.5
sigma_z = 2.0

# Noisy trader parameter, the mean is always 0
sigma_y = 1.0

params = [mu_z, sigma_z, sigma_y]

# Data distribution types
z_type = 'norm'  # Options: 'norm', 'laplace', 'gumbel', 'gamma', 'bimodal'
y_type = 'norm'  # Options: 'norm', 'laplace', 'gumbel', 'bimodal'
x_init = 'norm'  # Options: 'lin', 'norm', 'zero'

# Theoretical values for comparison in the case of 1 insider
alpha_star = -sigma_y * mu_z / sigma_z
lambda_star = 0.5 * sigma_z / sigma_y
mu_star = mu_z
beta_star = sigma_y / sigma_z

k_1 = sigma_z**2 / (sigma_z**2 + insiders_error[0]**2)
k_2 = sigma_z**2 / (sigma_z**2 + insiders_error[1]**2)

lambda_fin = sigma_z / sigma_y * np.sqrt((k_1 + k_2 - 2 * k_1 * k_2) / (4 - k_1 * k_2))
beta_1 = sigma_y / sigma_z * k_1 * (2 - k_2) / np.sqrt((k_1 + k_2 - 2 * k_1 * k_2) * (4 - k_1 * k_2))
beta_2 = sigma_y / sigma_z * k_2 * (2 - k_1) / np.sqrt((k_1 + k_2 - 2 * k_1 * k_2) * (4 - k_1 * k_2))

insiders, market_maker = train.train_insiders(
        num_insiders=num_insiders,
        z_type=z_type,
        y_type=y_type,
        params=params,
        num_loops=50,
        num_samples=5000,
        epochs=5,
        symmetric=True,
        #insiders_error = insiders_error
)

# Test predictions
z_test = np.linspace(-10, 10, 10000).reshape(-1, 1)
x_test = [insider.predict(z_test, verbose=0) for insider in insiders]

total_order_test = np.linspace(-10, 10, 10000).reshape(-1, 1)
price_test = market_maker.predict(total_order_test, verbose=0)

# Print alpha, beta, lambda, mu
#print(f"alpha: {alpha_star}, beta: {beta_star}")
#print(f"lambda: {lambda_star}, mu: {mu_star}")

# Plot learned vs theoretical insider strategy
x_theory = beta_star * z_test + alpha_star
plt.figure()
for i in range(num_insiders):
    plt.plot(z_test, x_test[i], label=f"Learned Insider {i + 1}, error={insiders_error[i]}")
plt.plot(z_test, beta_1 * z_test - beta_1 * mu_z, '--', label=f"Theoretical final, {num_insiders} insiders, error={insiders_error[0]}")
plt.plot(z_test, beta_2 * z_test - beta_2 * mu_z, '--', label=f"Theoretical final, {num_insiders} insiders, error={insiders_error[1]}")
plt.plot(z_test, x_theory, '--', label="Theoretical, 1 insider")
#plt.plot(z_test, beta_star * z_test / np.sqrt(num_insiders) + alpha_star / np.sqrt(num_insiders), '--', label=f"Theoretical, {num_insiders} insiders")
plt.xlabel("z (True Value)")
plt.ylabel("x (Insider Order)")
plt.title("Insider Strategy: Learned vs. Theory")
plt.legend()
plt.grid()
#plt.savefig("images/i_z_" + z_type + "_x_" + x_init + "_y_" + y_type + ".png")
plt.show()

# Plot learned vs theoretical market maker pricing
price_theory = lambda_star * total_order_test + mu_star

plt.figure()
plt.plot(total_order_test, price_test, label="Learned Price")
plt.plot(total_order_test, price_theory, '--', label="Theoretical, 1 insider")
plt.plot(total_order_test, lambda_fin * total_order_test + mu_star, '--', label=f"Theoretical")
plt.xlabel("Total Order Flow")
plt.ylabel("Price")
plt.title("Market Maker Pricing: Learned vs. Theory")
plt.legend()
plt.grid()
#plt.savefig("images/mm_z_" + z_type + "_x_" + x_init + "_y_" + y_type + ".png")
plt.show()
