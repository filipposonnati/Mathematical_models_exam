import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import matplotlib.pyplot as plt

# Script to train insider and market maker models in a financial market simulation

# Data generation
def generate_data(z_type, y_type, num_samples, mu_z, sigma_z, sigma_y):
    p_bimodal = 5
    if z_type == 'norm':
        z = np.random.normal(mu_z, sigma_z, (num_samples, 1))
    if z_type == 'laplace':
        z = np.random.laplace(mu_z, sigma_z / np.sqrt(2), (num_samples, 1))
    if z_type == 'gumbel':
        beta = sigma_z * np.sqrt(6) / np.pi
        u = mu_z - beta * 0.5772
        z = np.random.gumbel(u, beta, (num_samples, 1))
    if z_type == 'gamma':
        #choice 1
        #mu_z = 2.0
        #sigma_z = np.sqrt(2.0)

        #choice 2
        mu_z = 3.0
        sigma_z = 2
        z = np.random.gamma(mu_z**2 / sigma_z**2, sigma_z**2 / mu_z, (num_samples, 1)) - mu_z
    if z_type == 'bimodal':
        z = np.concatenate([
            np.random.normal(mu_z - sigma_z * np.sqrt((p_bimodal - 1) / p_bimodal), sigma_z / np.sqrt(p_bimodal), num_samples // 2),
            np.random.normal(mu_z + sigma_z * np.sqrt((p_bimodal - 1) / p_bimodal), sigma_z / np.sqrt(p_bimodal), num_samples // 2)
        ]).reshape(-1, 1)
        
    if y_type == 'norm':
        y = np.random.normal(0.0, sigma_y, (num_samples, 1))
    if y_type == 'laplace':
        y = np.random.laplace(0.0, sigma_y / np.sqrt(2), (num_samples, 1))
    if y_type == 'gumbel':
        beta = sigma_y * np.sqrt(6) / np.pi
        u = 0 - beta * 0.5772
        y = np.random.gumbel(-beta * 0.5772, beta, (num_samples, 1))
    if y_type == 'bimodal':
        y = np.concatenate([
            np.random.normal(-sigma_y * np.sqrt((p_bimodal - 1) / p_bimodal), sigma_y / np.sqrt(p_bimodal), num_samples // 2),
            np.random.normal(sigma_y * np.sqrt((p_bimodal - 1) / p_bimodal), sigma_y / np.sqrt(p_bimodal), num_samples // 2)
        ]).reshape(-1, 1)

    return z, y

# Insider model: x = f(z)
def create_insider_model():
    model = Sequential([
        Dense(64, activation='relu', input_shape=(1,)),
        Dense(64, activation='relu'),
        Dense(64, activation='relu'),
        Dense(64, activation='relu'),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')  # For warm-up
    return model

# Market maker model: p = g(x + y)
def create_market_maker_model():
    model = Sequential([
        Dense(64, activation='relu', input_shape=(1,)),
        Dense(64, activation='relu'),
        Dense(64, activation='relu'),
        Dense(64, activation='relu'),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    return model

# Training function with 1 insider
def train_models(z_type, y_type, x_init, params, num_loops=50, num_samples=5000, epochs=5, epsilon=0.0, insider_error=0.0):
    # Set seeds for reproducibility
    np.random.seed(42)
    tf.random.set_seed(42)

    # Parameters
    mu_z, sigma_z, sigma_y = params

    # Initialize models
    insider = create_insider_model()
    market_maker = create_market_maker_model()
    optimizer_insider = tf.keras.optimizers.Adam()

    # Track losses
    insider_profits = []
    market_maker_losses = []

    # Training loop
    for loop in range(num_loops):
        print(f"Loop {loop + 1}/{num_loops}")

        # Generate new data each loop
        z_train, y_train = generate_data(z_type, y_type, num_samples, mu_z, sigma_z, sigma_y)
        if loop == 0:
            if x_init == 'lin':
                # Linear initialization
                alpha_star = -sigma_y * mu_z / sigma_z
                beta_star = sigma_y / sigma_z
                x_train = beta_star * z_train + alpha_star
            if x_init == 'norm':
                # Gaussian noise
                x_train = np.random.normal(0, 1, (num_samples, 1))
            if x_init == 'zero':
                # Zero initialization
                x_train = np.zeros((num_samples, 1))
        else:
            # Add noise to the insider signal
            z_noisy = z_train + np.random.normal(0, insider_error, (num_samples, 1)) if insider_error > 0 else z_train
            x_train = insider.predict(z_noisy, verbose=0)
        total_order = x_train + y_train

        # Train market maker
        market_maker.fit(total_order, z_train, epochs=epochs, verbose=0)
        prices = market_maker.predict(total_order, verbose=0)

        # Compute market maker loss as the mean of what it sells or buys
        mm_loss = (total_order * (prices - z_train)).mean()
        market_maker_losses.append(mm_loss)

        # Train insider using gradient
        z_tensor = tf.convert_to_tensor(z_train, dtype=tf.float32)
        y_tensor = tf.convert_to_tensor(y_train, dtype=tf.float32)

        for _ in range(epochs):
            with tf.GradientTape() as tape:
                # Add noise to the insider signal during training
                z_noisy_tensor = z_tensor + tf.random.normal(tf.shape(z_tensor), mean=0.0, stddev=insider_error) if insider_error > 0 else z_tensor
                x_pred = insider(z_noisy_tensor, training=True)
                total_order_pred = x_pred + y_tensor
                predicted_price = market_maker(total_order_pred)
                profit = tf.reduce_mean(x_pred * (z_tensor - predicted_price) - epsilon * tf.abs(x_pred))
                loss = -profit  # maximize profit

            grads = tape.gradient(loss, insider.trainable_variables)
            optimizer_insider.apply_gradients(zip(grads, insider.trainable_variables))

        insider_profits.append(profit.numpy())

    return insider, market_maker, insider_profits, market_maker_losses

def train_insiders(num_insiders, z_type, y_type, params, num_loops=50, num_samples=5000, epochs=5, symmetric=True, insiders_error = []):

    mu_z, sigma_z, sigma_y = params

    # Inizializza insider e market maker
    insiders = [create_insider_model() for _ in range(num_insiders)]
    mm = create_market_maker_model()
    optimizers = [tf.keras.optimizers.Adam() for _ in range(num_insiders)]

    for loop in range(num_loops):
        print(f"Loop {loop+1}/{num_loops}")

        # --- Step 1: genera dati ---
        z = np.random.normal(mu_z, sigma_z, (num_samples, 1))
        y = np.random.normal(0, sigma_y, (num_samples, 1))

        # --- Step 2: insider orders ---
        if not symmetric:
            x_list = [ins.predict(z + np.random.normal(0, insiders_error[i], (num_samples, 1)), verbose=0) for i, ins in enumerate(insiders)]
            total_order = np.sum(x_list, axis=0) + y
        else:
            x_list = [ins.predict(z, verbose=0) for ins in insiders]
            total_order = np.sum(x_list, axis=0) + y

        # --- Step 3: train market maker ---
        mm.fit(total_order, z, epochs=epochs, verbose=0)

        # --- Step 4: train insiders ---
        z_tensor = tf.convert_to_tensor(z, dtype=tf.float32)
        y_tensor = tf.convert_to_tensor(y, dtype=tf.float32)

        # Add error to z_tensor if asymmetric
        if not symmetric:
            error_tensors = [tf.convert_to_tensor(z + np.random.normal(0, insiders_error[i], (num_samples, 1)), dtype=tf.float32) for i in range(num_insiders)]

        for i, insider in enumerate(insiders):
            optimizer = optimizers[i]
            for _ in range(epochs):
                with tf.GradientTape() as tape:
                    if symmetric:
                        x_pred = insider(z_tensor, training=True)
                    else:
                        x_pred = insider(z_tensor + error_tensors[i], training=True)
                    
                    # mantieni gli altri fissi
                    x_others = [ins(z_tensor, training=False) if j != i else x_pred
                                for j, ins in enumerate(insiders)]
                    total_order_pred = tf.add_n(x_others) + y_tensor
                    price = mm(total_order_pred)
                    profit = tf.reduce_mean(x_pred * (z_tensor - price))
                    loss = -profit
                grads = tape.gradient(loss, insider.trainable_variables)
                optimizer.apply_gradients(zip(grads, insider.trainable_variables))

    return insiders, mm