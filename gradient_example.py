import tensorflow as tf

# Esampio di ottimizzazione di una funzione obiettivo semplice usando TensorFlow

# Inizializziamo il parametro dell'agente (w)
w = tf.Variable(0.0)

# Definizione della funzione obiettivo
def objective_function(w):
    return -tf.square(w - 3.0) + 10.0

# Ottimizzatore (usiamo un learning rate positivo per gradiente ASCENDENTE)
optimizer = tf.keras.optimizers.SGD(learning_rate=0.1)

# Iterazioni di ottimizzazione
for step in range(50):
    with tf.GradientTape() as tape:
        loss = -objective_function(w)  # NOTA: minimizziamo -f(w) = massimizziamo f(w)
    grads = tape.gradient(loss, [w])
    optimizer.apply_gradients(zip(grads, [w]))
    
    if step % 5 == 0:
        print(f"Step {step}, w = {w.numpy()}, f(w) = {objective_function(w).numpy()}")
