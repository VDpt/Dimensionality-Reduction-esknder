
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.callbacks import EarlyStopping
from common import load_data, scale_data, save_results, save_plot

def run():
    X, y = load_data()
    X_scaled = scale_data(X)

    X_train, X_test = train_test_split(
        X_scaled,
        test_size=0.2,
        random_state=42
    )

    input_layer = Input(shape=(4,))

    encoded = Dense(3, activation="relu")(input_layer)
    compressed = Dense(2, activation="linear")(encoded)

    decoded = Dense(3, activation="relu")(compressed)
    output_layer = Dense(4, activation="linear")(decoded)

    autoencoder = Model(input_layer, output_layer)
    encoder = Model(input_layer, compressed)

    autoencoder.compile(
        optimizer="adam",
        loss="mse"
    )

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=20,
        restore_best_weights=True
    )

    autoencoder.fit(
        X_train, X_train,
        validation_data=(X_test, X_test),
        epochs=300,
        batch_size=16,
        callbacks=[early_stop],
        verbose=0
    )

    reduced = encoder.predict(X_scaled, verbose=0)

    print("Autoencoder Results")
    print("Reconstruction Loss:",
          autoencoder.evaluate(X_test, X_test, verbose=0))

    save_results(
        reduced,
        "autoencoder_results.csv",
        ["Latent1", "Latent2"]
    )

    save_plot(
        reduced, y,
        "Autoencoder Visualization",
        "autoencoder.png"
    )

if __name__ == "__main__":
    run()
