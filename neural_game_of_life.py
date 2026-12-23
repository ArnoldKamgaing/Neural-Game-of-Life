"""Portfolio demonstration inspired by the academic Neural Game of Life project."""
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor


def train_neighbor_model(seed=42):
    """Fit a small network to count the eight cells around a grid position."""
    features = np.random.RandomState(seed).randint(0, 2, (100, 8))
    targets = features.sum(axis=1)
    x_train, x_test, y_train, y_test = train_test_split(
        features, targets, test_size=0.2, random_state=seed
    )
    model = MLPRegressor(hidden_layer_sizes=(8,), max_iter=1000, random_state=seed)
    model.fit(x_train, y_train)
    estimates = model.predict(x_test)
    return model, mean_squared_error(y_test, estimates), r2_score(y_test, estimates)


def neighborhoods(grid):
    """Return one row of eight binary neighbors per cell, with zero padding."""
    matrix = np.asarray(grid, dtype=np.uint8)
    if matrix.ndim != 2 or not np.isin(matrix, [0, 1]).all():
        raise ValueError("Expected a two-dimensional binary grid.")
    windows = sliding_window_view(np.pad(matrix, 1), (3, 3))
    flattened = windows.reshape(-1, 9)
    return flattened[:, [0, 1, 2, 3, 5, 6, 7, 8]]


def advance(grid, model=None):
    """Compute the next generation without modifying the input grid."""
    neighbors = neighborhoods(grid)
    if model is None:
        counts = neighbors.sum(axis=1)
    else:
        counts = np.clip(np.rint(model.predict(neighbors)), 0, 8)
    counts = counts.reshape(grid.shape)
    return ((counts == 3) | ((grid == 1) & (counts == 2))).astype(np.uint8)


def compare_modes(model, size=64, generations=20, seed=42):
    """Compare both rules from an identical starting state."""
    start = np.random.default_rng(seed).integers(0, 2, (size, size), dtype=np.uint8)
    classic, neural = start.copy(), start.copy()
    mismatches = [0.0]
    for _ in range(generations):
        classic = advance(classic)
        neural = advance(neural, model)
        mismatches.append(np.mean(classic != neural) * 100)
    return start, classic, neural, mismatches


def verify(model):
    """Check a known oscillator and enumerate all binary neighborhoods."""
    grid = np.zeros((7, 7), dtype=np.uint8)
    grid[3, 2:5] = 1
    after = advance(grid)
    expected = np.zeros_like(grid)
    expected[2:5, 3] = 1
    np.testing.assert_array_equal(after, expected)
    np.testing.assert_array_equal(advance(after), grid)
    patterns = np.array(list(product((0, 1), repeat=8)))
    predicted = np.clip(np.rint(model.predict(patterns)), 0, 8)
    return int(np.count_nonzero(predicted == patterns.sum(axis=1)))


def main():
    model, mse, r2 = train_neighbor_model()
    exact = verify(model)
    start, classic, neural, differences = compare_modes(model)
    print(f"MSE: {mse:.4f} | R²: {r2:.4f}")
    print(f"Exact rounded counts over all possible neighborhoods: {exact}/256")
    print(f"Different cells after 20 generations: {differences[-1]:.2f}%")
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), constrained_layout=True)
    for ax, grid, label in zip(axes, (start, classic, neural),
                               ("Initial state", "Classic — 20 steps", "MLP — 20 steps")):
        ax.imshow(grid, cmap="Greys", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(label)
        ax.axis("off")
    fig.savefig(Path(__file__).with_name("comparison.png"), dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 3.6), constrained_layout=True)
    ax.plot(range(len(differences)), differences, color="#166c75", linewidth=2)
    ax.set(xlabel="Generation", ylabel="Different cells (%)",
           title="Classic versus neural simulation")
    ax.grid(alpha=0.2)
    fig.savefig(Path(__file__).with_name("divergence.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
