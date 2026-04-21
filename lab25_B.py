import argparse
import hashlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


DEFAULT_STUDENT_ID = 1
DEFAULT_NONCE = 12345


def compute_seed(student_id: int, nonce: int) -> int:
    return (student_id * 1_000_003 + nonce) % (2**32)


def compute_signature(X: np.ndarray, y: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(X, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(y, dtype=np.int64).tobytes())
    return h.hexdigest()


def generate_3class_data(n_samples: int, rng: np.random.Generator):
    n0 = n_samples // 3
    n1 = n_samples // 3
    n2 = n_samples - n0 - n1

    m0 = np.array([-1.2, -0.3])
    m1 = np.array([1.1, -0.1])
    m2 = np.array([0.1, 1.2])
    cov = np.array([[0.55, 0.10], [0.10, 0.45]])

    x0 = rng.multivariate_normal(m0, cov, size=n0)
    x1 = rng.multivariate_normal(m1, cov, size=n1)
    x2 = rng.multivariate_normal(m2, cov, size=n2)

    X = np.vstack([x0, x1, x2])
    y = np.concatenate(
        [
            np.zeros(n0, dtype=np.int64),
            np.ones(n1, dtype=np.int64),
            np.full(n2, 2, dtype=np.int64),
        ]
    )

    idx = rng.permutation(n_samples)
    return X[idx], y[idx]


def train_val_split(X, y, val_ratio: float, rng: np.random.Generator):
    n = len(X)
    idx = rng.permutation(n)
    val_size = int(n * val_ratio)
    val_idx = idx[:val_size]
    train_idx = idx[val_size:]
    return X[train_idx], y[train_idx], X[val_idx], y[val_idx]


def standardize_fit(X_train):
    mean = X_train.mean(axis=0, keepdims=True)
    std = X_train.std(axis=0, keepdims=True)
    std = np.where(std < 1e-12, 1.0, std)
    return mean, std


def standardize_apply(X, mean, std):
    return (X - mean) / std


def relu(x):
    return np.maximum(0.0, x)


def softmax(z):
    z = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(z)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


class MLPMulticlass:
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, rng: np.random.Generator):
        s1 = np.sqrt(2.0 / input_dim)
        s2 = np.sqrt(2.0 / hidden_dim)
        self.W1 = rng.normal(0.0, s1, size=(input_dim, hidden_dim))
        self.b1 = np.zeros((1, hidden_dim))
        self.W2 = rng.normal(0.0, s2, size=(hidden_dim, output_dim))
        self.b2 = np.zeros((1, output_dim))

    def forward(self, X):
        z1 = X @ self.W1 + self.b1
        a1 = relu(z1)
        z2 = a1 @ self.W2 + self.b2
        p = softmax(z2)
        cache = (X, z1, a1, z2, p)
        return p, cache

    @staticmethod
    def ce_loss(p, y):
        eps = 1e-12
        p = np.clip(p, eps, 1.0)
        return -np.mean(np.log(p[np.arange(len(y)), y]))

    def backward(self, cache, y):
        X, z1, a1, _, p = cache
        n = X.shape[0]
        k = p.shape[1]

        y_onehot = np.zeros((n, k))
        y_onehot[np.arange(n), y] = 1.0

        dz2 = (p - y_onehot) / n
        dW2 = a1.T @ dz2
        db2 = dz2.sum(axis=0, keepdims=True)

        da1 = dz2 @ self.W2.T
        dz1 = da1 * (z1 > 0.0)
        dW1 = X.T @ dz1
        db1 = dz1.sum(axis=0, keepdims=True)
        return dW1, db1, dW2, db2

    def step(self, grads, lr: float):
        dW1, db1, dW2, db2 = grads
        self.W1 -= lr * dW1
        self.b1 -= lr * db1
        self.W2 -= lr * dW2
        self.b2 -= lr * db2


def accuracy(y_true, y_pred):
    return float(np.mean(y_true == y_pred))


def confusion_matrix_3(y_true, y_pred):
    cm = np.zeros((3, 3), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def run_experiment(X_train, y_train, X_val, y_val, hidden_dim, lr, epochs, seed):
    rng = np.random.default_rng(seed)
    model = MLPMulticlass(input_dim=2, hidden_dim=hidden_dim, output_dim=3, rng=rng)

    train_losses = []
    val_losses = []
    for _ in range(epochs):
        p_train, cache = model.forward(X_train)
        train_loss = model.ce_loss(p_train, y_train)
        grads = model.backward(cache, y_train)
        model.step(grads, lr)

        p_val, _ = model.forward(X_val)
        val_loss = model.ce_loss(p_val, y_val)

        train_losses.append(float(train_loss))
        val_losses.append(float(val_loss))

    p_val, _ = model.forward(X_val)
    y_pred = np.argmax(p_val, axis=1)
    acc = accuracy(y_val, y_pred)
    cm = confusion_matrix_3(y_val, y_pred)

    return {
        "model": model,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "final_val_loss": val_losses[-1],
        "accuracy": acc,
        "confusion_matrix": cm,
    }


def save_scatter(X, y, out_path: Path):
    plt.figure(figsize=(6, 5))
    plt.scatter(X[y == 0, 0], X[y == 0, 1], s=16, alpha=0.8, label="Класс 0")
    plt.scatter(X[y == 1, 0], X[y == 1, 1], s=16, alpha=0.8, label="Класс 1")
    plt.scatter(X[y == 2, 0], X[y == 2, 1], s=16, alpha=0.8, label="Класс 2")
    plt.title("Вариант B: Сгенерированные данные")
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def save_loss_plot(train_losses, val_losses, out_path: Path):
    plt.figure(figsize=(7, 4))
    plt.plot(train_losses, label="train_loss")
    plt.plot(val_losses, label="val_loss")
    plt.title("Вариант B: Loss curves")
    plt.xlabel("Эпоха")
    plt.ylabel("Cross-entropy loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def save_confusion_matrix_plot(cm: np.ndarray, out_path: Path):
    plt.figure(figsize=(4.8, 4.0))
    plt.imshow(cm, cmap="Blues")
    plt.title("Вариант B: Матрица ошибок (валидация)")
    plt.xlabel("Предсказанный класс")
    plt.ylabel("Истинный класс")
    plt.xticks([0, 1, 2])
    plt.yticks([0, 1, 2])
    for i in range(3):
        for j in range(3):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="ЛР25 Вариант B: классификация на 3 класса с MLP с нуля.")
    parser.add_argument("--student-id", type=int, default=DEFAULT_STUDENT_ID, help="ID студента.")
    parser.add_argument("--nonce", type=int, default=DEFAULT_NONCE, help="Nonce (число преподавателя).")
    parser.add_argument("--n-samples", type=int, default=900, help="Количество сгенерированных объектов.")
    parser.add_argument("--epochs", type=int, default=300, help="Количество эпох обучения.")
    parser.add_argument("--outdir", type=str, default="outputs_B", help="Папка для сохранения результатов.")
    args = parser.parse_args()

    seed = compute_seed(args.student_id, args.nonce)
    rng = np.random.default_rng(seed)

    X, y = generate_3class_data(args.n_samples, rng)
    signature = compute_signature(X, y)

    X_train, y_train, X_val, y_val = train_val_split(X, y, val_ratio=0.2, rng=rng)
    mean, std = standardize_fit(X_train)
    X_train_std = standardize_apply(X_train, mean, std)
    X_val_std = standardize_apply(X_val, mean, std)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    save_scatter(X, y, outdir / "data_scatter.png")

    lrs = [0.1, 0.01]
    hidden_sizes = [6, 12, 24]
    results = []
    run_idx = 0
    for lr in lrs:
        for h in hidden_sizes:
            run_seed = (seed + 20_000 + run_idx) % (2**32)
            run_idx += 1
            res = run_experiment(X_train_std, y_train, X_val_std, y_val, h, lr, args.epochs, run_seed)
            results.append({"lr": lr, "hidden": h, **res})

    best = min(results, key=lambda r: r["final_val_loss"])
    save_loss_plot(best["train_losses"], best["val_losses"], outdir / "best_loss_curves.png")
    save_confusion_matrix_plot(best["confusion_matrix"], outdir / "best_confusion_matrix.png")

    csv_lines = ["запуск,скорость_обучения,скрытый_слой,val_loss,точность"]
    for i, r in enumerate(results, start=1):
        csv_lines.append(f"{i},{r['lr']},{r['hidden']},{r['final_val_loss']:.6f},{r['accuracy']:.6f}")
    (outdir / "experiments.csv").write_text("\n".join(csv_lines), encoding="utf-8")

    print(f"Сид = {seed}")
    print(f"Сигнатура = {signature}")
    print(f"Размер обучающей выборки = {len(X_train)}, размер валидационной выборки = {len(X_val)}")
    print("Результаты экспериментов:")
    for i, r in enumerate(results, start=1):
        print(
            f"{i:02d}. lr={r['lr']:<5} hidden={r['hidden']:<2} "
            f"val_loss={r['final_val_loss']:.6f} accuracy={r['accuracy']:.4f}"
        )

    print("\nBest configuration by minimal val_loss:")
    print(
        f"lr={best['lr']}, hidden={best['hidden']}, "
        f"val_loss={best['final_val_loss']:.6f}, accuracy={best['accuracy']:.4f}"
    )
    print("Лучшая матрица ошибок (строки=истина, столбцы=предсказание):")
    print(best["confusion_matrix"])
    print(f"Файлы сохранены в: {outdir.resolve()}")


if __name__ == "__main__":
    main()
