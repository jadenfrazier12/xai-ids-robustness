import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from src.attacks import fgsm_attack, pgd_attack
from src.data import load_ids_data
from src.explain import measure_explanation_stability
from src.model import IDSNet

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_model(model, train_loader, epochs=8, adv_train=False, eps=0.05):
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            if adv_train:
                model.eval()
                x = pgd_attack(model, x, y, eps=eps, alpha=eps / 4, steps=5)
                model.train()

            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
    return model


def evaluate(model, test_loader, attack=None, eps=0.0):
    model.eval()
    correct, total = 0, 0
    for x, y in test_loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        if attack == "fgsm" and eps > 0:
            x = fgsm_attack(model, x, y, eps)
        elif attack == "pgd" and eps > 0:
            x = pgd_attack(model, x, y, eps, alpha=eps / 4, steps=10)

        with torch.no_grad():
            preds = model(x).argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    return 100.0 * correct / total


def main():
    torch.manual_seed(42)
    train_loader, test_loader, input_dim = load_ids_data()

    print("Training standard baseline model...")
    std_model = train_model(IDSNet(input_dim).to(DEVICE), train_loader, adv_train=False)

    print("Training adversarially robust model (PGD)...")
    rob_model = train_model(IDSNet(input_dim).to(DEVICE), train_loader, adv_train=True, eps=0.05)

    epsilons = [0.0, 0.01, 0.05, 0.1]
    std_pgd, rob_pgd = [], []

    print("\n| Epsilon | Std (FGSM) | Std (PGD) | Adv-Trained (FGSM) | Adv-Trained (PGD) |")
    print("|---|---|---|---|---|")
    for eps in epsilons:
        s_fgsm = evaluate(std_model, test_loader, "fgsm", eps)
        s_pgd = evaluate(std_model, test_loader, "pgd", eps)
        r_fgsm = evaluate(rob_model, test_loader, "fgsm", eps)
        r_pgd = evaluate(rob_model, test_loader, "pgd", eps)
        std_pgd.append(s_pgd)
        rob_pgd.append(r_pgd)
        print(f"| {eps:.2f} | {s_fgsm:.2f}% | {s_pgd:.2f}% | {r_fgsm:.2f}% | {r_pgd:.2f}% |")

    x_sample, y_sample = next(iter(test_loader))
    x_sample, y_sample = x_sample[:64].to(DEVICE), y_sample[:64].to(DEVICE)

    x_adv_std = pgd_attack(std_model, x_sample, y_sample, eps=0.05)
    x_adv_rob = pgd_attack(rob_model, x_sample, y_sample, eps=0.05)

    sim_std = measure_explanation_stability(std_model, x_sample, x_adv_std, y_sample)
    sim_rob = measure_explanation_stability(rob_model, x_sample, x_adv_rob, y_sample)
    print("\nExplanation Stability (Integrated Gradients Cosine Similarity @ eps=0.05):")
    print(f"  Standard Model: {sim_std:.4f}")
    print(f"  Adversarially Trained Model: {sim_rob:.4f}")

    plt.figure(figsize=(7, 4))
    plt.plot(epsilons, std_pgd, marker="o", label="Standard Model (PGD)")
    plt.plot(epsilons, rob_pgd, marker="s", label="Adversarially Trained (PGD)")
    plt.title("IDS Adversarial Robustness under PGD Evasion")
    plt.xlabel("Perturbation Budget (epsilon)")
    plt.ylabel("Accuracy (%)")
    plt.ylim(0, 105)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/robustness_curve.png", dpi=150)
    print("\nSaved plot to results/robustness_curve.png")


if __name__ == "__main__":
    main()
