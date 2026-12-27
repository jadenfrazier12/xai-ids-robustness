import torch
import torch.nn.functional as F
from captum.attr import IntegratedGradients


def measure_explanation_stability(model, x_clean, x_adv, targets):
    model.eval()
    ig = IntegratedGradients(model)

    attr_clean = ig.attribute(x_clean, target=targets, n_steps=20)
    attr_adv = ig.attribute(x_adv, target=targets, n_steps=20)

    cos_sim = F.cosine_similarity(attr_clean, attr_adv, dim=1)
    return cos_sim.mean().item()
