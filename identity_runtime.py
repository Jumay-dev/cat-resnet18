"""Identify enrolled cats with the calibrated B triplet encoder."""
from copy import deepcopy
from hashlib import sha256

import torch
from torch import nn
from torch.nn.functional import normalize


def load_identity_model(classifier, checkpoint, bundle, device):
    gallery = torch.load(bundle, map_location=device, weights_only=True)
    if sha256(checkpoint.read_bytes()).hexdigest() != gallery["base_sha256"]:
        raise ValueError("The identity model requires the matching cat.pt backbone.")
    # Share the frozen trunk. The identity head has its own trained residual block.
    trunk = nn.Sequential(classifier.conv1, classifier.bn1, classifier.relu,
                          classifier.maxpool, classifier.layer1, classifier.layer2,
                          classifier.layer3, classifier.layer4[0])
    head = nn.Sequential(deepcopy(classifier.layer4[1]), classifier.avgpool, nn.Flatten(),
                         nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 128)).to(device)
    head.load_state_dict(gallery.pop("head"))
    return nn.Sequential(trunk, head).eval(), gallery


@torch.inference_mode()
def identify(encoder, gallery, tensor, device):
    query = normalize(encoder(tensor.unsqueeze(0).to(device)))
    cosine = (query @ gallery["centroids"].T)[0]
    winner = int(((cosine - gallery["background_mean"]) / gallery["background_std"]).argmax())
    score = float(cosine[winner])
    cutoff = float(gallery["cutoffs"][winner])
    nearest = gallery["ids"][winner]
    return {"label": nearest if score >= cutoff else "unknown", "nearest": nearest,
            "similarity": score, "threshold": cutoff}
