import argparse
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import ResNet18_Weights, resnet18

WEIGHTS = ResNet18_Weights.DEFAULT
CLASSES = ["my_cat", "other_cats"]


def load_image(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def model_with_head(pretrained=False):
    model = resnet18(weights=WEIGHTS if pretrained else None)
    model.requires_grad_(False)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    return model


def train(args, device):
    preprocess = WEIGHTS.transforms()
    training = transforms.Compose([transforms.RandomHorizontalFlip(), preprocess])
    loaders = {}
    for split, transform in [("train", training), ("val", preprocess)]:
        folder = args.data / split
        try:
            dataset = datasets.ImageFolder(folder, transform=transform, loader=load_image)
        except FileNotFoundError as exc:
            raise SystemExit(
                f"Add photos to {folder / 'my_cat'} and {folder / 'other_cats'}.\n{exc}"
            ) from exc
        if dataset.classes != CLASSES:
            raise ValueError(f"{folder} must contain exactly {CLASSES}")
        loaders[split] = DataLoader(dataset, batch_size=args.batch_size, shuffle=split == "train")

    model = model_with_head(pretrained=True).to(device)
    model.eval()  # Keep the frozen backbone's batch normalization statistics.
    optimizer = torch.optim.AdamW(model.fc.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    best = -1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        for images, labels in loaders["train"]:
            optimizer.zero_grad()
            loss = criterion(model(images.to(device)), labels.to(device))
            loss.backward()
            optimizer.step()
        correct = 0
        with torch.inference_mode():
            for images, labels in loaders["val"]:
                predictions = model(images.to(device)).argmax(1)
                correct += (predictions == labels.to(device)).sum().item()
        accuracy = correct / len(loaders["val"].dataset)
        print(f"Epoch {epoch + 1}/{args.epochs}  validation accuracy {accuracy:.1%}")
        if accuracy > best:
            torch.save(model.state_dict(), args.output)
            best = accuracy
    print(f"Best checkpoint: {args.output}")


def load_classifier(checkpoint, device):
    model = model_with_head()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model.to(device).eval()


def classify(model, path, device):
    return classify_tensor(model, WEIGHTS.transforms()(load_image(path)), device)


def classify_tensor(model, tensor, device):
    image = tensor.unsqueeze(0).to(device)
    with torch.inference_mode():
        scores = model(image).softmax(1)[0].tolist()
    winner = max(range(len(scores)), key=scores.__getitem__)
    return CLASSES[winner], scores[winner]


def predict(args, device):
    label, score = classify(load_classifier(args.model, device), args.image, device)
    print(f"{label}  (model score {score:.1%})")


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Recognize your cat with ResNet-18")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--data", type=Path, default=Path("data"))
    training.add_argument("--output", type=Path, default=Path("cat.pt"))
    training.add_argument("--epochs", type=positive_int, default=10)
    training.add_argument("--batch-size", type=positive_int, default=16)
    prediction = commands.add_parser("predict")
    prediction.add_argument("image", type=Path)
    prediction.add_argument("--model", type=Path, default=Path("cat.pt"))
    args = parser.parse_args()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    if args.command == "train":
        train(args, device)
    else:
        predict(args, device)
