import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import wandb

class OmniglotCNN(nn.Module):
    def __init__(self, num_classes: int):
        super(OmniglotCNN, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.conv2(x)
        return self.fc(x)

def parse_arguments():
    parser = argparse.ArgumentParser(description="Omniglot PyTorch Training Pipeline")
    parser.add_argument("--wandb_key", type=str, required=True, help="Weights & Biases API Key")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate optimization step size")
    parser.add_argument("--batch_size", type=int, default=64, help="Input batch size allocation")
    parser.add_argument("--epochs", type=int, default=5, help="Total processing passes over the dataset")
    parser.add_argument("--project", type=str, default="omniglot-classification", help="W&B target project identifier")
    return parser.parse_args()

def run_training():
    args = parse_arguments()

    # Authenticate locally
    wandb.login(key=args.wandb_key)
    
    # Exclude api_key from the tracking configuration metadata
    config_dict = vars(args).copy()
    config_dict.pop("wandb_key", None)
    
    # Initialize telemetry tracking with the redacted configuration dictionary
    wandb.init(project=args.project, config=config_dict)
    config = wandb.config

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(42)
    print(f"Active runtime target hardware: {device}")

    train_transform = transforms.Compose([
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    train_dataset = datasets.Omniglot(root='./data', background=True, download=True, transform=train_transform)
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, num_workers=2)

    num_classes = len(set(train_dataset._characters))
    model = OmniglotCNN(num_classes=num_classes).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config.lr)

    print(f"Beginning optimization sequence with LR: {config.lr}, Batch Size: {config.batch_size}")
    for epoch in range(config.epochs):
        model.train()
        running_loss = 0.0
        
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * images.size(0)
            
        epoch_loss = running_loss / len(train_loader.dataset)
        wandb.log({"epoch": epoch + 1, "loss": epoch_loss})
        print(f"Epoch {epoch+1}/{config.epochs} -> Training Loss: {epoch_loss:.4f}")

    wandb.finish()

if __name__ == '__main__':
    run_training()