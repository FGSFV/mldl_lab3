import os
import torch
from torch import nn
import wandb

from models.customnet import CustomNet
from data.dataloader import get_dataloaders
from utils.visualization import visualize_samples
from eval import validate


def train_one_epoch(epoch, model, train_loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in train_loader:
        inputs, targets = inputs.to(device), targets.to(device)

        outputs = model(inputs)
        loss = criterion(outputs, targets)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

    train_loss = running_loss / len(train_loader)
    train_accuracy = 100. * correct / total
    print(f'Train Epoch: {epoch} | Loss: {train_loss:.6f} | Acc: {train_accuracy:.2f}%')
    return train_loss, train_accuracy


def main():
    # 1. Inizializza Wandb e salva gli iperparametri
    wandb.init(
        project='mldl-lab3-tinyimagenet',
        config={
            'learning_rate': 0.001,
            'momentum': 0.9,
            'batch_size': 32,
            'epochs': 10,
            'architecture': 'CustomNet'
        }
    )
    config = wandb.config

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.makedirs('checkpoints', exist_ok=True)

    # 2. Carica i DataLoader
    train_loader, val_loader, classes = get_dataloaders(
        data_root='dataset/tiny-imagenet-200',
        batch_size=config.batch_size
    )

    # 3. Logica di visualizzazione (salva e invia a Wandb)
    grid_path = visualize_samples(train_loader, classes)
    wandb.log({"dataset_samples": wandb.Image(grid_path)})

    # 4. Inizializza modello, loss e optimizer
    model = CustomNet(num_classes=len(classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=config.learning_rate,
        momentum=config.momentum
    )

    best_acc = 0.0

    # 5. Loop di training e validazione
    for epoch in range(1, config.epochs + 1):
        train_loss, train_acc = train_one_epoch(epoch, model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        # Logga le metriche su Wandb ad ogni epoca
        wandb.log({
            'epoch': epoch,
            'train_loss': train_loss,
            'train_acc': train_acc,
            'val_loss': val_loss,
            'val_acc': val_acc
        })

        # Salva il checkpoint migliore
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), 'checkpoints/best_model.pth')

    print(f'Best validation accuracy: {best_acc:.2f}%')
    wandb.finish()


if __name__ == '__main__':
    main()