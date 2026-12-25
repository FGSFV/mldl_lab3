import os
import shutil
import torch
from torchvision.datasets import ImageFolder
import torchvision.transforms as T


def prepare_val_split(val_dir='dataset/tiny-imagenet-200/val'):
    """Sistema la cartella val di Tiny-ImageNet per renderla compatibile con ImageFolder."""
    images_dir = os.path.join(val_dir, 'images')
    annotations_file = os.path.join(val_dir, 'val_annotations.txt')

    if os.path.exists(images_dir) and os.path.exists(annotations_file):
        with open(annotations_file) as f:
            for line in f:
                fn, cls, *_ = line.split('\t')
                cls_dir = os.path.join(val_dir, cls)
                os.makedirs(cls_dir, exist_ok=True)
                shutil.copyfile(os.path.join(images_dir, fn), os.path.join(cls_dir, fn))
        shutil.rmtree(images_dir)


def get_dataloaders(data_root='dataset/tiny-imagenet-200', batch_size=32, num_workers=2):
    prepare_val_split(os.path.join(data_root, 'val'))

    train_transform = T.Compose([
        T.Resize((224, 224)),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    val_transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_dataset = ImageFolder(root=os.path.join(data_root, 'train'), transform=train_transform)
    val_dataset = ImageFolder(root=os.path.join(data_root, 'val'), transform=val_transform)

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    return train_loader, val_loader, train_dataset.classes