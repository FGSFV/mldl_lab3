import os
import numpy as np
import matplotlib.pyplot as plt


def denormalize(image):
    image = image.to('cpu').numpy().transpose((1, 2, 0))
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    image = image * std + mean
    image = np.clip(image, 0, 1)
    return image


def visualize_samples(dataloader, classes, data_root='dataset/tiny-imagenet-200', save_path='sample_grid.png'):
    wnid_to_words = {}
    words_path = os.path.join(data_root, 'words.txt')
    if os.path.exists(words_path):
        with open(words_path, 'r') as f:
            for line in f:
                wnid, words = line.strip().split('\t')
                wnid_to_words[wnid] = words.split(',')[0]

    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    classes_sampled = []
    found_classes = 0

    for inputs, labels in dataloader:
        for img, label in zip(inputs, labels):
            label_idx = label.item()
            if label_idx not in classes_sampled:
                classes_sampled.append(label_idx)
                ax = axes[found_classes // 5, found_classes % 5]
                ax.imshow(denormalize(img))
                wnid = classes[label_idx]
                ax.set_title(wnid_to_words.get(wnid, wnid))
                ax.axis('off')

                found_classes += 1
                if found_classes == 10:
                    break
        if found_classes == 10:
            break

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)
    return save_path