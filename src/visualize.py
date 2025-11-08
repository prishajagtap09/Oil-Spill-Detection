# src/visualize.py
import matplotlib.pyplot as plt

def show_image_and_mask(image, mask, title=None):
    fig, axes = plt.subplots(1,2, figsize=(10,5))
    axes[0].imshow(image)
    axes[0].set_title('Image')
    axes[0].axis('off')
    axes[1].imshow(mask, cmap='gray')
    axes[1].set_title('Mask')
    axes[1].axis('off')
    if title:
        fig.suptitle(title)
    plt.show()
