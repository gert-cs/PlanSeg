"""U-Net definition and input normalization."""
import torch

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_unet(encoder='resnet34', pretrained=True, num_classes=5):
    """U-Net from segmentation_models_pytorch with an ImageNet-pretrained encoder."""
    import segmentation_models_pytorch as smp   # imported here so tests do not need it
    return smp.Unet(encoder_name=encoder, encoder_weights='imagenet' if pretrained else None,
                    classes=num_classes)


def normalize(images, device):
    """B x 3 x H x W float images in 0..1 (data interface default) -> ImageNet-normalized on device.

    The data interface does not normalize, so this is the only place normalization happens.
    """
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    return (images.to(device, non_blocking=True).float() - mean) / std
