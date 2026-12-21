"""The AI designs. Trained weights live in checkpoints/."""

from .unet import ImageUnet
from .varnet import VarNet

MODELS = {"unet": ImageUnet, "varnet": VarNet}


def build(config):
    return MODELS[config["method"]](**config["model"])
