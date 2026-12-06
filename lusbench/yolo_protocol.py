"""Training overrides for the pinned Ultralytics segmentation backends."""
import math
import random

import torch
from ultralytics.data.augment import Albumentations, Compose, RandomPerspective


class OccasionallyAffine:
    def __init__(self, transform):
        self.transform = transform

    def __call__(self, labels):
        return self.transform(labels) if random.random() < 0.35 else labels


def configure_transforms(pipeline):
    selected = []
    for transform in pipeline.transforms:
        if isinstance(transform, Albumentations):
            continue
        if isinstance(transform, Compose):
            configure_transforms(transform)
        elif isinstance(transform, RandomPerspective):
            transform = OccasionallyAffine(transform)
        selected.append(transform)
    pipeline.transforms = selected


class BenchmarkTrainingMixin:
    def build_dataset(self, img_path, mode="train", batch=None):
        dataset = super().build_dataset(img_path, mode, batch)
        if mode == "train":
            configure_transforms(dataset.transforms)
        return dataset

    def optimizer_step(self):
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad()
        if self.ema:
            self.ema.update(self.model)

    def validate(self):
        previous = self.best_fitness
        metrics, dice = super().validate()
        if dice is not None and previous is not None and dice <= previous + 1e-4:
            self.best_fitness = previous
            # Upstream saves best on equality; preserve the previous checkpoint on ties.
            return metrics, min(dice, math.nextafter(previous, -math.inf))
        return metrics, dice
