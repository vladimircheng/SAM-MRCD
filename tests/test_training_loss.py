import unittest

import torch
import torch.nn as nn

from engine.trainer import _masked_dice_loss, _v12_loss


class TrainingLossTest(unittest.TestCase):
    def test_only_255_is_ignored_by_training_loss(self):
        logits = torch.randn(1, 6, 2, 2)
        target = torch.tensor([[[0, 5], [1, 255]]])
        weights = torch.ones(6)
        criterion = nn.CrossEntropyLoss(label_smoothing=0.10, reduction="none", ignore_index=255)

        original = _v12_loss(logits, target, weights, criterion)
        changed_ignore = logits.clone()
        changed_ignore[:, :, 1, 1] = torch.randn(6) * 100
        modified_ignore = _v12_loss(changed_ignore, target, weights, criterion)
        self.assertTrue(torch.allclose(original, modified_ignore))

        changed_clutter = logits.clone()
        changed_clutter[:, :, 0, 1] = torch.randn(6) * 100
        modified_clutter = _v12_loss(changed_clutter, target, weights, criterion)
        self.assertFalse(torch.allclose(original, modified_clutter))

    def test_masked_dice_ignores_255_and_includes_clutter(self):
        logits = torch.randn(1, 6, 2, 2)
        target = torch.tensor([[[0, 5], [1, 255]]])
        original = _masked_dice_loss(logits, target, classes=6, ignore_index=255)

        changed_ignore = logits.clone()
        changed_ignore[:, :, 1, 1] = torch.randn(6) * 100
        self.assertTrue(torch.allclose(original, _masked_dice_loss(changed_ignore, target, 6, 255)))

        changed_clutter = logits.clone()
        changed_clutter[:, :, 0, 1] = torch.randn(6) * 100
        self.assertFalse(torch.allclose(original, _masked_dice_loss(changed_clutter, target, 6, 255)))


if __name__ == "__main__":
    unittest.main()
