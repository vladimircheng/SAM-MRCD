import unittest

import torch
import torch.nn as nn

from UNetFormer_MMSAM import MultiModalRMSConditionedAffine


class MRCDTanhTest(unittest.TestCase):
    def test_preserves_initial_identity_and_uses_four_descriptors(self):
        module = MultiModalRMSConditionedAffine(16, r=2)
        sample = torch.randn(2, 16, 8, 8)
        source = torch.randn(2, 16, 8, 8)
        output = module(sample, source)
        self.assertLess((output - sample).abs().max(), 1e-6)
        self.assertEqual(module.condition_mlp[0].in_features, 64)
        self.assertIsInstance(module.descriptor_norm, nn.Identity)
        self.assertIn("mid_ratio", module.last_diagnostics)
        self.assertAlmostEqual(float(module.last_diagnostics["alpha"]), 0.0)

    def test_three_fixed_radius_bands_are_complementary(self):
        module = MultiModalRMSConditionedAffine(16, r=2)
        low, mid, high = module.three_band_masks(torch.randn(2, 16, 8, 8))
        self.assertTrue(torch.equal(low + mid + high, torch.ones_like(low)))

    def test_tanh_modulation_is_bounded(self):
        module = MultiModalRMSConditionedAffine(16, r=2)
        sample = torch.randn(2, 16, 8, 8)
        source = torch.randn(2, 16, 8, 8)
        module(sample, source)
        self.assertLessEqual(float(module.last_diagnostics["modulation"].abs().max()), 1.0)
        self.assertGreaterEqual(float(module.last_diagnostics["raw_modulation"].abs().max()), 0.0)


if __name__ == "__main__":
    unittest.main()
