import unittest

import torch
import torch.nn as nn

from UNetFormer_MMSAM import MultiModalRMSConditionedAffine


class MRCDTanhTest(unittest.TestCase):
    def test_final_preserves_initial_identity_and_uses_three_descriptors(self):
        module = MultiModalRMSConditionedAffine(16)
        sample = torch.randn(2, 16, 8, 8)
        source = torch.randn(2, 16, 8, 8)
        output = module(sample, source)
        self.assertLess((output - sample).abs().max(), 1e-6)
        self.assertEqual(module.condition_mlp[0].in_features, 48)
        self.assertIsInstance(module.descriptor_norm, nn.Identity)
        self.assertEqual(module.rms_condition(source).shape, (2, 48))
        self.assertEqual(module.r, 2)
        self.assertAlmostEqual(float(module.alpha.detach()), 0.0)

    def test_three_fixed_radius_bands_are_complementary(self):
        module = MultiModalRMSConditionedAffine(16)
        low, mid, high = module.three_band_masks(torch.randn(2, 16, 8, 8))
        self.assertTrue(torch.equal(low + mid + high, torch.ones_like(low)))

    def test_tanh_modulation_is_bounded(self):
        module = MultiModalRMSConditionedAffine(16)
        sample = torch.randn(2, 16, 8, 8)
        source = torch.randn(2, 16, 8, 8)
        descriptor = module.rms_condition(source)
        gamma, beta = module.condition_mlp(descriptor).chunk(2, dim=1)
        raw = gamma[:, :, None, None] * module.feature_norm(sample) + beta[:, :, None, None]
        self.assertLessEqual(float(torch.tanh(raw).abs().max().detach()), 1.0)

    def test_matches_reference_equation(self):
        module = MultiModalRMSConditionedAffine(16)
        sample = torch.randn(2, 16, 8, 8)
        source = torch.randn(2, 16, 8, 8)
        descriptor = module.rms_condition(source)
        gamma, beta = module.condition_mlp(descriptor).chunk(2, dim=1)
        raw = gamma[:, :, None, None] * module.feature_norm(sample) + beta[:, :, None, None]
        expected = sample + module.alpha * torch.tanh(raw)
        actual = module(sample, source)
        self.assertTrue(torch.equal(actual, expected))


if __name__ == "__main__":
    unittest.main()
