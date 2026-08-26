import unittest
import numpy as np

from configs.presets import resolve_backbone_preset
from configs.schema import ExperimentConfig
from engine.evaluator import metrics_from_confusion


class ConfigTest(unittest.TestCase):
    def test_release_defaults_match_the_fixed_protocol(self):
        config = ExperimentConfig()
        self.assertEqual(config.seed, 3407)
        self.assertEqual(config.ce_loss_weight, 0.7)
        self.assertEqual(config.dice_loss_weight, 0.3)

    def test_decode_channels_must_be_divisible_by_eight(self):
        with self.assertRaises(ValueError):
            ExperimentConfig(decode_channels=130).validate()

    def test_vit_presets_match_injection_contract(self):
        for scale, expected in {"b": (2, 5, 8), "l": (5, 11, 17), "h": (7, 15, 23)}.items():
            config = resolve_backbone_preset(ExperimentConfig(vit_scale=scale))
            self.assertEqual(config.injection_blocks, expected)
            self.assertEqual(config.injection_blocks, config.global_attention_blocks[:3])

    def test_metrics_exclude_clutter_from_means(self):
        confusion = np.diag([10, 10, 10, 10, 10, 0])
        confusion[5, 0] = 20
        metrics = metrics_from_confusion(confusion, evaluated_classes=5)
        self.assertLess(metrics["miou"], 1.0)
        self.assertLess(metrics["mf1"], 1.0)
        self.assertEqual(metrics["oa"], 1.0)
        self.assertIn("clutter", metrics["per_class"])
        self.assertEqual(metrics["excluded_from_totals"], ["clutter"])

    def test_metrics_can_ignore_excluded_ground_truth_pixels(self):
        confusion = np.array([
            [10, 0, 5],
            [0, 10, 0],
            [20, 0, 5],
        ])
        metrics = metrics_from_confusion(
            confusion,
            evaluated_classes=2,
            class_names=("class_a", "class_b", "others"),
            ignore_excluded_ground_truth=True,
        )
        self.assertAlmostEqual(metrics["miou"], (2 / 3 + 1) / 2)
        self.assertAlmostEqual(metrics["mf1"], (0.8 + 1) / 2)
        self.assertAlmostEqual(metrics["oa"], 0.8)
        self.assertEqual(set(metrics["per_class"]), {"class_a", "class_b"})
        self.assertEqual(metrics["ignored_ground_truth_classes"], ["others"])

    def test_whu_uses_official_80_20_full_tile_split(self):
        config = resolve_backbone_preset(ExperimentConfig(dataset="whu-opt-sar", eval_stride=0))
        self.assertEqual(len(config.train_split), 80)
        self.assertEqual(len(config.validation_split), 20)
        self.assertEqual(config.validation_split, config.test_split)
        self.assertEqual(config.eval_stride, 256)
        self.assertTrue(set(config.train_split).isdisjoint(config.test_split))


if __name__ == "__main__":
    unittest.main()
