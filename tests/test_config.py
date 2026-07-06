import unittest
import numpy as np

from configs.presets import resolve_backbone_preset
from configs.schema import ExperimentConfig
from engine.evaluator import metrics_from_confusion


class ConfigTest(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
