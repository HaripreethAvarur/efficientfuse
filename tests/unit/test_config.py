import unittest

from efficientfuse.config import ExperimentConfig


class ConfigTests(unittest.TestCase):
    def test_round_trip_and_single_shape_case(self):
        config = ExperimentConfig.from_dict({"shapes": [[32, 256], [1024, 4096]]})
        self.assertEqual(len(config.shapes), 2)
        self.assertEqual(config.for_shape((32, 256)).shapes, ((32, 256),))
        self.assertEqual(ExperimentConfig.from_dict(config.to_dict()), config)

    def test_invalid_or_unsupported_config_is_not_silently_accepted(self):
        for data in (
            {"round": 5},
            {"shapes": [[True, 256]]},
            {"modes": ["launch", "launch"]},
            {"workload": "w9"},
            {"dtype": "float16"},
            {"device": "cuda"},
            {"latency_tolerance": float("nan")},
            {"rounds": True},
            {"seed": -1},
            {"eager_baseline": 1},
            {"shapes": [[1, 2], [1, 2]]},
        ):
            with self.subTest(data=data), self.assertRaises(ValueError):
                ExperimentConfig.from_dict(data)

    def test_cpu_development_explicit_and_short_windows_allowed_only_there(self):
        config = ExperimentConfig.from_dict(
            {"device": "cpu", "modes": ["launch"], "window_seconds": 0.01}
        )
        self.assertTrue(config.measurement().allow_cpu)
        with self.assertRaises(ValueError):
            ExperimentConfig(window_seconds=0.01)


if __name__ == "__main__":
    unittest.main()
