import unittest

import torch

from trainer.ippo_training_control import ScheduleRules, ValidationControl


class ValidationControlTest(unittest.TestCase):
    def test_best_scheduler_patience_and_resume(self):
        optimizer = torch.optim.Adam([torch.nn.Parameter(torch.tensor(0.0))], lr=2.5e-4)
        controller = ValidationControl()
        for episode in range(25, 201, 25):
            result = controller.observe(episode, 100.0, True, [optimizer])
        self.assertEqual(controller.scheduler_reference, 100.0)
        self.assertEqual(controller.early_bad_validations, 7)
        self.assertFalse(result["stop"])
        self.assertTrue(controller.observe(225, 99.8, True, [optimizer])["save_best"])
        self.assertEqual(controller.early_bad_validations, 8)
        restored = ValidationControl.from_state_dict(controller.state_dict())
        for episode in (250, 275):
            restored.observe(episode, 100.0, True, [optimizer])
        result = restored.observe(300, 100.0, True, [optimizer])
        self.assertTrue(result["reduce_lr"])
        self.assertTrue(result["stop"])
        self.assertEqual(optimizer.param_groups[0]["lr"], 1.25e-4)
        self.assertEqual(restored.best_episode, 225)

    def test_invalid_validation_does_not_improve_or_stop(self):
        controller = ValidationControl()
        optimizer = torch.optim.Adam([torch.nn.Parameter(torch.tensor(0.0))], lr=2.5e-4)
        result = controller.observe(25, float("nan"), True, [optimizer])
        self.assertFalse(result["save_best"])
        self.assertIsNone(controller.best_checkpoint_score)
        self.assertTrue(controller.observe(1000, 100.0, True, [optimizer])["stop"])

    def test_hard_cap_stops_even_if_invalid_and_resume_rules(self):
        controller = ValidationControl(rules=ScheduleRules(max_episodes=200))
        optimizer = torch.optim.Adam([torch.nn.Parameter(torch.tensor(0.0))], lr=2.5e-4)
        self.assertTrue(controller.observe(200, float("nan"), True, [optimizer])["stop"])
        # Pilot (200) -> main run (1000): only the hard cap may change on resume.
        resumed = ValidationControl.from_state_dict(controller.state_dict(), ScheduleRules())
        self.assertEqual(resumed.rules.max_episodes, 1000)
        with self.assertRaises(ValueError):
            ValidationControl.from_state_dict(controller.state_dict(), ScheduleRules(early_stop_patience=5))

    def test_lr_floor(self):
        optimizer = torch.optim.Adam([torch.nn.Parameter(torch.tensor(0.0))], lr=3e-5)
        controller = ValidationControl()
        for episode in range(25, 326, 25):
            controller.observe(episode, 100.0, True, [optimizer])
        self.assertEqual(optimizer.param_groups[0]["lr"], 2.5e-5)


if __name__ == "__main__":
    unittest.main()
