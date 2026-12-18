"""Offline tests for the home hub's event and notification rules."""
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

# Avoid contacting Ollama regardless of the developer's shell environment.
_env = patch.dict(os.environ)
_env.start()
os.environ.pop("HUB_LM", None)

from hub import app as hub  # noqa: E402
from hub import reply  # noqa: E402


_env.stop()


class HubTests(unittest.TestCase):
    def setUp(self):
        self.battery = patch.object(hub, "battery_days", return_value=(42.0, "test battery", 0.0))
        self.battery.start()
        reply._lm_down_until = 0.0
        hub.start({"team": "test", "status": {"battery_v": 3.8}, "seconds": 300})

    def tearDown(self):
        self.battery.stop()

    def event(self, action, cause="test"):
        return hub.event({"t": 1, "action": action, "cause": cause})

    def test_visitors_count_and_feed_battery_reading(self):
        self.event("visitor")
        self.event("visitor")
        self.event("ring")
        self.assertEqual(hub.log()["visitors"], 2)
        self.assertEqual(hub.STATE["counts"]["visitor"], 2)
        self.assertEqual(hub.battery_days.call_args.args[0]["rings_per_day"], 2)

    def test_dnd_toggles_on_and_off(self):
        on = self.event("dnd")
        self.assertTrue(on["dnd"])
        self.assertFalse(on["notified"])
        self.assertTrue(self.event("dnd")["dnd"] is False)
        self.assertEqual(hub.log()["counts"]["dnd"], 2)

    def test_ring_and_message_are_held_while_dnd_is_on(self):
        self.event("dnd")
        for action in ("ring", "message"):
            result = self.event(action, "visitor")
            self.assertFalse(result["notified"])
            self.assertIn("held for later", result["reply"])
        state = hub.log()
        self.assertEqual(state["held"], 2)
        self.assertEqual(len(state["log"]), 3)

    def test_urgent_passes_through_dnd(self):
        self.event("dnd")
        result = self.event("urgent", "shake")
        self.assertTrue(result["dnd"])
        self.assertTrue(result["notified"])
        self.assertIn("URGENT", result["reply"])

    def test_start_resets_daily_state(self):
        self.event("visitor")
        self.event("dnd")
        self.event("ring")
        hub.start({"team": "next", "status": {}, "seconds": 300})
        state = hub.log()
        self.assertEqual(state["team"], "next")
        self.assertEqual(state["visitors"], 0)
        self.assertEqual(state["counts"], {})
        self.assertEqual(state["held"], 0)
        self.assertFalse(state["dnd"])
        self.assertEqual(state["log"], [])

    def test_missing_battery_reading_is_reported_as_unknown(self):
        self.battery.stop()
        with patch.object(hub, "battery_days", return_value=(None, "unavailable", 0.0)):
            result = self.event("visitor")
        self.assertIsNone(result["days_left"])
        self.assertIn("Battery: unknown", result["reply"])
        self.battery.start()

    def test_default_template_is_deterministic_without_ollama(self):
        self.assertEqual(reply.LM, "none")
        first = reply.make_reply("visitor", "wave", 42.0, 3)
        second = reply.make_reply("visitor", "wave", 42.0, 3)
        self.assertEqual(first[0], second[0])
        self.assertEqual(first[1], "template")
        self.assertEqual(first[0], "Someone is at the door (wave). Visitor #3 today. Battery: about 42 days left.")


if __name__ == "__main__":
    unittest.main()
