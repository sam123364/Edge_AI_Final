"""Re-score the archived board evidence and isolate the knock rule on the twin."""
import json
import math
from pathlib import Path

from door_scene import make_scene
from doorbell_twin import run_twin
from score_scene import score

PROFILE = dict(word_thr=0.70, gest_thr=0.75, gest_need=3)


# SHA-256 prefixes saved by the player for the original compressed scenes.
SCENES = {1: "39b95f3a1a63", 2: "d5b8b9ef09d2", 7: "ef8531e87c85"}


def check_board(run, truth, path, day, tag):
    baseline = "baseline" in tag
    info = run["info"]
    expected = dict(word_hop=10, word_thr=0.8, word_need=2, word_cool=1,
                    gest_hop=10, gest_thr=0.8, gest_need=2, gest_cool=2, awake=6)
    if not baseline:
        expected.update(PROFILE)
    settings = dict(item.split("=", 1) for item in run["settings"].split()[1:])
    place, kernel = ("flash", "c") if baseline else ("sram", "simd")
    scene = "scene_16" + (f"_day{day}" if day != 1 else "") + ".npz"
    stats = run["summary"]
    events, actions = run["events"], run["actions"]
    checks = {
        "identity": run["team"] == 16 and run["day"] == day and run["speed"] == 1
                    and run["scene"] == {"file": scene, "sha256_12": SCENES[day]},
        "settings": {k: float(v) for k, v in settings.items()} == expected
                    and all(float(info[k]) == v for k, v in expected.items()),
        "models": all(info[m+"_model"] == "qat8" and info[m+"_type"] == "int8"
                      and info[m+"_bits"] == 8 and info[m+"_bytes"] == size
                      and info[m+"_place"] == place and info[m+"_kernel"] == kernel
                      for m, size in (("word", 43416), ("gesture", 41048))),
        "complete": run["source"] == "board" and run["valid"] and not run["problems"]
                    and stats["why"] == "end" and run["seconds"] == 300,
        "samples": stats["audio_samples"] == 4800000 and stats["imu_samples"] == 15000,
        "transport": stats["frames_ok"] == 30001 and not any(
            stats[k] for k in ("missing_frames", "bad_crc", "bad_len"))
            and not run["laptop"]["frames_dropped_from_board"] and not run["laptop"]["resyncs"],
        "counts": stats["events"] == len(events) and stats["actions"] == len(actions),
        "sequence": all(e["seq"] == i for group in (events, actions) for i, e in enumerate(group)),
        "hub": not run["hub_problems"] and len(run["hub_replies"]) == len(actions),
    }
    failures = [name for name, passed in checks.items() if not passed]
    if failures:
        raise ValueError(f"{path}: {failures}")
    dnd = False
    for event, reply in zip(actions, run["hub_replies"]):
        action = event["action"]
        if action == "dnd":
            dnd = not dnd
        notify = action != "dnd" and not (dnd and action in ("ring", "message"))
        if (reply["t"] != event["t"] or reply["action"] != action or reply["dnd"] != dnd or reply["notified"] != notify
                or not reply["reply"] or reply["days_left"] is None
                or type(reply["days_left"]) not in (int, float)
                or not math.isfinite(reply["days_left"]) or reply["days_left"] < 0
                or reply["battery_source"] != "A1 server http://127.0.0.1:8001"):
            raise ValueError(f"{path}: bad hub response at {event['t']}")
    saved = json.loads(path.with_name(path.stem + "_score.json").read_text())
    if json.loads(json.dumps(score(run, truth))) != saved:
        raise ValueError(f"{path}: score mismatch")
    print(path.name, "verified", len(actions), "decisions")


def main():
    for day, tags in [(1, ["baseline_154717", "final", "final_v2"]),
                      (2, ["day2_baseline", "day2_final", "day2_final_v2"]),
                      (7, ["day7_test_day7"])]:
        audio, motion, truth = make_scene(16, 300, day)
        for tag in tags:
            path = Path(f"run_16_{tag}.json")
            check_board(json.loads(path.read_text()), truth, path, day, tag)
        for revised in (False, True):
            run = run_twin(16, "model_word.npz", "model_gesture.npz", PROFILE, audio, motion,
                           short_knocks=revised)
            result = score(run, truth)
            actions = result["actions"]
            print(f"Day {day} twin, short_knocks={revised}: {actions['correct']}/{actions['true']}, "
                  f"{actions['false']} false, {result['false_wakes_per_hour']} false wakes/h, "
                  f"{actions['latency_avg_s']} s delay")


if __name__ == "__main__":
    main()
