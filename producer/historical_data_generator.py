import argparse
import json
import random
from datetime import datetime, timedelta
from pathlib import Path

from event_generator import EventGenerator


DEFAULT_OUTPUT_FILE = Path(__file__).resolve().parent.parent / "historical_events.jsonl"


def generate_historical_data(
    num_events=100000,
    output_file=DEFAULT_OUTPUT_FILE,
    seed=42,
    days=90,
    start_time=None,
):
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    generator = EventGenerator(seed=seed)

    if start_time is None:
        base_time = datetime.now() - timedelta(days=days)
    else:
        base_time = datetime.fromisoformat(start_time)

    total_seconds = max(days * 86400, num_events)
    avg_step = total_seconds / max(num_events, 1)
    current_time = base_time

    progress_step = max(num_events // 10, 1)

    with output_path.open("w", encoding="utf-8") as file:
        for i in range(num_events):
            # Advance simulated time monotonically with jitter.
            step = rng.uniform(0.2 * avg_step, 1.8 * avg_step)
            current_time = current_time + timedelta(seconds=step)

            event = generator.generate_event(timestamp=current_time)
            file.write(json.dumps(event) + "\n")

            if (i + 1) % progress_step == 0 or (i + 1) == num_events:
                print(f"Generated {i + 1}/{num_events} events")

    print(f"Finished generating {num_events} events (seed={seed}, days={days}).")
    print(f"Saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic historical e-commerce events as JSONL."
    )
    parser.add_argument("--num-events", type=int, default=100000)
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT_FILE))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--days", type=int, default=90)
    parser.add_argument(
        "--start-time",
        type=str,
        default=None,
        help="Optional ISO-8601 start timestamp (defaults to now - days).",
    )
    args = parser.parse_args()

    generate_historical_data(
        num_events=args.num_events,
        output_file=args.output,
        seed=args.seed,
        days=args.days,
        start_time=args.start_time,
    )


if __name__ == "__main__":
    main()
