import json

from event_generator import generate_event


NUM_EVENTS = 100000
OUTPUT_FILE = "historical_events.jsonl"


with open(OUTPUT_FILE, "w", encoding="utf-8") as file:

    for i in range(NUM_EVENTS):

        event = generate_event()

        file.write(
            json.dumps(event) + "\n"
        )

        if (i + 1) % 10000 == 0:
            print(f"Generated {i + 1} events")


print(f"Finished generating {NUM_EVENTS} events.")
print(f"Saved to {OUTPUT_FILE}")