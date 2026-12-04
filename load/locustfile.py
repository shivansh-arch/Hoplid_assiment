"""Mixed load: 80% fast fraud scoring, 20% slow RAG questions (the scenario in Section E).

    AIML_LOAD_KEY=<raw api key> locust -f load/locustfile.py --host http://localhost:8000 \
        --headless -u 20 -r 5 -t 60s --csv results/load/run

Numbers from a laptop are NOT capacity claims; they show behaviour (p95 of the fast route stays flat
while the slow route is saturated, and overload turns into fast 503s instead of timeouts).
"""
import os
import random
import uuid
from datetime import UTC, datetime

from locust import HttpUser, between, task

KEY = os.environ.get("AIML_LOAD_KEY", "demo-staff-key-change-me")
QUESTIONS = [
    "Who must approve a normal change?",
    "What torque should the CP-200 seal bolts be tightened to?",
    "How do I reboot the EG-5 edge gateway safely?",
    "What does chiller alarm code E101 mean?",
    "What is on the cafeteria menu on Fridays?",
]


def txn() -> dict:
    """Velocity features are computed by the server from each account's history (the default), so the load
    test sends real account ids and current timestamps and lets that history build up."""
    return {"transaction_id": uuid.uuid4().hex, "account_id": f"acct-{random.randint(1, 500)}",
            "amt": round(random.uniform(5, 800), 2), "category": "grocery_pos",
            "ts": datetime.now(UTC).replace(tzinfo=None).isoformat(timespec="seconds"),
            "merch_lat": 36.1, "merch_long": -95.9, "dob": "1985-04-02", "city_pop": 50000,
            "lat": 36.0, "long": -96.0}


class ApiUser(HttpUser):
    wait_time = between(0.05, 0.3)

    def on_start(self):
        self.client.headers.update({"X-API-Key": KEY})

    @task(8)
    def score(self):
        self.client.post("/v1/fraud/score", json={"transactions": [txn() for _ in range(10)]},
                         name="/v1/fraud/score")

    @task(2)
    def rag(self):
        with self.client.post("/v1/rag/query", json={"question": random.choice(QUESTIONS)},
                              name="/v1/rag/query", catch_response=True) as r:
            if r.status_code in (429, 503):
                # Expected back-pressure, but reported as its own failure type so it is never hidden
                # inside the success latency numbers (a 503 after the queue wait looks like a slow 200).
                r.failure(f"shed {r.status_code} {r.json().get('error', {}).get('code')}")
