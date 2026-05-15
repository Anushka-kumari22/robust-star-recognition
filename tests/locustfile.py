"""
Load test — 50 concurrent users hitting /identify

Run:
locust -f tests/locustfile.py \
    --headless \
    -u 50 \
    -r 10 \
    --run-time 60s \
    --host http://localhost:8000
"""

import random

from locust import HttpUser, between, task


class StarIdentificationUser(HttpUser):

    wait_time = between(0.1, 0.5)

    @task
    def identify(self):

        n = random.randint(5, 15)

        self.client.post(
            "/identify",

            headers={
                "X-API-Key": ""
            },

            json={

                "guide_ra": random.uniform(0, 360),

                "guide_dec": random.uniform(-90, 90),

                "comp_ra": [
                    random.uniform(0, 360)
                    for _ in range(n)
                ],

                "comp_dec": [
                    random.uniform(-90, 90)
                    for _ in range(n)
                ],

                "comp_mag": [
                    random.uniform(1.0, 6.0)
                    for _ in range(n)
                ],

                "top_k": 5,
            },

            name="/identify",
        )

    @task(3)
    def health(self):

        self.client.get(
            "/health",
            name="/health",
        )
