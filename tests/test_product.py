"""The API and the demo must give the same answer, and the API must refuse what it cannot answer."""
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from rushhour.aggregate import events_file
from rushhour.api import app
from rushhour.config import PROJECT_ROOT, july_config, load_config
from rushhour.model import MODEL_FILE

pytestmark = pytest.mark.skipif(not (MODEL_FILE.exists() and events_file(july_config(load_config())).exists()), reason="July data or the trained model is missing")


@pytest.fixture(scope="module")
def api():
    with TestClient(app) as client:
        yield client


@pytest.fixture(scope="module")
def demo():
    return AppTest.from_file(PROJECT_ROOT / "demo" / "app.py", default_timeout=60).run()


@pytest.mark.parametrize("zone, day, time", [(239, "2024-07-10", "17:30"), (161, "2024-07-04", "00:00"), (74, "2024-07-31", "23:00")])
def test_demo_and_api_give_the_same_answer(api, demo, zone, day, time):
    demo.date_input[0].set_value(pd.Timestamp(day).date()).run()
    demo.select_slider[0].set_value(time)
    demo.selectbox[0].set_value(zone).run()
    assert not demo.exception
    table = demo.table[0].value
    choices = api.get("/recommend", params={"zone": zone, "time": f"{day}T{time}", "k": 8}).json()["choices"]
    assert [(c["rank"], c["zone"], c["travel_min"]) for c in choices] == list(table[["Choice", "Zone", "Travel, min"]].itertuples(index=False, name=None))


@pytest.mark.parametrize("change, status", [({}, 200), ({"zone": 1}, 404), ({"time": "2024-07-10T17:31"}, 404), ({"time": "2024-07-31T23:30"}, 404), ({"time": "2024-07-10T17:30Z"}, 422), ({"k": 9}, 422)])
def test_api_refuses_what_it_cannot_answer(api, change, status):
    r = api.get("/recommend", params={"zone": 239, "time": "2024-07-10T17:30"} | change)
    assert r.status_code == status
    assert status != 200 or len(r.json()["choices"]) == 3
