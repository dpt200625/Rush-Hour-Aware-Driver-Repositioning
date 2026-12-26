"""HTTP API over the July 2024 replay: uvicorn rushhour.api:app (interactive docs at /docs)."""

from __future__ import annotations

from contextlib import asynccontextmanager
from functools import cache
from typing import Annotated

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, NaiveDatetime

from rushhour.adapter import K
from rushhour.replay import Replay

replay = cache(Replay)


@asynccontextmanager
async def lifespan(_: FastAPI):
    replay()    # load at start-up, not on the first request
    yield


app = FastAPI(title="Rush-hour-aware driver repositioning", lifespan=lifespan)


class Choice(BaseModel):
    rank: int
    zone_id: int
    zone: str
    travel_min: int


class Advice(BaseModel):
    zone_id: int
    zone: str
    time: NaiveDatetime
    choices: list[Choice]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/recommend")
def recommend(zone: int, time: NaiveDatetime, k: Annotated[int, Query(ge=1, le=K)] = 3) -> Advice:
    """The k best zones for a driver who is free in `zone` at `time` (New York time, on a half hour of July 2024)."""
    r, t = replay(), pd.Timestamp(time)
    if zone not in r.zones.index:
        raise HTTPException(404, f"zone {zone} is not one of the {len(r.zones)} Manhattan zones")
    if t not in r.times:
        raise HTTPException(404, f"time must be a half hour between {r.times[0]} and {r.times[-1]}")
    choices = [Choice(rank=row.rank, zone_id=row.dest, zone=row.zone, travel_min=row.tau_min) for row in r.advice(zone, t).head(k).itertuples()]
    return Advice(zone_id=zone, zone=r.zones[zone], time=time, choices=choices)
