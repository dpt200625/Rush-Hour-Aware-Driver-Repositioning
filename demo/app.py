"""Map demo over July 2024: streamlit run demo/app.py"""

import altair as alt
import pandas as pd
import streamlit as st
from shapely.geometry import mapping

from rushhour.replay import Replay
from rushhour.zones import load_zone_shapes

START, ZONE = pd.Timestamp("2024-07-10 17:30"), 239    # a Wednesday evening rush hour, Upper West Side South
GROUPS = {"1st choice": "#184f95", "2nd and 3rd": "#5598e7", "4th to 8th": "#cde2fb", "Not considered": "#f0efec"}
INK, BEST, SURFACE = "#0b0b0b", "#eb6834", "#ffffff"
REPO = "https://github.com/dpt200625/Rush-Hour-Aware-Driver-Repositioning"

st.set_page_config(page_title="Where should the driver go next?", layout="wide")


@st.cache_resource(show_spinner="Loading July 2024 …")
def load() -> tuple[Replay, dict]:
    replay = Replay()
    shapes = load_zone_shapes(replay.cfg)
    return replay, {z: mapping(shapes[z].simplify(100)) for z in replay.zones.index}    # 100 feet


def group(rank: float) -> str:
    return list(GROUPS)[0 if rank == 1 else 1 if rank <= 3 else 2 if rank <= 8 else 3]


def zone_map(advice: pd.DataFrame, zone: int) -> alt.LayerChart:
    """Every zone filled by the rank of the advice; a click on a zone moves the driver there."""
    rank, best = advice.set_index("dest")["rank"], advice.loc[advice["best_net"], "dest"].iloc[0]
    features = [{"type": "Feature", "geometry": g, "zone_id": int(z), "zone": replay.zones[z], "group": group(rank.get(z, 9))} for z, g in shapes.items()]

    def layer(rows: list[dict]) -> alt.Chart:
        return alt.Chart(alt.Data(values=rows))

    fill = alt.Color("group:N", title="Advice", scale=alt.Scale(domain=list(GROUPS), range=list(GROUPS.values())), legend=alt.Legend(orient="top-left"))
    zones = layer(features).mark_geoshape(stroke=SURFACE, strokeWidth=1, cursor="pointer").encode(
        color=fill, tooltip=[alt.Tooltip("zone:N", title="Zone"), alt.Tooltip("group:N", title="Advice")])
    zones = zones.add_params(alt.selection_point("clicked", fields=["zone_id"]))
    outline = lambda z, color, dash: layer([f for f in features if f["zone_id"] == z]).mark_geoshape(filled=False, stroke=color, strokeWidth=3, strokeDash=dash)
    return (zones + outline(zone, INK, [1, 0]) + outline(best, BEST, [5, 3])).project("identity", reflectY=True).properties(height=640)


def move_driver() -> None:
    clicked = st.session_state["map"].selection.get("clicked")
    if clicked:
        st.session_state["zone"] = clicked[0]["zone_id"]


replay, shapes = load()
st.session_state.setdefault("zone", ZONE)    # the map and the box below share this value
st.title("Where should the driver go next?")
st.markdown("A ride-hailing driver in Manhattan has just become free. The model compares staying with moving to the 7 nearest zones. "
            "Pick a moment in July 2024, then click the driver's zone on the map.")

day_box, time_box, zone_box = st.columns([1, 2, 2])
day = day_box.date_input("Day", START.date(), min_value=replay.times[0].date(), max_value=replay.times[-1].date())
half_hours = [t.strftime("%H:%M") for t in replay.times[replay.times.date == day]]
time = time_box.select_slider("Time", half_hours, START.strftime("%H:%M"))
zone = zone_box.selectbox("Driver's zone", replay.zones.sort_values().index, format_func=lambda z: f"{replay.zones[z]} ({z})", key="zone")
t = pd.Timestamp(f"{day} {time}")
advice, city = replay.advice(zone, t), replay.at(t)
first, best = advice.iloc[0], advice[advice["best_net"]].iloc[0]

left, right = st.columns([3, 2], gap="large")
with left:
    st.altair_chart(zone_map(advice, zone), key="map", on_select=move_driver, alt="Map of Manhattan zones coloured by the advice")
    st.caption("Black outline: the driver's zone. Orange dashes: the zone that turned out best.")
with right:
    st.subheader(f"Stay in {first['zone']}" if first["dest"] == zone else f"Go to {first['zone']}, {first['tau_min']} min away")
    st.markdown("The first choice **was the best** of the 8 zones." if first["best_net"] else
                f"The best zone turned out to be **{best['zone']}**, our choice number {best['rank']}.")
    table = pd.DataFrame({"Choice": advice["rank"], "Zone": advice["zone"], "Travel, min": advice["tau_min"], "Net demand": advice["net"]})
    st.table(table, hide_index=True)
    st.caption("Net demand is what really happened: requests minus drop-offs in the 30 minutes after arrival. The model never sees it.")
    hits = city.loc[city["rank"] == 1, "best_net"]
    st.markdown(f"At this moment the first choice was the best one in **{hits.sum()} of {len(hits)}** zones. "
                "Over all of July it was the best in **59.8 %** of cases; the 28-day average alone reaches 54.0 %.")

st.divider()
st.caption(f"A personal project on past data, not live advice. Source: NYC Taxi and Limousine Commission, 2024 High Volume FHV Trip Data (NYC Open Data bqxa-629f), "
           f"cleaned and counted per zone and minute. [Code and method]({REPO})")
