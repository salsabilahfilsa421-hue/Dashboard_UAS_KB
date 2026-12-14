"""Integrasi hasil klasifikasi ML dengan peta dan rute A-Star.

Alur integrasi:
    kelas hasil klasifikasi  ->  warna titik pada peta (satu warna per kelas)
    kelas hasil klasifikasi  ->  tingkat keparahan (bobot)
    tingkat keparahan        ->  penalti biaya ruas jalan pada graf A-Star
    tingkat keparahan        ->  prioritas urutan kunjungan titik inspeksi

Modul ini tidak bergantung pada Streamlit supaya logikanya bisa diuji
secara terpisah. osmnx dan networkx hanya diimpor saat fungsi rute dipakai.
"""
from __future__ import annotations

from typing import Iterable

import pandas as pd

# ---------------------------------------------------------------------
# TINGKAT KEPARAHAN
# ---------------------------------------------------------------------
# Urutan dari paling berat ke paling ringan. Tingkat keparahan dipakai
# untuk bobot A-Star dan prioritas kunjungan, bukan untuk warna.
SEVERITY = {
    "kritis": {"label": "Kritis", "short": "Lubang", "weight": 3},
    "parah": {"label": "Parah", "short": "Retak parah", "weight": 2},
    "ringan": {"label": "Ringan", "short": "Retak", "weight": 1},
}

# Warna penanda: setiap jenis kerusakan punya warna sendiri.
CLASS_STYLE = {
    "pothole": {"name": "Merah", "color": "#DC2626", "text": "#FFFFFF"},
    "alligator cracking": {"name": "Kuning", "color": "#EAB308", "text": "#1F2937"},
    "longitudinal cracking": {"name": "Hijau", "color": "#16A34A", "text": "#FFFFFF"},
    "lateral cracking": {"name": "Ungu", "color": "#7C3AED", "text": "#FFFFFF"},
}
DEFAULT_STYLE = {"name": "Abu-abu", "color": "#64748B", "text": "#FFFFFF"}

# Pemetaan kelas model -> tingkat keparahan. Ubah di sini jika kriteria
# keparahan penelitian berbeda; peta, rute, dan legenda ikut menyesuaikan.
CLASS_SEVERITY = {
    "pothole": "kritis",
    "alligator cracking": "parah",
    "lateral cracking": "ringan",
    "longitudinal cracking": "ringan",
}

DEFAULT_SEVERITY = "ringan"


def severity_key(class_name: str) -> str:
    return CLASS_SEVERITY.get(str(class_name), DEFAULT_SEVERITY)


def severity_info(class_name: str) -> dict:
    return SEVERITY[severity_key(class_name)]


def class_style(class_name: str) -> dict:
    return CLASS_STYLE.get(str(class_name), DEFAULT_STYLE)


def class_color(class_name: str) -> str:
    return class_style(class_name)["color"]


def add_severity(frame: pd.DataFrame, reference: str = "mobile") -> pd.DataFrame:
    """Tambahkan kolom kelas acuan dan tingkat keparahan.

    reference: "mobile" memakai MobileNetV2, "svm" memakai HOG-SVM.
    """
    frame = frame.copy()
    source = "svm_class" if reference == "svm" else "mobile_class"
    if frame.empty:
        for column in ("acuan_class", "severity", "severity_label",
                       "severity_weight"):
            frame[column] = pd.Series(dtype="object")
        return frame
    frame["acuan_class"] = frame[source].astype(str)
    frame["severity"] = frame["acuan_class"].map(severity_key)
    frame["severity_label"] = frame["severity"].map(
        lambda key: SEVERITY[key]["label"]
    )
    frame["severity_weight"] = frame["severity"].map(
        lambda key: SEVERITY[key]["weight"]
    )
    return frame


# ---------------------------------------------------------------------
# A-STAR BERBOBOT KERUSAKAN
# ---------------------------------------------------------------------
def build_edge_penalties(graph, records: pd.DataFrame) -> dict:
    """Petakan setiap titik kerusakan ke ruas jalan terdekat.

    Hasil: {(u, v): [(id_titik, bobot_keparahan), ...]}. Ruas dua arah
    dicatat di kedua arah. Pemetaan selalu dibuat, termasuk saat penalti
    dimatikan, supaya jumlah ruas rusak yang dilalui tetap bisa dilaporkan.
    """
    import osmnx as ox

    if records.empty:
        return {}

    edges = ox.distance.nearest_edges(
        graph,
        X=[float(value) for value in records["longitude"]],
        Y=[float(value) for value in records["latitude"]],
    )
    penalties: dict[tuple, list] = {}
    for (u, v, _key), (_, row) in zip(edges, records.iterrows()):
        entry = (int(row["id"]), float(row["severity_weight"]))
        penalties.setdefault((u, v), []).append(entry)
        if graph.has_edge(v, u):
            penalties.setdefault((v, u), []).append(entry)
    return penalties


def _make_weight(edge_penalties: dict, exclude: set[int], factor: float):
    """Fungsi bobot A-Star: panjang ruas dikali (1 + faktor * total bobot).

    Penalti titik asal dan tujuan pada ruas itu tidak dihitung, karena
    kedua titik itu memang sengaja didatangi. Bobot selalu >= panjang ruas,
    sehingga heuristik jarak garis lurus tetap admissible.
    """
    def weight(u, v, data):
        base = min(float(edge.get("length", 1.0)) for edge in data.values())
        extra = 0.0
        for record_id, severity_weight in edge_penalties.get((u, v), ()):
            if record_id not in exclude:
                extra += factor * severity_weight
        return base * (1.0 + extra)

    return weight


def _astar_leg(graph, origin, target, edge_penalties, exclude, factor):
    import networkx as nx
    import osmnx as ox

    def heuristic(a, b):
        return ox.distance.great_circle(
            graph.nodes[a]["y"], graph.nodes[a]["x"],
            graph.nodes[b]["y"], graph.nodes[b]["x"],
        )

    weight = _make_weight(edge_penalties, exclude, factor)
    path = nx.astar_path(graph, origin, target, heuristic=heuristic,
                         weight=weight)

    distance = 0.0
    cost = 0.0
    damaged: set[int] = set()
    for a, b in zip(path[:-1], path[1:]):
        data = graph.get_edge_data(a, b)
        distance += min(float(edge["length"]) for edge in data.values())
        cost += weight(a, b, data)
        for record_id, _ in edge_penalties.get((a, b), ()):
            if record_id not in exclude:
                damaged.add(record_id)
    return path, distance, cost, damaged


ORDER_NEAREST = "nearest"
ORDER_PRIORITY = "priority"


def plan_route(graph, records: pd.DataFrame, start_id: int,
               target_ids: Iterable[int], order_mode: str = ORDER_PRIORITY,
               penalty_factor: float = 1.0) -> dict:
    """Susun rute inspeksi dengan A-Star yang memakai hasil klasifikasi ML.

    records       : seluruh titik inspeksi (kolom id, latitude, longitude,
                    severity, severity_weight). Seluruhnya dipakai untuk
                    penalti ruas, bukan hanya titik yang dikunjungi.
    order_mode    : ORDER_NEAREST memilih titik dengan biaya terendah;
                    ORDER_PRIORITY memilih biaya / bobot keparahan terendah,
                    sehingga kerusakan berat lebih cepat dikunjungi.
    penalty_factor: 0 menonaktifkan penalti ruas rusak (A-Star murni jarak).
                    Ruas rusak yang dilalui tetap dilaporkan.
    """
    import networkx as nx  # noqa: F401  (dipakai oleh exception pemanggil)
    import osmnx as ox

    by_id = {int(row["id"]): row for _, row in records.iterrows()}
    start_id = int(start_id)
    remaining = [int(i) for i in target_ids if int(i) != start_id]
    if not remaining:
        raise ValueError("Pilih minimal satu titik tujuan.")

    node_of = {
        record_id: ox.distance.nearest_nodes(
            graph, X=float(row["longitude"]), Y=float(row["latitude"])
        )
        for record_id, row in by_id.items()
        if record_id == start_id or record_id in remaining
    }
    edge_penalties = build_edge_penalties(graph, records)

    current_id = start_id
    visit_order = [start_id]
    all_nodes: list = []
    legs: list[dict] = []
    total_distance = 0.0
    total_cost = 0.0
    damaged_all: set[int] = set()

    while remaining:
        candidates = []
        for record_id in remaining:
            path, distance, cost, damaged = _astar_leg(
                graph, node_of[current_id], node_of[record_id],
                edge_penalties, {current_id, record_id}, float(penalty_factor),
            )
            weight = float(by_id[record_id]["severity_weight"])
            score = cost / weight if order_mode == ORDER_PRIORITY else cost
            candidates.append((score, record_id, path, distance, cost, damaged))

        score, chosen, path, distance, cost, damaged = min(
            candidates, key=lambda item: item[0]
        )
        all_nodes.extend(path if not all_nodes else path[1:])
        total_distance += distance
        total_cost += cost
        damaged_all |= damaged
        legs.append({
            "dari": current_id,
            "ke": chosen,
            "jarak_m": distance,
            "biaya_m": cost,
            "ruas_rusak": sorted(damaged),
        })
        visit_order.append(chosen)
        current_id = chosen
        remaining.remove(chosen)

    coords = [(graph.nodes[n]["y"], graph.nodes[n]["x"]) for n in all_nodes]
    return {
        "order": visit_order,
        "legs": legs,
        "coords": coords,
        "nodes": len(all_nodes),
        "distance_m": total_distance,
        "cost_m": total_cost,
        "damaged_ids": sorted(damaged_all),
        "order_mode": order_mode,
        "penalty_factor": float(penalty_factor),
    }
