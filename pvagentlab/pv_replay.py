"""Build conservative P2 retrieval pools from the pinned PV archive."""
from collections import Counter, defaultdict
import csv
from datetime import date
import hashlib
import statistics

import numpy as np

from .audit import BACKGROUND, CONTROLS, EXPECTED, PROTOCOL, clean, number, screen, write
from .science import Task


SYSTEMS = {
    "meso-nip": ("nip", "SLG|FTO", "TiO2-c|TiO2-mp", "Spiro-MeOTAD", "Au"),
    "planar-nip": ("nip", "SLG|FTO", "TiO2-c", "Spiro-MeOTAD", "Au"),
    "planar-pin": ("pin", "SLG|ITO", "PCBM-60", "PEDOT:PSS", "Al"),
}
FEATURES = ("Cs_fraction", "FA_fraction", "MA_fraction", "Br_fraction", "I_fraction")
P1 = {"2628f419f723148bd6ff", "40767fba07231e0459c9"}
VERSION = "zenodo-5837035-v1.0.1-p2-v2"
MIN_POOL = 15
MIN_SOURCES = 3
MAX_POOL = 128


def fractions(row, site, allowed, totals):
    field = f"Perovskite_composition_{site}_ions"
    ions = clean(row[field]).split(";")
    values = [number(s) for s in clean(row[field + "_coefficients"]).split(";")]
    if (not set(ions) <= set(allowed) or len(set(ions)) != len(ions)
            or len(ions) != len(values) or any(v is None or v < 0 for v in values)):
        return None
    total = sum(values)
    if not any(abs(total - expected) <= 0.015 for expected in totals):
        return None
    composition = dict(zip(ions, values))
    return tuple(round(composition.get(ion, 0) / total, 6) for ion in allowed)


def composition(row):
    a = fractions(row, "a", ("Cs", "FA", "MA"), (1,))
    b = fractions(row, "b", ("Pb",), (1,))
    c = fractions(row, "c", ("Br", "I"), (1, 3))
    if a and b and c and clean(row["Perovskite_composition_perovskite_ABC3_structure"]) == "True":
        return a + c
    return None


class SourceGroups:
    def __init__(self):
        self.parents = {}
        self.clusters = {}

    def root(self, doi):
        parent = self.parents.setdefault(doi, doi)
        while parent != self.parents[parent]:
            parent = self.parents[parent]
        self.parents[doi] = parent
        return parent

    def add(self, doi, cluster):
        other = self.clusters.setdefault(cluster, doi)
        first, second = sorted([self.root(other), self.root(doi)])
        self.parents[second] = first


def p1_evidence(row, record):
    sample = clean(row["Ref_internal_sample_id"])
    jacobsson = record["series"] == "2628f419f723148bd6ff"
    if jacobsson:
        label = "composition grid; archive TJJ identifiers"
        disposition = "PCE-to-device and batch comparability pending"
    else:
        label = sample.split("_", 1)[0] if "_" in sample else sample
        disposition = "one annealing protocol required; separate table and champion selections"
    return dict(line=record["line"], ref_id=record["ref_id"], doi=record["doi"], sample=sample,
                series=label, composition=clean(row[CONTROLS[0]]),
                anneal_C=clean(row[CONTROLS[5]]), anneal_min=clean(row[CONTROLS[6]]),
                stack=" / ".join(clean(row[key]) for key in BACKGROUND[:5]),
                light_spectrum=clean(row[PROTOCOL[0]]), light_mW_cm2=number(row[PROTOCOL[1]]),
                scan=clean(row[PROTOCOL[2]]), atmosphere=clean(row[PROTOCOL[3]]),
                temperature_C=clean(row[PROTOCOL[4]]), pce=record["pce"],
                measured_cells=record["count"], disposition=disposition)


def select(row, rec):
    if rec["exclusion"]:
        return rec["exclusion"], None
    stack = tuple(clean(row[key]) for key in BACKGROUND)
    system = next((key for key, match in SYSTEMS.items() if stack[:5] == match), None)
    if not system or stack[5:8] != ("False", "False", "False"):
        return "outside_stack_or_process", None
    if "spin-coating" not in stack[8].casefold():
        return "outside_stack_or_process", None
    protocol = tuple(clean(row[key]).casefold() for key in PROTOCOL)
    if rec["unit"] != "single" or protocol[0] != "am 1.5" or number(protocol[1]) != 100 or protocol[2] != "reversed":
        return "different_JV_protocol_or_unit", None
    if clean(row["Perovskite_composition_assumption"]).casefold() not in ("", "false", "no"):
        return "unconfirmed_nominal_composition", None
    x = composition(row)
    if x is None:
        return "outside_Pb_Cs_FA_MA_Br_I_or_invalid_stoichiometry", None
    try:
        date.fromisoformat(rec["date"])
    except ValueError:
        return "invalid_publication_date", None
    scan_details = ("JV_scan_speed", "JV_scan_voltage_step", "JV_scan_integration_time",
                    "JV_scan_delay_time", "JV_preconditioning_time", "Cell_area_measured")
    return "", dict(rec, system=system, process=stack[8], x=x,
                    atmosphere=protocol[3], temperature=protocol[4],
                    jv=tuple(clean(row[k]) for k in scan_details),
                    sample=clean(row["Ref_internal_sample_id"]))


def build_pv(source, folder, seed, *, export=True):
    from .phase_two import write_json

    with source.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != EXPECTED:
            raise ValueError("Expected pinned Zenodo archive")
    sources = SourceGroups()
    selected, p1, exclusions = [], [], []
    with source.open(encoding="utf-8-sig", newline="") as file:
        for line, row in enumerate(csv.DictReader(file), 2):
            record = screen(row, line)
            if not record["exclusion"]:
                sources.add(record["doi"], record["near_cluster"])
            if record["series"] in P1 and not record["exclusion"]:
                p1.append(p1_evidence(row, record))
            reason, entry = select(row, record)
            if reason:
                exclusions.append(dict(line=line, ref_id=record["ref_id"], reason=reason))
                continue
            # Canonical composition fractions add links between alternate source encodings.
            sources.add(record["doi"], (entry["system"], entry["x"]))
            selected.append(entry)

    units = defaultdict(list)
    for row in selected:
        units[(row["system"], sources.root(row["doi"]), row["process"])].append(row)
    grouped = defaultdict(list)
    every_source = defaultdict(set)
    for (system, root, process), records in units.items():
        every_source[root].update(r["doi"] for r in records)
        for row in records:
            # Keep unverified runs distinct if atmosphere or temperature are absent.
            repeat_key = "" if row["atmosphere"] and row["temperature"] else (row["sample"] or row["line"])
            signature = (row["doi"], row["design"], row["series"], row["jv"], row["x"], repeat_key)
            grouped[(system, root, process, signature)].append(row)
    pools = defaultdict(list)
    for (system, root, process, _), records in grouped.items():
        pools[(system, root, process)].append(records)

    tasks, audit_pools, labels, provenance = [], [], [], []
    for (system, root, process), pool in sorted(pools.items()):
        dois = {records[0]["doi"] for records in pool}
        if len(pool) < MIN_POOL or len(dois) < MIN_SOURCES:
            for records in pool:
                for row in records:
                    exclusions.append(dict(line=row["line"], ref_id=row["ref_id"],
                                           reason="insufficient_group_size_or_sources"))
            continue
        unit = hashlib.sha256(root.encode()).hexdigest()[:12]
        rng = np.random.default_rng([seed, *unit.encode(), *system.encode()])
        order = rng.permutation(len(pool))
        chosen = order[:MAX_POOL]
        for index in order[MAX_POOL:]:
            for row in pool[index]:
                exclusions.append(dict(line=row["line"], ref_id=row["ref_id"], reason="label_blind_pool_cap"))
        pool = [pool[index] for index in chosen]
        x = np.asarray([records[0]["x"] for records in pool])
        # A pool with no feature variation cannot support a composition retrieval task.
        if len(np.unique(x, axis=0)) < 3:
            for records in pool:
                for row in records:
                    exclusions.append(dict(line=row["line"], ref_id=row["ref_id"], reason="insufficient_feature_levels"))
            continue
        y = np.array([statistics.median([r["pce"] for r in records]) for records in pool])
        initial = tuple(map(int, rng.choice(len(pool), 5, replace=False)))
        task_name = f"p2-{system}-{unit}-{hashlib.sha256(process.encode()).hexdigest()[:4]}"
        # Deterministic assignment on complete components, shared even across device systems.
        split = "validation" if int(unit, 16) % 5 == 0 else "dev"
        task = Task(task_name, "P2", unit, VERSION, FEATURES, x, y, y, initial,
                    min(20, (len(pool) - 5) // 2), np.empty((0, len(FEATURES))), np.empty(0), split=split)
        tasks.append(task)
        audit_pools.append(dict(task=task_name, split=split, process=process,
                                n=len(pool), available_before_cap=len(order),
                                distinct_features=len(np.unique(x, axis=0)),
                                doi=len({r["doi"] for records in pool for r in records}),
                                missing_atmosphere=sum(not r["atmosphere"] for records in pool for r in records),
                                missing_temperature=sum(not r["temperature"] for records in pool for r in records)))
        for index, records in enumerate(pool):
            values = [r["pce"] for r in records]
            labels.append(dict(task=task_name, candidate=index, pce=float(y[index]), n=len(records),
                               pce_range=max(values) - min(values)))
            for row in records:
                provenance.append(dict(task=task_name, candidate=index, group=unit, split=split,
                                       **{field: row[field] for field in ("line", "ref_id", "doi", "date",
                                          "design", "near_cluster", "series", "sample", "atmosphere", "temperature")}))

    if export:
        private = folder / "private"
        private.mkdir(parents=True, exist_ok=True)
        write(private / "p1_evidence.csv", p1)
        if provenance:
            write(private / "pv_provenance.csv", provenance)
            write(private / "pv_labels.csv", labels)
        write(private / "pv_exclusions.csv", exclusions)
        if len({r["line"] for r in exclusions + provenance}) != len(exclusions) + len(provenance):
            raise ValueError("A source row was assigned more than once")
        write_json(folder / "pv_audit.json", dict(csv_sha256=EXPECTED, version=VERSION,
                   p1_rows=len(p1), p1_confirmed=0, pools=audit_pools, included_rows=len(provenance),
                   excluded=dict(Counter(r["reason"] for r in exclusions)),
                   connected_components=len(every_source)))
    return tasks
