"""Read-only, conservative PV screening. No confirmed batch membership is inferred."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

EXPECTED = "e722ded60e6162a47b00746c6215498dcf0ce9dd004703fd01ab560dfc213ba2"
BACKGROUND = ["Cell_architecture", "Substrate_stack_sequence", "ETL_stack_sequence",
              "HTL_stack_sequence", "Backcontact_stack_sequence", "Cell_flexible",
              "Cell_semitransparent", "Module", "Perovskite_deposition_procedure"]
CONTROLS = ["Perovskite_composition_long_form", "Perovskite_additives_compounds",
            "Perovskite_additives_concentrations", "Perovskite_deposition_solvents",
            "Perovskite_deposition_solvents_mixing_ratios",
            "Perovskite_deposition_thermal_annealing_temperature",
            "Perovskite_deposition_thermal_annealing_time",
            "Perovskite_deposition_quenching_media"]
PROTOCOL = ["JV_light_spectra", "JV_light_intensity", "JV_default_PCE_scan_direction",
            "JV_test_atmosphere", "JV_test_temperature"]
ALLOWED = set(BACKGROUND + CONTROLS)
MISSING = {"": "blank", "unknown": "unknown", "nan": "unknown",
           "not reported": "unreported", "not measured": "unmeasured",
           "not applicable": "inapplicable", "n/a": "ambiguous"}
UNITS = {"JV_default_PCE": "%", "JV_default_Voc": "V", "JV_default_Jsc": "mA/cm²",
         "Stability_PCE_T80": "h", "JV_light_intensity": "mW/cm²",
         "JV_average_over_n_number_of_cells": "count",
         "Perovskite_deposition_thermal_annealing_temperature": "°C",
         "Perovskite_deposition_thermal_annealing_time": "min",
         "Perovskite_band_gap": "eV", "Perovskite_pl_max": "nm",
         "Substrate_thickness": "mm", "Substrate_surface_roughness_rms": "nm",
         "Cell_flexible_min_bending_radius": "cm", "Cell_semitransparent_AVT": "%",
         "Perovskite_deposition_quenching_media_volume": "µL",
         "JV_storage_age_of_cell": "days", "JV_scan_speed": "mV/s",
         "JV_scan_voltage_step": "mV", "JV_preconditioning_time": "s",
         "JV_preconditioning_potential": "V", "JV_scan_integration_time": "ms",
         "JV_scan_delay_time": "ms", "EQE_light_bias": "mW/cm²",
         "Stabilised_performance_measurement_time": "min",
         "Outdoor_time_total_exposure": "days", "Outdoor_power_generated": "kWh/year/m²",
         "Outdoor_temperature_tmodule": "°C", "Stability_lifetime_energy_yield": "kWh/m²"}
# Field patterns reviewed against the project's extraction protocol 5.4, Master!A1:A395.
# Retain the archive's own strings, including multi-step values and explicit units.
UNIT_RULES = [
    (r"_(Voc|Vmp|potential_bias_range)$", "V"),
    (r"_(Jsc|Jmp)$", "mA/cm²"),
    (r"_FF$", "fraction"),
    (r"_(PCE|PCE_initial_value|relative_humidity|relative_humidity_average_value|oxygen_concentration)$", "%"),
    (r"_PCE_(end_of_experiment|after_1000_h)$", "% of initial PCE"),
    (r"_PCE_T(s|e|se)?(80|95)$|_time_between_jv$|_time_total_exposure$", "h"),
    (r"_area(_total|_effective|_measured)?$", "cm²"),
    (r"_thickness(_list)?$", "nm"),
    (r"_temperature$|_temperature_range$", "°C"),
    (r"_light_intensity$", "mW/cm²"),
    (r"_annealing_time$", "min"),
    (r"_time_until_next_deposition_step$|_solutions_age$", "h"),
    (r"_solutions_volumes$", "mL"),
    (r"_concentrations$|_pressure_(total|partial)$", "varies by entry"),
    (r"_mixing_ratios$|_coefficients$", "ratio"),
    (r"_number_of_|_average_over_n_", "count"),
    (r"_(series|shunt)_resistance$", "Ω·cm²"),
    (r"_passive_resistance$", "Ω"),
    (r"_installation_(tilt|cardinal_direction)$|_flexible_cell_bending_radius$", "degrees"),
    (r"^Ref_", "metadata"),
]


def unit_for(name, numeric):
    if name in UNITS:
        return UNITS[name]
    for pattern, unit in UNIT_RULES:
        if re.search(pattern, name):
            return unit
    return "unverified" if numeric else "text or unspecified"
CATEGORIES = {"Ref": "reference", "Cell": "cell", "Module": "module",
              "Substrate": "substrate", "ETL": "electron transport layer",
              "HTL": "hole transport layer", "Backcontact": "back electrode",
              "JV": "current-voltage measurement", "EQE": "external quantum efficiency",
              "Stabilised": "stabilised performance", "Stability": "stability test",
              "Outdoor": "outdoor test", "Add": "additional layer",
              "Encapsulation": "encapsulation", "Perovskite": "absorber"}


def number(raw):
    try:
        value = float(raw)
        return value if math.isfinite(value) else None
    except ValueError:
        return None


def clean(raw):
    text = " ".join(raw.split())
    if text.casefold() in MISSING or re.fullmatch(r"(?i)(?:nan|unknown)(?:[ ;|]+(?:nan|unknown))*", text):
        return ""
    return re.sub(r"\s*([|;])\s*", r"\1", text)


def key(parts):
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:20]


def write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def field(name, counts):
    head, _, suffix = name.partition("_")
    if name in ALLOWED:
        timing, risk = "planned_design", "review_assumptions"
    elif head == "Ref":
        timing, risk = "provenance", "source_identity"
    elif head in {"JV", "Stability", "Outdoor", "EQE", "Stabilised"}:
        timing, risk = "post_measurement", "label_or_proxy"
    else:
        timing, risk = "unverified", "exclude_until_reviewed"
    miss = Counter()
    values = []
    for raw, n in counts.items():
        if not clean(raw):
            miss[MISSING.get(raw.strip().casefold(), "compound_unknown")] += n
        else:
            values.append(raw)
    numeric = sum(counts[v] for v in values if number(v) is not None)
    present = sum(counts.values()) - sum(miss.values())
    dtype = "empty" if not present else "numeric" if numeric == present else "categorical/text"
    return dict(name=name, meaning=CATEGORIES[head] + " / " + suffix.replace("_", " "),
                type=dtype, unit=unit_for(name,numeric),
                missing_rate=round(sum(miss.values()) / sum(counts.values()), 6),
                missing_kinds=json.dumps(miss), distinct=len(values), numeric=numeric,
                zeros=sum(counts[v] for v in values if number(v) == 0),
                timing=timing, risk=risk, candidate_feature=int(name in ALLOWED),
                transform="trim, retain case, normalize separators; keep raw input")


def screen(row, line):
    doi = row["Ref_DOI_number"].strip().lower().removeprefix("https://doi.org/")
    pce = number(row["JV_default_PCE"])
    cells = number(row["JV_average_over_n_number_of_cells"])
    unit = "unknown" if cells is None or cells < 1 else "single" if cells == 1 else "average"
    background = [clean(row[k]) for k in BACKGROUND]
    controls = [clean(row[k]) for k in CONTROLS]
    test = [clean(row[k]).casefold() for k in PROTOCOL]
    reason = ""
    if pce is None or not 0 <= pce <= 100 or row["JV_measured"] != "True":
        reason = "missing_or_invalid_JV"
    elif not re.fullmatch(r"10\.\d{4,9}/\S+", doi):
        reason = "invalid_doi"
    elif not all(background) or not controls[0]:
        reason = "incomplete_background"
    elif not all(test[:3]) or number(test[1]) is None or number(test[1]) <= 0:
        reason = "incomplete_protocol"
    elif unit == "unknown":
        reason = "unknown_averaging"
    elif clean(row["Perovskite_composition_assumption"]).lower() not in ("", "false", "no"):
        reason = "composition_assumption"
    return dict(line=line, ref_id=row["Ref_ID"], doi=doi, date=row["Ref_publication_date"],
                design=key(background + controls), near_cluster=key(background[:5] + controls[:1]),
                series=key([doi, unit] + background + test), architecture=background[0],
                count=row["JV_average_over_n_number_of_cells"], unit=unit, exclusion=reason,
                test_missing="|".join(k for k,v in zip(PROTOCOL, test) if not v),
                pce=pce, controls=controls)


def audit(source, dest):
    with source.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != EXPECTED:
        raise ValueError("Expected the pinned Zenodo CSV. Review changed data before screening.")
    dest.mkdir(exist_ok=True, parents=True)
    private = dest / "private"
    private.mkdir(exist_ok=True)
    with source.open(encoding="utf-8-sig", newline="") as file:
        rows = csv.reader(file)
        names = next(rows)
        counts = [Counter() for _ in names]
        records = []
        for line, values in enumerate(rows, 2):
            if len(values) != len(names):
                raise ValueError(f"CSV width at record {line}")
            for column, value in zip(counts, values):
                column[value] += 1
            records.append(screen(dict(zip(names, values)), line))
    schema = [field(k,c) for k,c in zip(names, counts)]
    write(dest / "schema.csv", schema)
    groups = defaultdict(list)
    reasons = Counter()
    clusters = defaultdict(set)
    for r in records:
        reasons[r["exclusion"] or "screened"] += 1
        if not r["exclusion"]:
            groups[r["series"]].append(r)
            clusters[r["near_cluster"]].add(r["doi"])
    series = []
    for sid, group in groups.items():
        designs = defaultdict(list)
        for r in group:
            designs[r["design"]].append(r["pce"])
        for r in group:
            values = designs[r["design"]]
            r.update(cluster_n=len(values), cluster_median=statistics.median(values),
                     cluster_range=max(values)-min(values))
        changed = [k for j,k in enumerate(CONTROLS)
                   if len({r["controls"][j] for r in group} - {""}) >= 2]
        series.append(dict(series=sid, doi=group[0]["doi"], rows=len(group),
                           unique_designs=len(designs), varied="|".join(changed),
                           test_missing=group[0]["test_missing"], unit=group[0]["unit"],
                           architecture=group[0]["architecture"],
                           status="review" if changed and len(designs) >= 25 else "below_screen"))
    for r in records:
        r.pop("controls")
        for k in ["cluster_n", "cluster_median", "cluster_range"]:
            r.setdefault(k, "")
    write(private / "provenance.csv", records)
    series.sort(key=lambda x: -x["unique_designs"])
    write(private / "series.csv", series)
    eligible = [s for s in series if s["varied"]]
    stats = dict(sha256=digest, rows=len(records), columns=len(names),
                 numeric={f["name"]: f["numeric"] for f in schema
                          if f["name"] in ("JV_default_PCE","Stability_PCE_T80")},
                 doi=len({r["doi"] for r in records if r["doi"]}),
                 units=dict(Counter(r["unit"] for r in records)), flow=dict(reasons),
                 series=len(series), varied=len(eligible),
                 near_cross_doi=sum(len(d)>1 for d in clusters.values()),
                 screened_doi=len({s["doi"] for s in series}),
                 eligible_doi=len({s["doi"] for s in eligible}),
                 design_counts=dict(Counter(s["unique_designs"] for s in series)),
                 duplicate_rows=sum(s["rows"]-s["unique_designs"] for s in series),
                 threshold={})
    for threshold in [5, 10, 15, 20, 25, 30]:
        matched = [s for s in eligible if s["unique_designs"] >= threshold]
        stats["threshold"][threshold] = [len(matched),len({s["doi"] for s in matched})]
    (dest / "audit.json").write_text(json.dumps(stats,indent=2),encoding="utf-8")
    print(json.dumps(stats))
    for item in series[:10]:
        print(item)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("data/raw/Perovskite_database_content_all_data.csv"))
    parser.add_argument("--output", type=Path, default=Path("runs/audit"))
    args = parser.parse_args()
    audit(args.input, args.output)
