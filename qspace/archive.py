"""Read archived aggregate products at their recorded analysis stage."""
import csv

from .temporal import LAGS


def r0_curves(document):
    result = {}
    for key, label in (("dev", "Development"), ("val", "Validation"), ("vital", "VitalDB")):
        item = document["heldout_rw"][key]["60_60"]["models"]["R0"]
        lag = item["curve"]
        result[label] = {"N": int(item["patients"]), "lags": list(LAGS),
                         "observed": [float(lag[str(x)]["observed"]) for x in LAGS],
                         "rw": [float(lag[str(x)]["rw"]) for x in LAGS]}
    return result


def predictive_summary(document):
    horizons = document["vitaldb"]["horizons"]
    names = ("contrast_summary", "ou_nis8_summary", "rw_nis8_summary")
    return {str(h): {name: {k: horizons[str(h)][name][k] for k in ("n","mean","mean_bootstrap_95")}
                     for name in names} for h in (30, 60, 120)}


def reviewed_table(source, columns):
    """Transcribe approved aggregate columns, preserving text/suppression values."""
    with source.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if not columns or len(set(columns)) != len(columns) or not set(columns) <= set(reader.fieldnames or ()):
            raise ValueError("Requested aggregate columns are missing or duplicated")
        return {"columns": columns, "rows": [[row[key] for key in columns] for row in reader]}
