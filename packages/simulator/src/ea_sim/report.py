"""Rapport de contrôle visuel : une page HTML autonome, sans dépendance externe."""

import json
from html import escape
from pathlib import Path

import pandas as pd
from ea_canonical.zones import DataLake

_PAGE = """<!doctype html>
<html lang="fr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Contrôle de simulation</title>
<style>
:root { color-scheme: light; --surface:#fcfcfb; --ink:#0b0b0b; --muted:#52514e;
  --grid:#e4e3df; --s1:#2a78d6; --s2:#eb6834; --band:rgba(82,81,78,.16); }
@media (prefers-color-scheme: dark) { :root { color-scheme: dark; --surface:#1a1a19;
  --ink:#ffffff; --muted:#c3c2b7; --grid:#383835; --s1:#3987e5; --s2:#d95926;
  --band:rgba(195,194,183,.20); } }
body { font-family: system-ui, sans-serif; background:var(--surface); color:var(--ink);
  max-width: 1000px; margin: 0 auto; padding: 24px 16px; }
p, .legend, td, th { color: var(--muted); font-size: 14px; }
h2 { font-size: 16px; margin: 32px 0 4px; }
svg { width:100%; height:auto; display:block; touch-action: pan-y; }
svg text { fill: var(--muted); font-size: 11px; }
.legend span { margin-right: 16px; }
.legend i { display:inline-block; width:14px; height:3px; vertical-align:middle;
  margin-right:6px; }
.tip { font-size: 13px; min-height: 1.5em; color: var(--ink); }
.scroll { overflow-x:auto; }
table { border-collapse: collapse; width: 100%; }
td, th { border-bottom:1px solid var(--grid); padding:4px 8px; text-align:left; }
td.n, th.n { text-align:right; font-variant-numeric: tabular-nums; }
</style></head><body>
<h1>Contrôle de simulation — __TITLE__</h1>
<p><strong>Données synthétiques</strong> (graine __SEED__). Elles ne décrivent aucune
entreprise réelle. Les bandes grisées signalent les anomalies injectées.</p>
__CHARTS__
<h2>Anomalies injectées</h2><div class="scroll">__ANOMALIES__</div>
<h2>Valeurs mensuelles</h2><div class="scroll">__MONTHLY__</div>
<script>
const charts = __DATA__;
const fmt = v => v.toLocaleString("fr-FR", {maximumFractionDigits: 1});
charts.forEach((c, i) => {
  const svg = document.getElementById("c" + i), tip = document.getElementById("t" + i);
  const cross = svg.querySelector(".cross");
  svg.addEventListener("pointermove", e => {
    const box = svg.getBoundingClientRect();
    const x = (e.clientX - box.left) / box.width * 960;
    const n = c.dates.length;
    const k = Math.max(0, Math.min(n - 1, Math.round((x - 70) / 880 * (n - 1))));
    const px = 70 + k / Math.max(1, n - 1) * 880;
    cross.setAttribute("x1", px); cross.setAttribute("x2", px);
    cross.style.display = "";
    tip.textContent = "Semaine du " + c.dates[k] + " — "
      + c.series.map(s => s.name + " : " + fmt(s.values[k])).join(" · ");
  });
  svg.addEventListener("pointerleave", () => { cross.style.display = "none";
    tip.textContent = ""; });
});
</script></body></html>
"""


def _read(path: Path) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    for column in ("date", "start_date", "end_date"):
        if column in frame:
            frame[column] = pd.to_datetime(frame[column])
    return frame


def _weekly(series: pd.Series, how: str) -> pd.Series:
    """Agrégation par semaine commençant le lundi, semaines incomplètes exclues."""
    grouped = series.resample("W-MON", label="left", closed="left")
    result = grouped.sum() if how == "sum" else grouped.last()
    return result[grouped.count() == 7]


def _chart(index: int, title: str, series: list[tuple[str, pd.Series]], bands: pd.DataFrame) -> str:
    dates = series[0][1].index
    top = max(float(s.max()) for _, s in series)
    bottom = min(0.0, min(float(s.min()) for _, s in series))
    span = (top - bottom) or 1.0
    n = max(1, len(dates) - 1)

    def x(day: pd.Timestamp) -> float:
        total = (dates[-1] - dates[0]).days or 1
        return 70 + min(1.0, max(0.0, (day - dates[0]).days / total)) * 880

    def y(value: float) -> float:
        return 200 - (value - bottom) / span * 185

    parts = [f'<svg id="c{index}" viewBox="0 0 960 225" role="img" aria-label="{title}">']
    for row in bands.itertuples():
        left = x(row.start_date)
        width = max(3.0, x(row.end_date) - left)
        label = escape(f"{row.anomaly_id} {row.type} ({row.entity_id})")
        parts.append(
            f'<rect x="{left:.1f}" y="15" width="{width:.1f}" height="185" '
            f'fill="var(--band)"><title>{label}</title></rect>'
        )
    for step in range(5):
        value = bottom + span * step / 4
        text = f"{value:,.0f}".replace(",", " ")
        parts.append(
            f'<line x1="70" x2="950" y1="{y(value):.1f}" y2="{y(value):.1f}" '
            f'stroke="var(--grid)"/><text x="62" y="{y(value) + 4:.1f}" '
            f'text-anchor="end">{text}</text>'
        )
    for k, day in enumerate(dates):
        if k == 0 or day.month in (1, 7) and day.day <= 7:
            parts.append(f'<text x="{70 + k / n * 880:.1f}" y="218">{day:%m/%Y}</text>')
    for number, (_, values) in enumerate(series, start=1):
        points = " ".join(f"{70 + k / n * 880:.1f},{y(float(v)):.1f}" for k, v in enumerate(values))
        parts.append(
            f'<polyline points="{points}" fill="none" stroke="var(--s{number})" '
            'stroke-width="2" stroke-linejoin="round"/>'
        )
    parts.append(
        '<line class="cross" y1="15" y2="200" stroke="var(--muted)" style="display:none"/></svg>'
    )
    legend = ""
    if len(series) > 1:
        legend = "".join(
            f'<span><i style="background:var(--s{number})"></i>{name}</span>'
            for number, (name, _) in enumerate(series, start=1)
        )
        legend = f'<div class="legend">{legend}</div>'
    return f'<h2>{title}</h2>{legend}{"".join(parts)}<div class="tip" id="t{index}"></div>'


def _table(frame: pd.DataFrame, numeric: set[str]) -> str:
    def cell(tag: str, column: str, value: object) -> str:
        css = ' class="n"' if column in numeric else ""
        return f"<{tag}{css}>{escape(str(value))}</{tag}>"

    head = "".join(cell("th", c, c) for c in frame.columns)
    rows = "".join(
        "<tr>"
        + "".join(cell("td", c, v) for c, v in zip(frame.columns, row, strict=True))
        + "</tr>"
        for row in frame.itertuples(index=False)
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>"


def write_report(data_dir: str | Path, out_file: str | Path) -> Path:
    folder = Path(data_dir)
    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    lake = DataLake(folder.parent, folder.name)
    anomalies = _read(folder / "ground_truth" / "ground_truth_anomalies.parquet")
    lines = lake.read_canonical("sales_line", ["date", "quantity", "amount_usd"])
    workload = (
        lake.read_canonical("workload_day")
        .groupby("date")[["hours_needed", "capacity_hours", "new_hours", "overtime_hours"]]
        .sum()
    )
    cash = lake.read_canonical("cash_position").groupby("date")["amount_usd"].sum()
    fx = lake.read_canonical("fx_rate").set_index("date")["rate"]
    units = lines.groupby("date")["quantity"].sum().reindex(fx.index, fill_value=0)
    revenue = lines.groupby("date")["amount_usd"].sum().reindex(fx.index, fill_value=0)

    def of(*types: str) -> pd.DataFrame:
        return anomalies[anomalies["type"].isin(types)]

    definitions = [
        (
            "Ventes (unités par semaine)",
            [("Unités", _weekly(units, "sum"))],
            of("machine_or_system_outage"),
        ),
        (
            "Charge nouvelle et capacité (heures par semaine)",
            [
                ("Charge nouvelle", _weekly(workload["new_hours"], "sum")),
                ("Capacité", _weekly(workload["capacity_hours"], "sum")),
            ],
            of("machine_or_system_outage", "abnormal_absenteeism"),
        ),
        (
            "Heures supplémentaires (par semaine)",
            [("Heures", _weekly(workload["overtime_hours"], "sum"))],
            of("machine_or_system_outage", "abnormal_absenteeism"),
        ),
        (
            "Trésorerie consolidée (USD, fin de semaine)",
            [("USD", _weekly(cash, "last"))],
            of("expense_fraud"),
        ),
        ("Taux de change (CDF pour 1 USD)", [("CDF", _weekly(fx, "last"))], anomalies.iloc[:0]),
    ]
    charts = "".join(_chart(i, *definition) for i, definition in enumerate(definitions))
    data = [
        {
            "dates": [f"{d:%d/%m/%Y}" for d in series[0][1].index],
            "series": [{"name": n, "values": [float(v) for v in s]} for n, s in series],
        }
        for _, series, _ in definitions
    ]

    listing = anomalies.drop(columns="tenant_id").sort_values("start_date")
    for column in ("start_date", "end_date"):
        listing[column] = listing[column].dt.strftime("%d/%m/%Y")
    listing["magnitude"] = listing["magnitude"].round(3)

    monthly = pd.DataFrame(
        {
            "unités": units.resample("MS").sum(),
            "ventes USD": revenue.resample("MS").sum().round(0),
            "heures sup": workload["overtime_hours"].resample("MS").sum().round(0),
            "trésorerie USD": cash.resample("MS").last().round(0),
            "taux CDF": fx.resample("MS").last().round(0),
        }
    )
    monthly.insert(0, "mois", monthly.index.strftime("%m/%Y"))

    page = (
        _PAGE.replace("__TITLE__", escape(metadata["config"]["company_name"]))
        .replace("__SEED__", str(metadata["seed"]))
        .replace("__CHARTS__", charts)
        .replace("__ANOMALIES__", _table(listing, {"magnitude"}))
        .replace("__MONTHLY__", _table(monthly, set(monthly.columns) - {"mois"}))
        .replace("__DATA__", json.dumps(data).replace("<", "\\u003c"))
    )
    out = Path(out_file)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8", newline="\n")
    return out
