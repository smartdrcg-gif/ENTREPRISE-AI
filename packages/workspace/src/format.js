// Mise en forme et calculs d'affichage, sans dépendance : testés avec `node --test`.

export function number(value, digits = 0) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "—";
  return new Intl.NumberFormat("fr-FR", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  }).format(value);
}

export function day(iso) {
  if (!iso) return "—";
  const [year, month, date] = iso.slice(0, 10).split("-");
  return `${date}/${month}/${year}`;
}

export function change(percent) {
  if (percent === null || percent === undefined) return "";
  const arrow = percent > 0 ? "▲" : percent < 0 ? "▼" : "=";
  return `${arrow} ${number(Math.abs(percent), 1)} %`;
}

// Écart entre deux pourcentages, en points : 24,7 % puis 24,9 % font +0,2 pt.
export function points(value, previous) {
  if (previous === null || previous === undefined) return "";
  const gap = Math.round((value - previous) * 10) / 10;
  const arrow = gap > 0 ? "▲" : gap < 0 ? "▼" : "=";
  return `${arrow} ${number(Math.abs(gap), 1)} pt`;
}

// Début de phrase en majuscule.
export const sentence = (text) => (text ? text[0].toUpperCase() + text.slice(1) : "");

// Graduations « rondes » couvrant [min, max].
export function ticks(min, max, count = 4) {
  if (min === max) max = min + 1;
  const raw = (max - min) / count;
  const power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].find((m) => m * power >= raw) * power;
  const first = Math.floor(min / step) * step;
  const values = [];
  for (let value = first; value < max + step - 1e-9; value += step) {
    values.push(Number(value.toPrecision(12)));
  }
  return values;
}
