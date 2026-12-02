import assert from "node:assert/strict";
import { test } from "node:test";

import { change, day, number, points, sentence, ticks } from "../src/format.js";

const plain = (text) => text.replace(/\s/g, " ");

test("nombres et dates à la française", () => {
  assert.equal(plain(number(1234567.89, 1)), "1 234 567,9");
  assert.equal(number(null), "—");
  assert.equal(number(undefined), "—");
  assert.equal(day("2026-01-30"), "30/01/2026");
  assert.equal(day(""), "—");
});

test("variation avec son sens", () => {
  assert.equal(change(3.25), "▲ 3,3 %");
  assert.equal(change(-2), "▼ 2,0 %");
  assert.equal(change(null), "");
});

test("les graduations couvrent les valeurs", () => {
  for (const [min, max] of [
    [0, 87],
    [454478, 520000],
    [-30, 12],
    [5, 5],
  ]) {
    const values = ticks(min, max);
    assert.ok(values[0] <= min && values.at(-1) >= max, `${min}..${max} : ${values}`);
    assert.ok(values.length >= 2 && values.length <= 8);
  }
});

test("les pourcentages se comparent en points", () => {
  assert.equal(points(24.9, 24.7), "▲ 0,2 pt");
  assert.equal(points(3, 4.5), "▼ 1,5 pt");
  assert.equal(points(3, undefined), "");
  assert.equal(sentence("proposition à valider"), "Proposition à valider");
});
