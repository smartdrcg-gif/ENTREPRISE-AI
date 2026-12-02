<script setup>
// Une série avec son intervalle : courbe, bande, survol et tableau des valeurs.
import { computed, ref } from "vue";

import { day, number, ticks } from "../format.js";

const props = defineProps({
  points: { type: Array, required: true }, // [{ date, value, low, high }]
  title: { type: String, required: true },
  unit: { type: String, required: true },
  fromZero: { type: Boolean, default: true },
});

const W = 800;
const H = 260;
const LEFT = 70;
const RIGHT = 12;
const TOP = 10;
const BOTTOM = 28;

const scale = computed(() => {
  const lows = props.points.map((p) => p.low ?? p.value);
  const highs = props.points.map((p) => p.high ?? p.value);
  const values = ticks(props.fromZero ? 0 : Math.min(...lows), Math.max(...highs));
  return { values, min: values[0], max: values[values.length - 1] };
});
const x = (i) => LEFT + (i / Math.max(1, props.points.length - 1)) * (W - LEFT - RIGHT);
const y = (v) =>
  H - BOTTOM - ((v - scale.value.min) / (scale.value.max - scale.value.min)) * (H - TOP - BOTTOM);

const line = computed(() => props.points.map((p, i) => `${x(i)},${y(p.value)}`).join(" "));
const band = computed(() => {
  if (props.points.some((p) => p.low === undefined)) return "";
  const top = props.points.map((p, i) => `${x(i)},${y(p.high)}`);
  const bottom = props.points.map((p, i) => `${x(i)},${y(p.low)}`).reverse();
  return [...top, ...bottom].join(" ");
});
const labels = computed(() => {
  const last = props.points.length - 1;
  return [...new Set([0, Math.round(last / 2), last])];
});

const hover = ref(null);
function move(event) {
  const box = event.currentTarget.getBoundingClientRect();
  const position = ((event.clientX - box.left) / box.width) * W;
  const index = Math.round(((position - LEFT) / (W - LEFT - RIGHT)) * (props.points.length - 1));
  hover.value = Math.max(0, Math.min(props.points.length - 1, index));
}
const shown = computed(() => (hover.value === null ? null : props.points[hover.value]));
const describe = (p) =>
  `${day(p.date)} : ${number(p.value)} ${props.unit}` +
  (p.low === undefined ? "" : ` (entre ${number(p.low)} et ${number(p.high)})`);
</script>

<template>
  <figure class="card">
    <figcaption class="mb-2">
      <strong>{{ title }}</strong>
      <span class="muted"> — {{ unit }}<template v-if="band"> ; bande : intervalle</template></span>
    </figcaption>
    <svg
      :viewBox="`0 0 ${W} ${H}`"
      class="w-full touch-pan-y"
      role="img"
      :aria-label="title"
      @pointermove="move"
      @pointerleave="hover = null"
    >
      <g v-for="v in scale.values" :key="v">
        <line :x1="LEFT" :x2="W - RIGHT" :y1="y(v)" :y2="y(v)" stroke="var(--line)" />
        <text :x="LEFT - 8" :y="y(v) + 4" text-anchor="end" font-size="12" fill="var(--muted)">
          {{ number(v) }}
        </text>
      </g>
      <text
        v-for="i in labels"
        :key="i"
        :x="x(i)"
        :y="H - 8"
        :text-anchor="i === 0 ? 'start' : i === points.length - 1 ? 'end' : 'middle'"
        font-size="12"
        fill="var(--muted)"
      >
        {{ day(points[i].date) }}
      </text>
      <polygon v-if="band" :points="band" fill="var(--band)" />
      <polyline :points="line" fill="none" stroke="var(--series)" stroke-width="2" />
      <circle
        v-for="(p, i) in points.length <= 10 ? points : []"
        :key="p.date"
        :cx="x(i)"
        :cy="y(p.value)"
        r="4"
        fill="var(--series)"
      />
      <template v-if="shown">
        <line :x1="x(hover)" :x2="x(hover)" :y1="TOP" :y2="H - BOTTOM" stroke="var(--muted)" />
        <circle :cx="x(hover)" :cy="y(shown.value)" r="5" fill="var(--series)" />
      </template>
    </svg>
    <p class="muted text-sm" aria-live="polite">
      {{ shown ? describe(shown) : "Survoler la courbe pour lire une valeur." }}
    </p>
    <details class="mt-1 text-sm">
      <summary class="cursor-pointer">Voir les valeurs</summary>
      <ul class="max-h-48 overflow-auto">
        <li v-for="p in points" :key="p.date">{{ describe(p) }}</li>
      </ul>
    </details>
  </figure>
</template>
