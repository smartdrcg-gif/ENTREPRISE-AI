<script setup>
import { computed, reactive } from "vue";

import LineChart from "../components/LineChart.vue";
import Status from "../components/Status.vue";
import { day, number } from "../format.js";
import { useTool } from "../useTool.js";

const props = defineProps({ context: { type: Object, required: true } });
const can = (tool) => props.context.tools.includes(tool);

const filters = reactive({ days: 28, site_id: "" });
const sales = useTool("forecast_sales");
const cash = useTool("forecast_cashflow");
const workload = useTool("forecast_workload");

function refresh() {
  if (can("forecast_sales")) sales.run({ days: filters.days, site_id: filters.site_id });
}
refresh();
if (can("forecast_cashflow")) cash.run({ horizon_days: 90 });
if (can("forecast_workload")) workload.run({ days: 28 });

const salesPoints = computed(() =>
  (sales.state.data?.daily ?? []).map((d) => ({
    date: d.date,
    value: d.units,
    low: d.low,
    high: d.high,
  })),
);
const cashPoints = computed(() => {
  const data = cash.state.data;
  if (!data) return [];
  const now = data.current_cash_usd;
  return [
    { date: data.as_of, value: now, low: now, high: now },
    ...data.positions.map((p) => ({
      date: p.date,
      value: p.cash_usd,
      low: p.low_usd,
      high: p.high_usd,
    })),
  ];
});
</script>

<template>
  <section class="space-y-4">
    <h2 class="text-xl font-semibold">Prévisions</h2>
    <p class="muted text-sm">Après le dernier jour connu : {{ day(context.last_day) }}.</p>

    <template v-if="can('forecast_sales')">
      <form class="flex flex-wrap items-end gap-3" @submit.prevent="refresh">
        <label class="text-sm">
          Horizon
          <select v-model.number="filters.days" class="block">
            <option :value="14">14 jours</option>
            <option :value="28">28 jours</option>
            <option :value="90">90 jours</option>
          </select>
        </label>
        <label class="text-sm">
          Site
          <select v-model="filters.site_id" class="block">
            <option value="">Tous les sites</option>
            <option v-for="site in context.sites" :key="site" :value="site">{{ site }}</option>
          </select>
        </label>
        <button class="primary" :disabled="sales.state.loading">Actualiser</button>
      </form>
      <Status :state="sales.state">
        <template #default="{ data }">
          <p>
            <strong>{{ number(data.total_units) }}</strong> unités prévues. Intervalle visé :
            {{ number(data.interval_coverage_target_pct) }} %.
            <span class="muted">
              Méthode : {{ data.model.method }} (erreur sur le test :
              {{ number(data.model.test_error_wape_pct, 1) }} %).
            </span>
          </p>
          <LineChart :points="salesPoints" title="Ventes prévues par jour" unit="unités" />
        </template>
      </Status>
    </template>

    <Status v-if="can('forecast_cashflow')" :state="cash.state">
      <template #default>
        <LineChart
          :points="cashPoints"
          title="Trésorerie prévue à 30, 60 et 90 jours"
          unit="USD"
          :from-zero="false"
        />
      </template>
    </Status>

    <Status v-if="can('forecast_workload')" :state="workload.state">
      <template #default="{ data }">
        <article class="card overflow-x-auto">
          <h3 class="mb-2 font-semibold">Charge de travail sur {{ data.days }} jours</h3>
          <table>
            <thead>
              <tr>
                <th>Site</th>
                <th>Service</th>
                <th class="num">Heures</th>
                <th class="num">Par jour</th>
                <th>Jour de pointe</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="team in data.teams" :key="team.site_id + team.department_id">
                <td>{{ team.site_id }}</td>
                <td>{{ team.department_id }}</td>
                <td class="num">{{ number(team.total_hours) }}</td>
                <td class="num">{{ number(team.average_daily_hours, 1) }}</td>
                <td>{{ day(team.peak_day) }} ({{ number(team.peak_hours) }} h)</td>
              </tr>
            </tbody>
          </table>
        </article>
      </template>
    </Status>
  </section>
</template>
