<script setup>
import { reactive } from "vue";

import Status from "../components/Status.vue";
import { number } from "../format.js";
import { useTool } from "../useTool.js";

const props = defineProps({ context: { type: Object, required: true } });

const LABELS = {
  revenue_usd: "Ventes (USD)",
  gross_margin_usd: "Marge brute (USD)",
  cdf_cash_value_usd: "Trésorerie en francs, valeur USD",
  cdf_receivables_value_usd: "Créances en francs, valeur USD",
  cdf_base_salaries_usd: "Salaires de base en francs, valeur USD",
  headcount: "Effectif",
  overtime_hours: "Heures supplémentaires",
  overtime_cost_usd: "Coût des heures supplémentaires (USD)",
  delayed_hour_days: "Travail en attente (heures × jours)",
  final_backlog_hours: "Travail restant à la fin (h)",
  overtime_plus_new_salaries_usd: "Heures sup + nouveaux salaires (USD)",
};

const form = reactive({
  type: "fx_shock",
  horizon_days: 30,
  change_pct: 15,
  customer_id: "",
  site_id: props.context.sites[0] ?? "",
  department_id: props.context.departments[0] ?? "",
  count: 1,
});
const scenario = useTool("simulate_scenario");

function run() {
  const args = { type: form.type, horizon_days: form.horizon_days };
  if (form.type === "fx_shock") args.change_pct = form.change_pct;
  if (form.type === "customer_loss") args.customer_id = form.customer_id.trim();
  if (form.type === "hire") {
    Object.assign(args, {
      site_id: form.site_id,
      department_id: form.department_id,
      count: form.count,
    });
  }
  scenario.run(args);
}
</script>

<template>
  <section class="space-y-4">
    <h2 class="text-xl font-semibold">Scénarios « et si »</h2>
    <form class="flex flex-wrap items-end gap-3" @submit.prevent="run">
      <label class="text-sm">
        Scénario
        <select v-model="form.type" class="block" @change="scenario.state.data = null">
          <option value="fx_shock">Variation du taux de change</option>
          <option value="customer_loss">Perte d'un client</option>
          <option value="hire">Recrutement</option>
        </select>
      </label>
      <label class="text-sm">
        Jours
        <input
          v-model.number="form.horizon_days"
          type="number"
          min="7"
          max="90"
          required
          class="block w-24"
        />
      </label>
      <label v-if="form.type === 'fx_shock'" class="text-sm">
        Francs pour un dollar (%)
        <input
          v-model.number="form.change_pct"
          type="number"
          min="-50"
          max="100"
          required
          class="block w-32"
        />
      </label>
      <label v-if="form.type === 'customer_loss'" class="text-sm">
        Identifiant du client
        <input v-model="form.customer_id" required placeholder="CUS-0001" class="block" />
      </label>
      <template v-if="form.type === 'hire'">
        <label class="text-sm">
          Site
          <select v-model="form.site_id" class="block">
            <option v-for="s in context.sites" :key="s" :value="s">{{ s }}</option>
          </select>
        </label>
        <label class="text-sm">
          Service
          <select v-model="form.department_id" class="block">
            <option v-for="d in context.departments" :key="d" :value="d">{{ d }}</option>
          </select>
        </label>
        <label class="text-sm">
          Personnes
          <input v-model.number="form.count" type="number" min="1" max="20" class="block w-24" />
        </label>
      </template>
      <button class="primary" :disabled="scenario.state.loading">Simuler</button>
    </form>
    <Status :state="scenario.state">
      <template #default="{ data }">
        <p class="notice">{{ data.note }}</p>
        <article class="card overflow-x-auto">
          <table>
            <thead>
              <tr>
                <th>Indicateur</th>
                <th class="num">Sans changement</th>
                <th class="num">Scénario</th>
                <th class="num">Écart</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="(value, key) in data.baseline" :key="key">
                <td>{{ LABELS[key] ?? key }}</td>
                <td class="num">{{ number(value) }}</td>
                <td class="num">{{ number(data.scenario[key]) }}</td>
                <td class="num">{{ number(data.difference[key]) }}</td>
              </tr>
            </tbody>
          </table>
          <p v-if="data.cash_effect_usd !== undefined" class="mt-2">
            Effet sur la trésorerie : {{ number(data.cash_effect_usd) }} USD.
          </p>
        </article>
        <article class="card">
          <h3 class="font-semibold">Hypothèses</h3>
          <ul class="list-disc pl-5 text-sm">
            <li v-for="text in data.assumptions" :key="text">{{ text }}</li>
          </ul>
        </article>
      </template>
    </Status>
  </section>
</template>
