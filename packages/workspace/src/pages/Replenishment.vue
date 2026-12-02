<script setup>
import { reactive } from "vue";

import Status from "../components/Status.vue";
import { day, number, sentence } from "../format.js";
import { useTool } from "../useTool.js";

defineProps({ context: { type: Object, required: true } });

const filters = reactive({ site_id: "", budget_usd: "" });
const orders = useTool("optimize_replenishment");
const refresh = () =>
  orders.run({ site_id: filters.site_id, budget_usd: filters.budget_usd, limit: 50 });
refresh();
</script>

<template>
  <section class="space-y-4">
    <h2 class="text-xl font-semibold">Réapprovisionnement</h2>
    <form class="flex flex-wrap items-end gap-3" @submit.prevent="refresh">
      <label class="text-sm">
        Site
        <select v-model="filters.site_id" class="block">
          <option value="">Tous les sites</option>
          <option v-for="site in context.sites" :key="site" :value="site">{{ site }}</option>
        </select>
      </label>
      <label class="text-sm">
        Budget en USD (tous sites)
        <input v-model.number="filters.budget_usd" type="number" min="0" class="block" />
      </label>
      <button class="primary" :disabled="orders.state.loading">Calculer</button>
    </form>
    <Status :state="orders.state">
      <template #default="{ data }">
        <p class="notice">{{ sentence(data.status) }}. {{ data.note }}</p>
        <p>
          <strong>{{ data.lines_to_order }}</strong> ligne(s) à commander pour
          <strong>{{ number(data.total_cost_usd) }} USD</strong>.
          <template v-if="data.units_not_funded">
            {{ number(data.units_not_funded) }} unité(s) non financée(s).
          </template>
        </p>
        <article v-if="data.most_urgent.length" class="card overflow-x-auto">
          <table>
            <thead>
              <tr>
                <th>Site</th>
                <th>Produit</th>
                <th>Fournisseur</th>
                <th class="num">Quantité</th>
                <th class="num">Coût USD</th>
                <th class="num">Stock</th>
                <th class="num">En commande</th>
                <th class="num">Jours de stock</th>
                <th>Arrivée prévue</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="line in data.most_urgent" :key="line.site_id + line.product_id">
                <td>{{ line.site_id }}</td>
                <td>{{ line.product_id }}</td>
                <td>{{ line.supplier_id }}</td>
                <td class="num">{{ number(line.quantity) }}</td>
                <td class="num">{{ number(line.cost_usd, 2) }}</td>
                <td class="num">{{ number(line.on_hand) }}</td>
                <td class="num">{{ number(line.on_order) }}</td>
                <td class="num">{{ line.days_of_stock }}</td>
                <td>{{ day(line.expected_arrival) }}</td>
              </tr>
            </tbody>
          </table>
        </article>
      </template>
    </Status>
  </section>
</template>
