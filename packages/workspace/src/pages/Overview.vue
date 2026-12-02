<script setup>
import Status from "../components/Status.vue";
import { change, day, number, points } from "../format.js";
import { useTool } from "../useTool.js";

const props = defineProps({ context: { type: Object, required: true } });

const LABELS = {
  revenue_usd: ["Ventes", "USD", 0],
  units_sold: ["Unités vendues", "", 0],
  gross_margin_pct: ["Marge brute", "%", 1],
  closing_cash_usd: ["Trésorerie en fin de période", "USD", 0],
  overtime_hours: ["Heures supplémentaires", "h", 0],
  absence_rate_pct: ["Taux d'absence", "%", 1],
};

const kpis = useTool("get_business_kpis");
kpis.run();
const summary = useTool("get_financial_summary");
if (props.context.tools.includes("get_financial_summary")) summary.run();
</script>

<template>
  <section class="space-y-4">
    <h2 class="text-xl font-semibold">Tableau de bord</h2>
    <Status :state="kpis.state">
      <template #default="{ data }">
        <p class="muted text-sm">
          Du {{ day(data.start) }} au {{ day(data.end) }}, comparé à la période précédente.
        </p>
        <div class="grid grid-cols-2 gap-3 lg:grid-cols-3">
          <article v-for="(item, key) in data.indicators" :key="key" class="card">
            <p class="muted text-sm">{{ LABELS[key]?.[0] ?? key }}</p>
            <p class="text-2xl font-semibold">
              {{ number(item.value, LABELS[key]?.[2]) }}
              <span class="muted text-base">{{ LABELS[key]?.[1] }}</span>
            </p>
            <p class="muted text-sm">
              {{
                String(key).endsWith("_pct")
                  ? points(item.value, item.previous)
                  : change(item.change_pct)
              }}
            </p>
          </article>
        </div>
      </template>
    </Status>
    <Status :state="summary.state">
      <template #default="{ data }">
        <div class="grid gap-3 lg:grid-cols-2">
          <article class="card">
            <h3 class="mb-2 font-semibold">Résultat de la période</h3>
            <table>
              <tbody>
                <tr>
                  <th>Produits</th>
                  <td class="num">{{ number(data.income_usd) }} USD</td>
                </tr>
                <tr>
                  <th>Charges</th>
                  <td class="num">{{ number(data.expense_usd) }} USD</td>
                </tr>
                <tr>
                  <th>Résultat</th>
                  <td class="num">{{ number(data.result_usd) }} USD</td>
                </tr>
                <tr>
                  <th>Créances clients</th>
                  <td class="num">{{ number(data.customer_receivables_usd) }} USD</td>
                </tr>
                <tr>
                  <th>Dettes fournisseurs</th>
                  <td class="num">{{ number(data.supplier_payables_usd) }} USD</td>
                </tr>
                <tr v-for="cash in data.cash_by_currency" :key="cash.currency">
                  <th>Trésorerie {{ cash.currency }}</th>
                  <td class="num">{{ number(cash.amount) }} {{ cash.currency }}</td>
                </tr>
              </tbody>
            </table>
            <p class="muted mt-2 text-sm">{{ data.note }}</p>
          </article>
          <article class="card">
            <h3 class="mb-2 font-semibold">Principales charges</h3>
            <table>
              <tbody>
                <tr v-for="row in data.expense.slice(0, 8)" :key="row.account">
                  <td>{{ row.label }}</td>
                  <td class="num">{{ number(row.amount_usd) }} USD</td>
                </tr>
              </tbody>
            </table>
          </article>
        </div>
      </template>
    </Status>
  </section>
</template>
