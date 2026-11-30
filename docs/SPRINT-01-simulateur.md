# Sprint 1 — EA-Sim : simulateur d'entreprise causal

## Objectif

Produire, pour une ou plusieurs entreprises fictives, un historique journalier **cohérent et causal** de 12 à 60 mois couvrant ventes, stocks, achats, charge de travail, temps de travail, paie, encaissements et trésorerie, avec des anomalies injectées et étiquetées. Ces données alimenteront tous les sprints suivants.

## À ne pas faire

- Ne pas tirer chaque série indépendamment au hasard.
- Ne pas confondre profit et trésorerie : la trésorerie dépend des encaissements et décaissements réels (décalés), pas du résultat.
- Ne pas générer la masse salariale comme un pourcentage aléatoire des dépenses : elle découle des effectifs et des heures.
- Ne pas produire seulement des agrégats mensuels.

## Structure du code

```
packages/simulator/
├── pyproject.toml            # ou intégré au pyproject racine
├── src/ea_sim/
│   ├── __init__.py
│   ├── cli.py                # commande `ea-sim generate --config ... --out ...`
│   ├── config.py             # chargement et validation (Pydantic) du YAML
│   ├── context.py            # calendrier RDC, saisonnalité, taux USD/CDF
│   ├── entities.py           # génération des référentiels
│   ├── engine.py             # boucle de simulation journalière
│   ├── processes/
│   │   ├── demand.py
│   │   ├── sales.py
│   │   ├── inventory.py
│   │   ├── purchasing.py
│   │   ├── workforce.py      # charge, plannings, pointages, absences
│   │   ├── payroll.py
│   │   ├── receivables.py    # encaissements décalés, canaux de paiement
│   │   └── treasury.py
│   ├── anomalies.py          # injection + table ground_truth_anomalies
│   ├── scenarios.py          # chocs : change, rupture fournisseur, perte client
│   ├── causal_graph.py       # export du graphe causal
│   └── export.py             # Parquet / CSV + metadata.json
├── configs/
│   ├── distribution_pme.yaml
│   └── industrie_moyenne.yaml
└── tests/
```

## Configuration (exemple attendu)

```yaml
seed: 42
tenant_id: SIM-0001
profile: distribution
start_date: 2023-01-01
months: 36
reporting_currency: USD
sites: 2
departments: [ventes, logistique, administration, finance]
employees: 45
products: 120
customers: 400
suppliers: 25
economy:
  fx_usd_cdf_start: 2700        # valeur de simulation, pas une statistique réelle
  fx_annual_drift: 0.08
  fx_daily_volatility: 0.004
  fx_shocks: [{date: 2024-09-15, change: 0.12}]
demand:
  annual_growth: 0.06
  weekly_pattern: [1.0, 1.05, 1.05, 1.1, 1.2, 0.9, 0.3]
  yearly_peaks: [{month: 12, factor: 1.35}, {month: 9, factor: 1.15}]
  fx_elasticity: -0.4            # hausse du dollar → baisse de la demande en volume
workforce:
  hours_per_day: 8
  hours_per_unit_by_department: {logistique: 0.12, ventes: 0.05}
  base_absence_rate: 0.035
  overtime_cost_multiplier: 1.3
payments:
  dso_days_mean: 25              # délai moyen d'encaissement
  channels: {cash: 0.35, bank: 0.30, mpesa: 0.15, orange_money: 0.12, airtel_money: 0.08}
inventory:
  reorder_policy: s_S
  supplier_lead_time_days: {mean: 12, std: 4}
anomalies:
  expense_fraud: 4
  machine_or_system_outage: 3
  abnormal_absenteeism: 3
  stock_error: 5
  supplier_delay: 4
  customer_churn: 6
```

## Chaîne causale journalière (ordre d'exécution)

Pour chaque jour `t` :

1. **Contexte** : taux `fx[t]` (marche aléatoire avec dérive, volatilité, chocs), jour ouvré / férié (calendrier RDC), facteurs hebdomadaire et annuel.
2. **Demande** par produit × site : `base × tendance × saison × facteur_semaine × (fx[t]/fx[0])^élasticité × effet_prix × bruit_lognormal`. Clients actifs tirés selon leur fréquence d'achat ; un client « perdu » cesse d'acheter.
3. **Ventes** : `ventes = min(demande, stock_disponible)` ; la demande non servie est enregistrée (`lost_sales`). Génération des commandes et lignes de vente, prix en USD et/ou CDF converti au taux du jour.
4. **Stock** : sorties = ventes ; entrées = réceptions de commandes fournisseurs arrivées ce jour ; politique (s, S) pour déclencher de nouvelles commandes d'achat avec délai aléatoire.
5. **Charge de travail** par service : `heures_nécessaires = Σ volume × heures_par_unité + charge fixe`.
6. **Planning et présence** : planning prévu (shift) ; absences tirées (taux de base + effets saisonniers) ; `capacité = présents × heures_par_jour`.
7. **Heures supplémentaires** : `max(0, heures_nécessaires − capacité)`, plafonnées ; au-delà, retard de traitement reporté au lendemain (backlog). Pointages (`timesheet`) générés par employé.
8. **Paie** : salaires de base mensuels + heures sup × taux × multiplicateur ; lignes de paie typées (brut, cotisations, retenues) avec taux paramétrables.
9. **Facturation et encaissements** : chaque vente crée une facture ; encaissement à `date + délai` (loi lognormale autour du DSO, plus long pour certains clients) via un canal de paiement ; part de créances irrécouvrables.
10. **Décaissements** : achats payés selon les conditions fournisseurs, paie en fin de mois, charges fixes (loyer, énergie, générateur), taxes.
11. **Trésorerie** : `trésorerie[t] = trésorerie[t−1] + encaissements[t] − décaissements[t]`, par devise puis consolidée en USD.
12. **Comptabilité** : écritures en partie double avec comptes SYSCOHADA simplifiés (classes 4, 5, 6, 7 au minimum) pour ventes, achats, paie, encaissements, décaissements.

## Anomalies injectées

Chaque anomalie modifie réellement les données ET crée une ligne dans `ground_truth_anomalies` :

| Type | Effet dans les données |
|---|---|
| expense_fraud | Dépenses fictives ou gonflées sur un centre de coût |
| machine_or_system_outage | Capacité réduite plusieurs jours, ventes perdues, backlog |
| abnormal_absenteeism | Absences anormales dans un service, heures sup en hausse |
| stock_error | Écart entre stock théorique et inventaire |
| supplier_delay | Délai de livraison fortement allongé, rupture possible |
| customer_churn | Un client important cesse d'acheter |

Colonnes : `anomaly_id, tenant_id, type, start_date, end_date, entity_type, entity_id, magnitude, description`.

## Sorties

Dans `data/synthetic/<tenant_id>/` :

- Référentiels : `company, sites, departments, employees, skills, employee_skills, products, customers, suppliers`
- Faits : `fx_rates, sales_orders, sales_lines, lost_sales, stock_movements, inventory_counts, purchase_orders, goods_receipts, shifts, timesheets, absences, workload_daily, payroll_lines, invoices, payments, cash_positions, journal_entries, entry_lines`
- Vérité terrain : `ground_truth_anomalies`, `causal_graph.json`
- `metadata.json` : graine, configuration complète, version du simulateur, date de génération, mention `synthetic: true`.

Toutes les tables ont `tenant_id`. Montants : `amount_original, currency, fx_rate, amount_usd`.

## Critères d'acceptation (tests pytest)

**Reproductibilité**
- Deux exécutions avec la même graine produisent des fichiers identiques ; une graine différente produit des données différentes.

**Invariants métier**
- Le stock n'est jamais négatif ; `ventes ≤ demande` et `ventes ≤ stock disponible` chaque jour.
- Stock final = stock initial + entrées − sorties ± ajustements (au produit près).
- Trésorerie[t] − trésorerie[t−1] = encaissements[t] − décaissements[t] (à 0,01 près).
- Chaque écriture comptable est équilibrée (débit = crédit).
- Somme des encaissements ≤ somme des factures ; les créances ouvertes = factures − encaissements − irrécouvrables.
- Masse salariale mensuelle = Σ lignes de paie du mois ; heures sup > 0 seulement si charge > capacité.
- Aucune vente un jour où le site est fermé.
- `amount_usd = amount_original / fx_rate` pour les montants en CDF (convention à documenter).

**Causalité vérifiable**
- Corrélation positive entre volume de ventes et heures nécessaires en logistique.
- Un choc de change configuré fait baisser la demande en volume dans les semaines suivantes.
- Un allongement du DSO détériore la trésorerie sans changer le chiffre d'affaires.
- Une anomalie `machine_or_system_outage` produit des ventes perdues et du backlog sur sa période.

**Anomalies**
- Le nombre d'anomalies injectées par type correspond à la configuration ; chacune a un effet mesurable dans les tables.

**Performance**
- 36 mois, 45 employés, 120 produits, 400 clients : génération en moins de 2 minutes sur un portable standard (à mesurer et noter, ajuster si irréaliste).

## Livrables

1. Package `ea_sim` installable, CLI `ea-sim generate --config configs/distribution_pme.yaml --out data/synthetic`.
2. Deux configurations de profils (distribution PME, industrie moyenne).
3. Tests verts.
4. Un rapport de contrôle (`reports/sim_check.html` ou notebook) : courbes ventes, charge, heures sup, trésorerie, taux de change, positions des anomalies.
5. Mise à jour de `docs/ROADMAP.md`.

## Ordre de travail conseillé

1. Squelette du dépôt et outillage.
2. `config.py` + `context.py` + tests.
3. `entities.py`.
4. Processus un par un dans l'ordre de la chaîne, avec leurs invariants testés à chaque étape.
5. Anomalies et scénarios.
6. Export, métadonnées, graphe causal.
7. CLI et rapport de contrôle.
