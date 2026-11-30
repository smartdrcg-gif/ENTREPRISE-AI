# Enterprise AI — Cahier des charges consolidé

Version 1.0 — 30 novembre 2026
Statut : référence de conception pour l'équipe et pour Claude Code.

Ce document consolide la conception initiale (architecture Learning Engine, EA-Connect, EA-Documents) et les amendements issus de la revue : couche d'optimisation, simulateur causal, adaptation OHADA / RDC, démarrage à froid, crédibilité des prévisions, sécurité du LLM et réduction du périmètre initial.

---

## 1. Vision

Enterprise AI est une **plateforme d'intelligence de gestion**, pas un ERP de plus. Elle se branche sur le système d'information existant d'une entreprise (SAP, Odoo, Sage, Dynamics, ERP sur mesure, Excel) et lui apporte cinq capacités :

| Capacité | Question à laquelle elle répond | Brique |
|---|---|---|
| Comprendre | Comment fonctionne l'entreprise, qu'est-ce qui influence ses résultats ? | Régression, décomposition des écarts, importance des variables |
| Détecter | Qu'est-ce qui est anormal ? | Détection d'anomalies |
| Prévoir | Que va-t-il se passer ? | Prévision (ML, deep learning, modèles de fondation) |
| Optimiser | Quelle est la meilleure décision sous contraintes ? | Recherche opérationnelle |
| Expliquer et recommander | Que faut-il faire, et pourquoi ? | LLM + serveur MCP |

Devise du produit : **Connecter. Comprendre. Prévoir. Optimiser. Expliquer.**

---

## 2. Architecture globale

### 2.1. Sous-systèmes

| Sous-système | Responsabilité |
|---|---|
| **EA-Core** | Tenants, utilisateurs, rôles, abonnements, activation des modules |
| **EA-Connect** | Connecteurs, ingestion, mapping vers le modèle canonique, agent Edge |
| **EA-Data** | Stockage par zones (raw, staging, canonical, analytics), qualité, lignage |
| **EA-Sim** | Simulateur d'entreprise causal (données synthétiques étiquetées) |
| **EA-Learning** | Feature engineering, entraînement, évaluation, registre des modèles |
| **EA-Predict** | API de prévision, de classification et de détection d'anomalies |
| **EA-Optim** | Optimisation : plannings, affectations, réapprovisionnement, trésorerie |
| **EA-Intelligence** | LLM, RAG, serveur MCP, scénarios « et si », recommandations |
| **EA-Documents** | Génération de lettres et rapports (phase ultérieure) |
| **EA-Workspace** | Interface modulaire, tableaux de bord, assistant |
| **EA-Monitor** | Surveillance technique, dérive des modèles, audit |

### 2.2. Flux principal

```
Systèmes de l'entreprise (ERP, compta, RH, fichiers)
        │  EA-Connect (API, SQL, CDC, webhooks, fichiers, agent Edge)
        ▼
EA-Data : raw → staging → canonical → analytics
        │
        ├──► EA-Learning ──► registre des modèles (MLflow)
        │
        ▼
EA-Predict (prévisions + intervalles calibrés, scores d'anomalie)
        │
        ▼
EA-Optim (décisions optimales sous contraintes)
        │
        ▼
Serveur MCP (outils typés, permissions par rôle)
        │
        ▼
LLM (comprend la question, appelle les outils, explique, recommande)
        │
        ▼
Direction / managers (validation humaine de toute action)
```

### 2.3. Principes

1. Les modèles ML calculent, le LLM explique. Le LLM ne génère jamais de chiffre de prévision lui-même.
2. Le moteur d'apprentissage ne lit que le modèle canonique, jamais la structure d'un ERP.
3. Lecture libre, action contrôlée : un outil MCP qui modifie quelque chose exige une permission spécifique et une confirmation humaine.
4. Aucune modification automatique de la comptabilité, de la paie ou des transactions.
5. Indépendance vis-à-vis du fournisseur de LLM (couche d'abstraction unique).
6. Isolation stricte des données entre entreprises.

---

## 3. Modèle de données canonique

### 3.1. Entités

| Domaine | Entités |
|---|---|
| Organisation | company, site, department, cost_center |
| Finance | account, transaction, budget, cash_position, fx_rate |
| Comptabilité | journal, journal_entry, entry_line, invoice (aligné SYSCOHADA révisé) |
| Commercial | customer, sales_order, sales_line, price_list |
| RH et temps | employee, contract, skill, employee_skill, shift, timesheet, task, absence, payroll_line |
| Stocks | product, warehouse, stock_movement, inventory_count |
| Achats | supplier, purchase_order, purchase_line, goods_receipt |
| Production | machine, work_order, operation, downtime, material_consumption |
| Projets | project, milestone, project_task |
| Paiements | payment (canal : espèces, banque, M-Pesa, Orange Money, Airtel Money, chèque) |
| Gouvernance | kpi, objective, decision, recommendation_feedback |

### 3.2. Règles transverses

- Chaque enregistrement porte `tenant_id`, `source_system`, `source_record_id`, `schema_version`, `ingested_at`.
- **Multi-devise** : tout montant est stocké sous la forme `amount_original`, `currency`, `fx_rate` (taux du jour de l'opération), `amount_usd`. Table `fx_rate` quotidienne (USD/CDF au minimum).
- **Comptabilité** : codes de comptes alignés sur le plan SYSCOHADA révisé (classes 1 à 9), pour produire des états financiers normalisés et interpréter les écritures de façon uniforme.
- **Temps de travail** : `timesheet` (employé, date, heure début, heure fin, heures normales, heures supplémentaires, tâche), `task` (durée estimée, durée réelle, compétence requise), `shift` (planning prévu). Indispensable pour EA-Optim.
- **Paie** : les cotisations et retenues locales (CNSS, impôt sur les salaires, etc.) sont des lignes de paie typées ; les taux sont paramétrables et à valider par un expert-comptable local, jamais codés en dur.

---

## 4. EA-Sim — simulateur d'entreprise causal

### 4.1. Pourquoi

Les données synthétiques servent à construire et tester tous les algorithmes avant d'avoir des données réelles. Un générateur où chaque série est tirée indépendamment au hasard ne vaut rien : les modèles n'y trouvent aucune relation réelle à apprendre. Le simulateur doit donc **produire les variables les unes à partir des autres**, selon des règles métier explicites.

Avantage décisif : dans le simulateur, **les vraies causes sont connues**. On peut donc vérifier si les modèles et les explications de l'IA retrouvent les bonnes causes, ce qui est impossible avec des données réelles.

### 4.2. Exigences

- Granularité **journalière** (et transactionnelle pour les ventes, achats, paiements), historique paramétrable de 12 à 60 mois.
- Profils d'entreprises : commerce, distribution, industrie, services, construction, agro-industrie, multisite.
- Chaîne causale minimale : contexte économique → demande → ventes (limitées par le stock) → stock → achats → charge de travail → heures et heures supplémentaires → paie → encaissements (décalés par le délai client) → trésorerie.
- Contexte RDC : taux USD/CDF quotidien avec tendance et chocs, jours fériés de la RDC, saisonnalité (fêtes de fin d'année, rentrée scolaire), part des paiements en mobile money et espèces.
- Anomalies **injectées et étiquetées** dans une table `ground_truth_anomalies` (type, date, entité, ampleur) : fraude sur dépenses, panne machine, absentéisme anormal, erreur de stock, retard fournisseur, client qui cesse d'acheter.
- Événements de scénario : choc de change, rupture fournisseur, perte d'un gros client, recrutement.
- Le graphe causal utilisé est exporté (`causal_graph.json`) pour servir de vérité terrain aux explications.
- Reproductibilité totale par graine.

Détail d'implémentation et critères d'acceptation : `docs/SPRINT-01-simulateur.md`.

### 4.3. Limite connue

Un modèle entraîné sur du synthétique apprend les règles du simulateur. Toute mise en production chez un client passe par une calibration et une validation sur ses données réelles. Les jeux synthétiques sont identifiés comme tels dans les métadonnées.

---

## 5. EA-Learning et EA-Predict

### 5.1. Catalogue des modèles

| Code | Objet | Cible | Approche (dans l'ordre de comparaison) |
|---|---|---|---|
| AI-COM-001 | Ventes | Ventes par produit / site, J+1 à J+90 | Naïf saisonnier → régression → LightGBM/XGBoost global → LSTM / TFT |
| AI-FIN-001 | Trésorerie | Position de trésorerie J+30/60/90 | Décomposition comptable + LightGBM ; intervalles conformes |
| AI-RH-001 | Charge de travail | Heures nécessaires par service / jour | Régression → LightGBM (entrées : ventes prévues, production) |
| AI-RH-002 | Absentéisme | Probabilité d'absence | Classification |
| AI-STK-001 | Stocks | Demande et risque de rupture | LightGBM + simulation de stock |
| AI-ACH-001 | Achats | Coûts et délais fournisseurs | Régression / LightGBM |
| AI-PRO-001 | Production | Volumes, rendement, pannes | Régression, classification |
| AI-PRJ-001 | Projets | Probabilité de retard | Classification |
| AI-CLI-001 | Clients | Risque de départ | Classification + segmentation (RFM, clustering) |
| AI-ANO-001 | Anomalies | Score d'anomalie par transaction / jour | Isolation Forest, résidus de prévision, autoencodeur |

### 5.2. Démarrage à froid

Un nouveau client a souvent peu d'historique. Stratégie :

1. **Modèles globaux** entraînés sur l'ensemble des séries (produits, sites, entreprises simulées) plutôt qu'un modèle par série.
2. **Modèles de fondation pour séries temporelles** (Chronos, TimesFM, Moirai ou équivalents) en prévision « zéro entraînement » dès le premier jour.
3. Bascule vers les modèles spécialisés quand l'historique propre le justifie (mesuré par backtest).
4. **Score de préparation des données** (Data Readiness Score) calculé à l'onboarding : volume, profondeur d'historique, complétude, qualité ; il indique quels modèles sont réalistes. Il peut être vendu comme audit d'entrée.

### 5.3. Évaluation

- Découpage chronologique (train / validation / test) et **backtest walk-forward**.
- Métriques : MAE, RMSE, WAPE (prévision) ; precision, recall, F1, AUC (classification) ; precision/recall sur `ground_truth_anomalies` (anomalies).
- **Valeur ajoutée de la prévision** : gain par rapport à la baseline naïve et à la méthode actuelle du client.
- **Métriques métier** : heures supplémentaires évitées, ruptures évitées, jours de trésorerie gagnés.

### 5.4. Prévisions crédibles

- Toute prévision est livrée avec un **intervalle calibré par prédiction conforme** (couverture cible paramétrable, par exemple 80 % et 95 %).
- **Explication en deux temps** : d'abord la décomposition comptable exacte de l'écart (effet volume, effet prix, effet délai client, effet stock, effet masse salariale…), puis l'apport du ML (SHAP) pour la part non expliquée. Le système distingue corrélation et causalité.

### 5.5. Anomalies et fatigue d'alertes

- Score de gravité, regroupement des alertes liées, seuil par tenant.
- Retour utilisateur « pertinent / faux positif » stocké et utilisé pour réentraîner (semi-supervisé).
- Une anomalie est un signal à examiner, jamais une preuve de fraude.

### 5.6. MLOps

MLflow (expériences, registre, versions), Prefect (orchestration), surveillance de la dérive, réentraînement conditionné à une amélioration mesurée, retour arrière possible vers la version précédente. Fiches modèle (model cards) et fiches dataset (dataset cards).

---

## 6. EA-Optim — optimisation des ressources

Brique absente de la conception initiale et centrale pour l'objectif d'optimisation des ressources et du temps de travail. Outils : Google OR-Tools (CP-SAT, solveurs linéaires), éventuellement PuLP.

| Problème | Entrées | Décision | Contraintes typiques |
|---|---|---|---|
| Planning du personnel | Charge prévue (AI-RH-001), effectifs, compétences, congés | Qui travaille quel jour / créneau | Durée légale, repos, compétences, équité, budget heures sup |
| Affectation des tâches | Tâches, durées prévues, compétences | Qui fait quelle tâche, dans quel ordre | Délais, compétences, disponibilité |
| Réapprovisionnement | Demande prévue (AI-STK-001), délais fournisseurs | Quantités et dates de commande | Niveau de service, capacité de stockage, trésorerie |
| Trésorerie | Prévision de trésorerie, échéances | Ordre de paiement, relances prioritaires | Solde minimal, pénalités, relations fournisseurs |
| Budget | Prévisions par département | Répartition des enveloppes | Rentabilité, plafonds |

Chaque solution est livrée avec : l'objectif atteint (coût, heures sup), la comparaison avec la situation actuelle, et les contraintes qui la limitent (pour que le LLM puisse l'expliquer). Une solution n'est jamais appliquée automatiquement.

L'apprentissage par renforcement est une piste de recherche ultérieure, pas une brique du MVP.

---

## 7. EA-Connect — intégration

Conception détaillée reprise de la spécification EA-Connect v1.0 (connecteurs hybrides, déploiement hybride, toutes méthodes de collecte). Points clés :

- **Contrat de connecteur commun** : `connect`, `test_connection`, `discover`, `get_schema`, `extract`, `get_changes`, `close`.
- **Connecteurs** : génériques (REST, SOAP, SQL, fichiers CSV/Excel/Parquet, webhooks, CDC) puis spécifiques (Odoo, Sage, SAP, Dynamics, Oracle, ERP sur mesure).
- **Priorité terrain** : fichiers Excel/CSV (dossier surveillé), bases SQL en lecture seule, Odoo et Sage, relevés mobile money ; SAP et Dynamics ensuite.
- **Agent Edge** chez le client : connexion sortante uniquement, mTLS, file locale chiffrée, fonctionnement dégradé en cas de coupure Internet ou électrique, reprise sans doublons.
- **Mapping** versionné, proposé par IA (noms, types, échantillons de valeurs) avec score de confiance, validé par un humain dans le Mapping Studio ; un mapping validé pour un ERP est réutilisable pour les clients suivants du même ERP.
- **Stockage par zones** : raw, staging, canonical, analytics ; quarantaine des rejets avec motif et possibilité de rejeu.
- Idempotence, déduplication, réconciliation périodique, lignage des données.
- API REST versionnée `/connect/v1/` (tenants, connections, connectors, discovery, schemas, mappings, sync-jobs, ingestion, webhooks, imports, quality reports).

---

## 8. EA-Intelligence — LLM et serveur MCP

### 8.1. Outils MCP (premier lot)

| Outil | Type | Rôle |
|---|---|---|
| `get_business_kpis` | lecture | Indicateurs de direction |
| `get_financial_summary` | lecture | Synthèse financière |
| `forecast_sales` | lecture | Prévision des ventes avec intervalles |
| `forecast_cashflow` | lecture | Prévision de trésorerie avec intervalles |
| `forecast_workload` | lecture | Charge de travail prévue par service |
| `detect_anomalies` | lecture | Anomalies sur une période |
| `explain_variance` | lecture | Décomposition d'un écart d'indicateur |
| `simulate_scenario` | lecture | Scénario « et si » (embauche, choc de change, perte client…) |
| `optimize_staff_schedule` | calcul | Proposition de planning optimal |
| `optimize_replenishment` | calcul | Proposition de commandes |
| `submit_recommendation_feedback` | écriture contrôlée | Retour sur une recommandation |

Les outils d'écriture vers les systèmes du client sont hors MVP.

### 8.2. Sécurité spécifique au LLM

- **Injection de prompt** : tout contenu issu des ERP, documents ou courriers est encapsulé comme donnée ; il ne peut ni modifier les consignes ni déclencher un outil.
- Outils classés par niveau de risque ; permissions vérifiées côté serveur MCP selon le rôle et le tenant, jamais par le LLM.
- **Minimisation** : seuls les agrégats et résultats nécessaires sont envoyés à une API LLM externe ; pas de données personnelles brutes. Options de non-conservation des données activées chez le fournisseur.
- Journal d'audit de chaque appel d'outil.

### 8.3. Fournisseur de LLM

Couche d'abstraction unique (`generate_text()`, `call_with_tools()`), routage par complexité : modèle économique pour les reformulations simples, modèle plus performant pour l'analyse. Modèle open source local (Mistral, Llama, Qwen…) en option pour les clients exigeant que les données restent sur site ou sans connexion fiable.

---

## 9. EA-Documents (phase ultérieure)

Bibliothèque de modèles (lettres administratives et commerciales, rapports, notes de service, PV, comptes rendus), plus rédaction libre par LLM, plus RAG sur les documents de l'entreprise, plus données ERP autorisées. Export Word / PDF. Validation humaine avant émission officielle. Personnalisation par entreprise : en-tête, règles de rédaction, circuits de signature.

Choix économique : approche hybride (modèles + API + routage + cache), indépendante du fournisseur. Pas de modèle propriétaire entraîné au départ.

---

## 10. Sécurité et gouvernance

- OAuth 2.0 / OpenID Connect, MFA pour les administrateurs, RBAC + ABAC.
- Rôles : super administrateur, administrateur tenant, administrateur intégration, data engineer, data scientist, auditeur, lecteur. Un data scientist n'a pas accès par défaut aux données personnelles RH.
- Isolation multi-tenant (PostgreSQL Row Level Security + tests d'isolation ; base dédiée pour les déploiements privés).
- Chiffrement en transit (TLS 1.3, mTLS pour les agents) et au repos ; coffre de secrets (Vault ou équivalent) ; pseudonymisation des données personnelles.
- Les données d'une entreprise ne servent jamais à entraîner les modèles d'une autre sans autorisation explicite.
- Conformité : Code du numérique de la RDC (2023) pour les données personnelles, à valider avec un juriste.

---

## 11. Stack technique

| Besoin | Choix |
|---|---|
| Langage IA | Python 3.12+ |
| Données | NumPy, pandas, PyArrow / Parquet, Pandera |
| ML | scikit-learn, LightGBM, XGBoost |
| Deep learning | PyTorch ; Darts ou Nixtla (neuralforecast) pour LSTM / TFT |
| Optimisation | Google OR-Tools |
| Explicabilité | SHAP ; prédiction conforme (MAPIE ou implémentation maison) |
| MLOps | MLflow, Prefect |
| API | FastAPI, Pydantic v2 |
| Bases | PostgreSQL (métadonnées, canonique), stockage objet S3/MinIO (raw, Parquet) |
| Backend de gestion | Laravel (existant) |
| Frontend | Vue.js + Tailwind CSS |
| LLM | Abstraction multi-fournisseur ; protocole MCP |
| Infrastructure | Docker / Docker Compose, Kubernetes si nécessaire |

---

## 12. MVP — tranche verticale

Le périmètre complet représente plusieurs années de travail. Le MVP démontre toute la chaîne sur un cas d'usage, en quelques mois :

> ERP Laravel / PostgreSQL (ou données EA-Sim) → EA-Connect (SQL + fichiers) → modèle canonique → 3 modèles (ventes, trésorerie, charge de travail) + détection d'anomalies → EA-Optim (planning du personnel) → serveur MCP → assistant LLM.

Critère de réussite du MVP : un dirigeant demande « comment organiser mes équipes le mois prochain et quel sera l'impact sur ma trésorerie ? » et obtient un planning optimisé, chiffré, avec fourchettes et explications, validé par des tests sur données simulées.

---

## 13. Offres commerciales (indicatif)

- **Audit de données** : score de préparation et recommandations (porte d'entrée).
- **Starter** : connexion, tableaux de bord, anomalies.
- **Business** : modèles prédictifs par module.
- **Professional** : optimisation, scénarios, assistant avancé, intelligence transversale.
- **Private** : déploiement sur site ou hybride, connecteurs spécifiques, gouvernance renforcée.

Modules activables par entreprise (configuration par tenant).
