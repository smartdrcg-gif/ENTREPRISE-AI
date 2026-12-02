# Enterprise AI — Feuille de route

Cocher les cases au fur et à mesure. Chaque sprint se termine par des tests verts et une courte note dans `docs/DECISIONS.md` si des choix ont été faits.

## Phase A — MVP (tranche verticale)

### Sprint 1 — EA-Sim : simulateur d'entreprise causal ← LIVRÉ, en attente de validation
Détail : `docs/SPRINT-01-simulateur.md`
- [x] Squelette du dépôt (pyproject, ruff, pytest, .gitignore, .env.example)
- [x] Configuration YAML des profils d'entreprise
- [x] Contexte économique (taux USD/CDF, calendrier RDC, saisonnalité)
- [x] Référentiels (sites, services, employés, compétences, produits, clients, fournisseurs)
- [x] Moteur de simulation journalier causal
- [x] Injection d'anomalies étiquetées
- [x] Export Parquet/CSV + graphe causal + métadonnées
- [x] Tests d'invariants métier
- [x] CLI `ea-sim generate`
- [x] Notebook ou rapport de contrôle visuel

### Sprint 2 — Modèle canonique et EA-Data ← LIVRÉ, en attente de validation
- [x] Schémas Pydantic des entités canoniques (section 3 de SPEC)
- [x] Validation Pandera des tables
- [x] Zones raw / canonical / analytics sur disque (Parquet)
- [x] Le simulateur écrit directement au format canonique

### Sprint 3 — EA-Learning : baselines et modèles tabulaires ← LIVRÉ, en attente de validation
- [x] Feature engineering temporel (lags, moyennes mobiles, calendrier, taux de change)
- [x] Backtest walk-forward générique
- [x] Baselines naïves
- [x] AI-COM-001 ventes (régression, LightGBM global)
- [x] AI-RH-001 charge de travail
- [x] AI-FIN-001 trésorerie (décomposition comptable + LightGBM)
- [x] Intervalles par prédiction conforme
- [x] Suivi MLflow

### Sprint 4 — Anomalies ← LIVRÉ, en attente de validation
- [x] AI-ANO-001 (Isolation Forest, résidus de prévision)
- [x] Évaluation sur `ground_truth_anomalies`
- [x] Score de gravité et regroupement des alertes

### Sprint 5 — EA-Optim : planning du personnel ← LIVRÉ, en attente de validation
- [x] Modèle CP-SAT (OR-Tools) de planning
- [x] Entrée : charge prévue par service et par jour
- [x] Sortie : planning, heures sup, coût, comparaison avec planning naïf
- [x] Tests sur scénarios simulés

### Sprint 6 — EA-Predict + serveur MCP + assistant ← LIVRÉ, en attente de validation
- [x] API FastAPI de prédiction et d'optimisation
- [x] Serveur MCP avec le premier lot d'outils (SPEC section 8.1) — le retour utilisateur (écriture) passe par l'API et l'assistant, pas par MCP
- [x] Couche d'abstraction LLM multi-fournisseur
- [x] Scénario de démonstration de bout en bout

### Sprint 7 — EA-Connect minimal ← LIVRÉ EN PARTIE, en attente de validation
- [x] Contrat BaseConnector
- [x] Connecteurs SQL (PostgreSQL, lecture seule) et fichiers (CSV/Excel)
- [x] Mapping versionné + suggestion assistée
- [ ] Test sur l'ERP Laravel existant — fait sur la structure seule ; aucun import de données réelles

## Phase B — Industrialisation
- [ ] Deep learning (LSTM, TFT) comparé aux modèles tabulaires
- [ ] Modèles de fondation séries temporelles (démarrage à froid)
- [ ] Score de préparation des données
- [ ] Multi-tenant complet, RLS, authentification, rôles
- [ ] Agent Edge (file chiffrée, mTLS, mode dégradé)
- [ ] Connecteurs Odoo, Sage, mobile money
- [x] Interface EA-Workspace (Vue.js) — première version, à jeton unique ; sans assistant conversationnel
- [ ] EA-Optim : réapprovisionnement, trésorerie — réapprovisionnement fait (non évalué contre les pratiques actuelles) ; trésorerie à faire
- [x] Simulation de scénarios « et si » (perte d'un client, change, recrutement) — rupture fournisseur à ajouter

## Phase C — Extension
- [ ] EA-Documents
- [ ] Connecteurs SAP, Dynamics, Oracle, CDC
- [ ] Autres modules (achats, production, projets, clients)
- [ ] Apprentissage fédéré (étude)
