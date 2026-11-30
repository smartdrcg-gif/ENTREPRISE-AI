# Enterprise AI — Feuille de route

Cocher les cases au fur et à mesure. Chaque sprint se termine par des tests verts et une courte note dans `docs/DECISIONS.md` si des choix ont été faits.

## Phase A — MVP (tranche verticale)

### Sprint 1 — EA-Sim : simulateur d'entreprise causal ← EN COURS
Détail : `docs/SPRINT-01-simulateur.md`
- [ ] Squelette du dépôt (pyproject, ruff, pytest, .gitignore, .env.example)
- [ ] Configuration YAML des profils d'entreprise
- [ ] Contexte économique (taux USD/CDF, calendrier RDC, saisonnalité)
- [ ] Référentiels (sites, services, employés, compétences, produits, clients, fournisseurs)
- [ ] Moteur de simulation journalier causal
- [ ] Injection d'anomalies étiquetées
- [ ] Export Parquet/CSV + graphe causal + métadonnées
- [ ] Tests d'invariants métier
- [ ] CLI `ea-sim generate`
- [ ] Notebook ou rapport de contrôle visuel

### Sprint 2 — Modèle canonique et EA-Data
- [ ] Schémas Pydantic des entités canoniques (section 3 de SPEC)
- [ ] Validation Pandera des tables
- [ ] Zones raw / canonical / analytics sur disque (Parquet)
- [ ] Le simulateur écrit directement au format canonique

### Sprint 3 — EA-Learning : baselines et modèles tabulaires
- [ ] Feature engineering temporel (lags, moyennes mobiles, calendrier, taux de change)
- [ ] Backtest walk-forward générique
- [ ] Baselines naïves
- [ ] AI-COM-001 ventes (régression, LightGBM global)
- [ ] AI-RH-001 charge de travail
- [ ] AI-FIN-001 trésorerie (décomposition comptable + LightGBM)
- [ ] Intervalles par prédiction conforme
- [ ] Suivi MLflow

### Sprint 4 — Anomalies
- [ ] AI-ANO-001 (Isolation Forest, résidus de prévision)
- [ ] Évaluation sur `ground_truth_anomalies`
- [ ] Score de gravité et regroupement des alertes

### Sprint 5 — EA-Optim : planning du personnel
- [ ] Modèle CP-SAT (OR-Tools) de planning
- [ ] Entrée : charge prévue par service et par jour
- [ ] Sortie : planning, heures sup, coût, comparaison avec planning naïf
- [ ] Tests sur scénarios simulés

### Sprint 6 — EA-Predict + serveur MCP + assistant
- [ ] API FastAPI de prédiction et d'optimisation
- [ ] Serveur MCP avec le premier lot d'outils (SPEC section 8.1)
- [ ] Couche d'abstraction LLM multi-fournisseur
- [ ] Scénario de démonstration de bout en bout

### Sprint 7 — EA-Connect minimal
- [ ] Contrat BaseConnector
- [ ] Connecteurs SQL (PostgreSQL, lecture seule) et fichiers (CSV/Excel)
- [ ] Mapping versionné + suggestion assistée
- [ ] Test sur l'ERP Laravel existant

## Phase B — Industrialisation
- [ ] Deep learning (LSTM, TFT) comparé aux modèles tabulaires
- [ ] Modèles de fondation séries temporelles (démarrage à froid)
- [ ] Score de préparation des données
- [ ] Multi-tenant complet, RLS, authentification, rôles
- [ ] Agent Edge (file chiffrée, mTLS, mode dégradé)
- [ ] Connecteurs Odoo, Sage, mobile money
- [ ] Interface EA-Workspace (Vue.js)
- [ ] EA-Optim : réapprovisionnement, trésorerie
- [ ] Simulation de scénarios « et si »

## Phase C — Extension
- [ ] EA-Documents
- [ ] Connecteurs SAP, Dynamics, Oracle, CDC
- [ ] Autres modules (achats, production, projets, clients)
- [ ] Apprentissage fédéré (étude)
