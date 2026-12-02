# Enterprise AI

*Une entreprise intelligente.*

Plateforme d'intelligence artificielle de gestion d'entreprise : connecter les systèmes existants, comprendre, détecter les anomalies, prévoir, optimiser les ressources et expliquer les décisions.

- Cahier des charges : [docs/SPEC.md](docs/SPEC.md)
- Feuille de route : [docs/ROADMAP.md](docs/ROADMAP.md)
- Sprint en cours : [docs/SPRINT-01-simulateur.md](docs/SPRINT-01-simulateur.md)
- Instructions pour Claude Code : [CLAUDE.md](CLAUDE.md)

## Démarrer avec Claude Code

```bash
cd entreprise-ai
claude
```

Puis demander : « Lis CLAUDE.md et les documents de docs/, puis commence le Sprint 1. »

## Simulateur (Sprint 1)

Installation (PowerShell, Python 3.12+) :

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

Générer des données synthétiques, puis le rapport de contrôle :

```powershell
.venv\Scripts\ea-sim.exe generate --config configs/distribution_pme.yaml --out data/synthetic
.venv\Scripts\ea-sim.exe report --data data/synthetic/SIM-0001
```

Tests :

```powershell
.venv\Scripts\python.exe -m pytest
```

Les données produites sont synthétiques : elles ne décrivent aucune entreprise réelle.

## Données (Sprint 2)

Chaque jeu est écrit dans `data/synthetic/<tenant_id>/` :

| Dossier | Contenu |
|---|---|
| `canonical/` | tables au modèle canonique, validées avant publication (`packages/canonical`) |
| `analytics/` | agrégats journaliers : ventes, trésorerie, charge |
| `ground_truth/` | anomalies, demande non servie, paramètres cachés et graphe causal : réservé à l'évaluation, jamais en entrée d'un modèle |

La zone `raw/` (copies des sources telles que reçues) servira aux connecteurs.

Lecture depuis Python :

```python
from ea_canonical.zones import DataLake

lake = DataLake("data/synthetic", "SIM-0001")
sales = lake.read_canonical("sales_line")
daily = lake.read_analytics("daily_sales")
```

Mesure du 2026-12-01 sur le poste de développement : profil de distribution (36 mois, 45 employés, 120 produits, 400 clients) généré, validé et exporté en environ 21 secondes.

## Modèles (Sprint 3)

Entraîner et évaluer les trois modèles (ventes, charge de travail, trésorerie) :

```powershell
.venv\Scripts\ea-learn.exe train --data data/synthetic/SIM-0001
```

Résultats : compte rendu dans `reports/learning_<tenant>.md`, modèles et fiches dans `data/models/`, suivi dans `data/mlflow/`. Les réglages sont dans `configs/learning.yaml`.

Consulter le suivi MLflow dans le navigateur (http://127.0.0.1:5000) :

```powershell
.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///data/mlflow/mlflow.db
```

Les fichiers `model.joblib` ne doivent être chargés que s'ils proviennent de votre propre installation : leur lecture peut exécuter du code.

Les performances mesurées sur données synthétiques ne sont pas des performances réelles.

## Anomalies (Sprint 4)

```powershell
.venv\Scripts\ea-learn.exe detect --data data/synthetic/SIM-0001
```

Les alertes sont écrites dans `data/alerts/<tenant>/alerts.parquet` et résumées dans `reports/anomalies_<tenant>.md`. Sur des données synthétiques, ajouter `--evaluate` pour comparer les méthodes aux anomalies injectées. Les seuils sont dans `configs/anomaly.yaml`.

Une alerte est un signal à examiner, jamais une preuve de fraude.

## Planning du personnel (Sprint 5)

Proposer les quatre semaines suivant les dernières données :

```powershell
.venv\Scripts\ea-optim.exe plan --data data/synthetic/SIM-0001
```

Rejouer sur une période passée, pour comparer avec la charge réellement observée :

```powershell
.venv\Scripts\ea-optim.exe plan --data data/synthetic/SIM-0001 --origin 2024-11-24
```

Résultats : `reports/planning_<tenant>.md` et `data/plans/<tenant>/schedule.csv`. Les congés approuvés se passent avec `--leave conges.csv` (colonnes `employee_id,date`). Les règles et les coûts sont dans `configs/planning.yaml`.

Le planning est une **proposition** : un responsable la valide.

## API, serveur MCP et assistant (Sprint 6)

Ces commandes utilisent les modèles entraînés : lancer `ea-learn train` d'abord.

Démonstration de bout en bout, sans modèle de langage (environ une minute) :

```powershell
.venv\Scripts\ea-assistant.exe demo --data data/synthetic/SIM-0001
```

API locale, documentation sur http://127.0.0.1:8000/docs (le jeton s'affiche au démarrage) :

```powershell
.venv\Scripts\ea-api.exe serve --data data/synthetic/SIM-0001 --role direction
```

Assistant avec un modèle local (Ollama doit être démarré) :

```powershell
.venv\Scripts\ea-assistant.exe ask --data data/synthetic/SIM-0001 "Quelle sera la trésorerie dans 30 jours ?"
```

Avec Claude : définir `ANTHROPIC_API_KEY`, puis ajouter `--provider anthropic --allow-external`. Des résultats agrégés sont alors envoyés à Anthropic.

**Les réponses d'un modèle de langage sont à vérifier.** Le petit modèle local essayé (`llama3.2:3b`) se trompe souvent ; les chiffres fiables sont ceux des outils.

Serveur MCP, à déclarer dans un client MCP :

```json
{
  "mcpServers": {
    "enterprise-ai": {
      "command": "C:/wamp64/www/ia-entreprise/.venv/Scripts/ea-assistant.exe",
      "args": ["mcp", "--data", "C:/wamp64/www/ia-entreprise/data/synthetic/SIM-0001",
               "--root", "C:/wamp64/www/ia-entreprise", "--role", "direction"]
    }
  }
}
```

Les droits par rôle sont dans `configs/access.yaml`. Chaque appel d'outil est journalisé dans `data/audit/`.

## Connexion à une source (Sprint 7)

Tout est en lecture seule. Lister les tables d'une application Laravel, puis proposer un mapping (structure seule, aucune valeur lue) :

```powershell
.venv\Scripts\ea-connect.exe discover --laravel-env C:/chemin/vers/.env --source erp
```

```powershell
.venv\Scripts\ea-connect.exe suggest --laravel-env C:/chemin/vers/.env --source erp
```

Pour un dossier de fichiers CSV ou Excel, remplacer `--laravel-env …` par `--files C:/chemin/dossier`.

Après relecture et correction du fichier dans `data/mappings/` :

```powershell
.venv\Scripts\ea-connect.exe approve data/mappings/erp/v001.yaml --by "Votre nom"
```

L'import lit les données des colonnes mappées (utiliser la version approuvée) :

```powershell
.venv\Scripts\ea-connect.exe import --laravel-env C:/chemin/vers/.env --source erp --mapping data/mappings/erp/v002.yaml --tenant MON-ENTREPRISE
```

## Réapprovisionnement et scénarios « et si »

Ces deux outils sont disponibles par l'API (`/v1/optimize_replenishment`, `/v1/simulate_scenario`), le serveur MCP et l'assistant, selon le rôle. Par exemple, dans la documentation de l'API :

```json
{"type": "fx_shock", "change_pct": 15, "horizon_days": 30}
```

Les hypothèses sont dans `configs/replenishment.yaml`. Un scénario n'est ni une prévision ni une preuve de causalité, et aucune commande n'est envoyée.

## Interface web

Installer et construire (Node.js 22 ou plus récent), une fois puis après chaque modification :

```powershell
npm --prefix packages/workspace install --ignore-scripts
```

```powershell
npm --prefix packages/workspace run build
```

Démarrer, puis ouvrir http://127.0.0.1:8000/ et saisir le jeton affiché :

```powershell
.venv\Scripts\ea-api.exe serve --data data/synthetic/SIM-0001 --role direction
```

Pour le développement, `packages/workspace/dev_server.py` démarre sur le port 8765 avec le jeton `EA_API_TOKEN` du fichier `.env`. Tests de l'interface : `npm --prefix packages/workspace test`.

L'interface n'écoute que sur ce poste. Elle ne doit pas être exposée sur un réseau sans chiffrement ni véritable authentification.

