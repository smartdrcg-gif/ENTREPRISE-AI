"""Proposition de mapping à partir des noms et des types, avec un score de confiance.

Méthode par règles et dictionnaire français / anglais : aucune valeur de la source
n'est lue et rien n'est envoyé à un modèle externe.
"""

import re
import unicodedata
from difflib import SequenceMatcher

from ea_canonical.entities import ENTITIES
from ea_canonical.types import columns_of

from .base import BaseConnector, ColumnInfo
from .mapping import SYSTEM_FIELDS, EntityMapping, FieldMapping, Mapping, required_fields

ENTITY_NAMES = {
    "company": "company companies societe entreprise",
    "site": "site agence succursale branch station",
    "department": "department departement service direction",
    "customer": "customer client",
    "supplier": "supplier fournisseur vendor",
    "product": "product produit article item",
    "employee": "employee employe agent personnel staff",
    "contract": "contract contrat",
    "invoice": "invoice facture",
    "payment": "payment paiement reglement versement",
    "sales_order": "sales_order commande_client order commande vente sale",
    "sales_line": "sales_line order_item ligne_commande ligne_vente ligne_facture",
    "absence": "absence conge leave",
    "shift": "shift planning horaire schedule",
    "timesheet": "timesheet pointage presence attendance",
    "payroll_line": "payroll_line ligne_paie bulletin_ligne",
    "stock_movement": "stock_movement mouvement_stock movement",
    "warehouse": "warehouse entrepot magasin depot",
    "purchase_order": "purchase_order bon_commande commande_achat",
    "account": "account compte plan_comptable",
    "journal": "journal journaux",
    "journal_entry": "journal_entry ecriture ecriture_comptable",
    "entry_line": "entry_line ligne_ecriture journal_line",
    "project": "project projet",
    "budget": "budget",
}
FIELD_NAMES = {
    "name": "name nom raison_sociale libelle designation intitule full_name title",
    "label": "label libelle intitule name nom description",
    "date": "date date_operation jour created_at date_creation",
    "amount_original": "amount montant total montant_total montant_ttc total_amount",
    "amount_usd": "amount_usd montant_usd total_usd",
    "currency": "currency devise monnaie currency_code",
    "reporting_currency": "reporting_currency devise_reference currency devise",
    "fx_rate": "fx_rate taux taux_change exchange_rate",
    "country": "country pays country_code",
    "category": "category categorie famille type",
    "quantity": "quantity quantite qty qte",
    "unit_price_original": "unit_price prix_unitaire price prix",
    "direction": "direction sens",
    "channel": "channel mode_paiement payment_method moyen mode method",
    "hire_date": "hire_date date_embauche date_engagement hired_at",
    "start_date": "start_date date_debut debut",
    "end_date": "end_date date_fin fin",
    "due_date": "due_date echeance date_echeance",
    "reason": "reason motif raison type",
    "payment_terms_days": "payment_terms delai_paiement",
    "account_code": "account_code numero_compte code_compte code",
    "timezone": "timezone fuseau",
    "industry": "industry secteur activite",
    "is_head_office": "is_head_office siege principal is_main",
}
COMPATIBLE = {
    "string": {"string": 1.0, "integer": 0.7, "other": 0.5},
    "integer": {"integer": 1.0, "number": 0.6, "string": 0.4},
    "number": {"number": 1.0, "integer": 0.9, "string": 0.4},
    "boolean": {"boolean": 1.0, "integer": 0.7, "string": 0.4},
    "date": {"date": 1.0, "timestamp": 0.9, "string": 0.4},
    "timestamp": {"timestamp": 1.0, "date": 0.5, "string": 0.4},
}
ENTITY_THRESHOLD = 0.75
COLUMN_THRESHOLD = 0.6


def normalize(name: str) -> tuple[str, ...]:
    """« dateEmbauche », « Date d'embauche » et « date_embauche » deviennent comparables."""
    text = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text).lower()
    words = re.findall(r"[a-z0-9]+", text)
    # Pluriels courants.
    return tuple(_singular(w) for w in words)


def _singular(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    return word[:-1] if len(word) > 3 and word[-1] in "sx" else word


def similarity(name: str, synonym: str) -> float:
    a, b = normalize(name), normalize(synonym)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    shared = len(set(a) & set(b)) / len(set(a) | set(b))
    letters = SequenceMatcher(None, "".join(a), "".join(b)).ratio()
    return max(0.9 * shared, 0.85 * letters)


def entity_score(object_name: str, entity: str) -> float:
    name = object_name.split("#")[-1]
    name = re.sub(r"\.(csv|xlsx|parquet)$", "", name)
    words = f"{entity} {ENTITY_NAMES.get(entity, '')}".split()
    return max(similarity(name, word) for word in words)


def _column_score(field: str, entity: str, column: ColumnInfo, object_name: str) -> float:
    spec = next(c for c in columns_of(ENTITIES[entity]) if c.name == field)
    compatibility = COMPATIBLE[spec.kind].get(column.type, 0.0)
    if not compatibility:
        return 0.0
    names = [field, *FIELD_NAMES.get(field, "").split()]
    score = max(similarity(column.name, n) for n in names)
    key = ENTITIES[entity].key
    if field == key[0] and len(key) == 1 and column.primary_key:
        score = max(score, 0.95)
    elif field.endswith("_id") and field not in key:
        target = ENTITIES[entity].references.get(field, (field[:-3], None))[0]
        # Une clé étrangère vers la bonne table est un indice fort.
        if column.references and entity_score(column.references.split(".")[-2], target) >= 0.9:
            score = max(score, 0.95)
        else:
            stems = ENTITY_NAMES.get(target, target).split()
            score = max([score, *(similarity(column.name, f"{s}_id") for s in stems)])
    return 0.75 * score + 0.25 * compatibility if score >= 0.5 else 0.0


def map_entity(entity: str, object_name: str, columns: list[ColumnInfo]) -> EntityMapping:
    """Associe les champs aux colonnes, les meilleures paires d'abord, sans doublon."""
    fields = [f for f in ENTITIES[entity].model_fields if f not in SYSTEM_FIELDS]
    pairs = sorted(
        ((_column_score(f, entity, c, object_name), f, c.name) for f in fields for c in columns),
        key=lambda item: (-item[0], fields.index(item[1]), item[2]),
    )
    chosen: dict[str, FieldMapping] = {}
    used: set[str] = set()
    for score, field, column in pairs:
        if score >= COLUMN_THRESHOLD and field not in chosen and column not in used:
            chosen[field] = FieldMapping(source=column, confidence=round(score, 2))
            used.add(column)
    ordered = {f: chosen[f] for f in fields if f in chosen}
    missing = [f for f in required_fields(entity) if f not in ordered]
    return EntityMapping(object=object_name, columns=ordered, missing_required=missing)


def suggest_mapping(connector: BaseConnector) -> Mapping:
    objects = [o.name for o in connector.discover()]
    ranked = sorted(
        ((entity_score(name, entity), entity, name) for entity in ENTITY_NAMES for name in objects),
        key=lambda item: (-item[0], item[1], item[2]),
    )
    entities: dict[str, EntityMapping] = {}
    taken: set[str] = set()
    for score, entity, name in ranked:
        if score < ENTITY_THRESHOLD or entity in entities or name in taken:
            continue
        mapped = map_entity(entity, name, connector.get_schema(name))
        required = required_fields(entity)
        coverage = 1 - len(mapped.missing_required) / len(required) if required else 1.0
        confidence = 0.6 * score + 0.4 * coverage
        if not mapped.columns or confidence < 0.5:
            continue
        entities[entity] = mapped.model_copy(update={"confidence": round(confidence, 2)})
        taken.add(name)
    ordered = {e: entities[e] for e in ENTITY_NAMES if e in entities}
    return Mapping(source_system=connector.source_system, entities=ordered)
