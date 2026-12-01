"""Assemble un point d'accès à partir d'une installation locale."""

from pathlib import Path

from .access import AuditLog, load_policy
from .service import Paths, TenantService
from .tools import Gateway


def open_service(data_dir: str | Path, root: str | Path = ".") -> TenantService:
    return TenantService(data_dir, Paths(Path(root).resolve()))


def open_gateway(service: TenantService, role: str, channel: str) -> Gateway:
    policy = load_policy(service.paths.config("access"))
    if role not in policy.roles:
        raise ValueError(f"rôle inconnu : {role} (connus : {', '.join(policy.roles)})")
    audit = AuditLog(service.paths.audit / f"{service.tenant_id}.jsonl")
    return Gateway(service, policy, audit, role, channel)
