"""API HTTP versionnée : une route typée par outil.

Chaque jeton est lié à un rôle ; l'instance sert un seul tenant. Sans jeton
configuré, tout est refusé. L'authentification OAuth viendra avec l'industrialisation.
"""

import hmac
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles

from .access import AccessDenied
from .factory import open_gateway
from .service import TenantService
from .tools import TOOLS, ConfirmationRequired, Gateway, Tool

MIN_TOKEN_LENGTH = 24
# L'interface ne charge rien d'ailleurs et ne peut pas être encadrée par un autre site.
UI_HEADERS = {
    "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; "
    "style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'; "
    "form-action 'self'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}


def create_app(
    service: TenantService, tokens: Mapping[str, str], ui_dir: Path | None = None
) -> FastAPI:
    """`tokens` : jeton -> rôle ; `ui_dir` : interface construite, servie à la racine."""
    if any(len(token) < MIN_TOKEN_LENGTH for token in tokens):
        raise ValueError(f"un jeton doit compter au moins {MIN_TOKEN_LENGTH} caractères")
    gateways = {token: open_gateway(service, role, "api") for token, role in tokens.items()}
    app = FastAPI(
        title="Enterprise AI — EA-Predict",
        version="1.0",
        description="Prévision, anomalies et optimisation. Aucune action n'est appliquée "
        "aux systèmes de l'entreprise.",
    )
    bearer = HTTPBearer(auto_error=False)

    def gateway(
        credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    ) -> Gateway:
        given = credentials.credentials.encode() if credentials else b""
        for token, found in gateways.items():
            if hmac.compare_digest(given, token.encode()):
                return found
        raise HTTPException(401, "jeton absent ou invalide", {"WWW-Authenticate": "Bearer"})

    Authorized = Annotated[Gateway, Depends(gateway)]

    @app.get("/v1/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.middleware("http")
    async def protect(request: Request, call_next):
        response = await call_next(request)
        path = request.url.path
        if path.startswith("/v1/"):
            # Des chiffres d'entreprise ne doivent pas rester dans un cache.
            response.headers["Cache-Control"] = "no-store"
        elif not path.startswith(("/docs", "/redoc", "/openapi")):
            response.headers.update(UI_HEADERS)
        return response

    @app.get("/v1/context")
    def context(access: Authorized) -> dict:
        """Ce qu'il faut à une interface pour se présenter à l'utilisateur."""
        return {
            "tenant_id": service.tenant_id,
            "synthetic": service.synthetic,
            "role": access.role,
            "first_day": str(service.first_day.date()),
            "last_day": str(service.last_day.date()),
            "sites": sorted(service.source["site"]["site_id"]),
            "departments": sorted(service.source["department"]["department_id"]),
            "tools": [t.name for t in access.tools()],
        }

    @app.get("/v1/tools")
    def tools(access: Authorized) -> list[dict]:
        return [
            {"name": t.name, "description": t.description, "risk": t.risk} for t in access.tools()
        ]

    def add_route(tool: Tool) -> None:
        def endpoint(
            arguments: tool.args,  # type: ignore[name-defined]
            access: Authorized,
            x_confirm: Annotated[str | None, Header()] = None,
        ) -> dict:
            try:
                return access.call(
                    tool.name,
                    arguments.model_dump(mode="json", exclude_unset=True),
                    confirmed=x_confirm == "yes",
                )
            except AccessDenied as error:
                raise HTTPException(403, str(error)) from error
            except ConfirmationRequired as error:
                raise HTTPException(428, f"{error} (en-tête X-Confirm: yes)") from error
            except FileNotFoundError as error:
                raise HTTPException(409, str(error)) from error
            except ValueError as error:
                raise HTTPException(422, str(error)) from error

        app.post(
            f"/v1/{tool.name}", summary=tool.description, name=tool.name, operation_id=tool.name
        )(endpoint)

    for tool in TOOLS.values():
        add_route(tool)
    if ui_dir is not None:
        # Monté en dernier : les routes de l'API restent prioritaires.
        app.mount("/", StaticFiles(directory=ui_dir, html=True), name="ui")
    return app
