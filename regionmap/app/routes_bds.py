"""HTTP routes for Bedrock Dedicated Server installation and updates."""

import asyncio

from fastapi import HTTPException, Request

from ..bds import installer


def register(app, A, cfg, bds, worlds):
    deps = [A]

    @app.get("/api/bds/updates", dependencies=deps)
    async def bds_updates():
        try:
            return await asyncio.to_thread(installer.check, bds.status().get("version"))
        except Exception as ex:
            raise HTTPException(502, f"更新の確認に失敗しました: {ex}")

    @app.post("/api/bds/install", dependencies=deps)
    async def bds_install(request: Request):
        body = await request.json()
        if not body.get("accept_eula"):
            raise HTTPException(400, "Minecraft EULA とプライバシーポリシーへの同意が必要です")
        try:
            return await asyncio.to_thread(installer.install_or_update, cfg, bds, worlds)
        except Exception as ex:
            raise HTTPException(500, f"インストール / 更新に失敗しました: {ex}")
