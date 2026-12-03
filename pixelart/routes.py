"""HTTP route for the model picker: which release files are downloaded."""

from aiohttp import web
from server import PromptServer

from .picker import rows


@PromptServer.instance.routes.get("/pixel_art/models")
async def models(request):
    return web.json_response({"rows": rows()})
