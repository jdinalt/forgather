"""Math endpoint: render LaTeX formulas to inline SVG.

``POST /api/math/render`` takes a batch of formulas (the webui collects
every formula on a page into one request) and returns one result per
formula, in order: ``{"svg": "<svg ...>"}`` or ``{"error": "..."}``. A
formula that fails never fails the request. See :mod:`..math_render`.
"""

from typing import List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from .. import math_render

router = APIRouter(tags=["math"])

#: Most formulas accepted in one request.
MAX_BATCH = 1000


class MathItem(BaseModel):
    tex: str
    display: bool = False


class MathRenderRequest(BaseModel):
    items: List[MathItem]


class MathResult(BaseModel):
    svg: Optional[str] = None
    error: Optional[str] = None


class MathRenderResponse(BaseModel):
    results: List[MathResult]


@router.post("/math/render", response_model=MathRenderResponse)
def render_math(req: MathRenderRequest) -> MathRenderResponse:
    if len(req.items) > MAX_BATCH:
        raise HTTPException(
            status_code=413,
            detail=f"{len(req.items)} formulas; the limit is {MAX_BATCH}",
        )
    results = []
    for item in req.items:
        r = math_render.render(item.tex, item.display)
        results.append(MathResult(svg=r.svg, error=r.error))
    return MathRenderResponse(results=results)
