"""
Deterministic budget calculator tool.

Design note (this is the fix to the n8n version's main limitation):
The n8n agent's system prompt told the LLM to "calculate total area
yourself first" when given room dimensions, before calling the tool.
That re-introduces LLM arithmetic through the back door -- exactly what
the tool was meant to avoid.

Here, the tool itself accepts either a flat area OR a list of rooms
(length x width) and does ALL the arithmetic in Python. The LLM's job is
only to extract structured room data from the user's text, never to do
math on it.
"""

import json
from typing import List, Optional

from langchain_core.tools import tool
from pydantic import BaseModel, Field

PRICING = {
    "tostem windows": {"price": 650, "category": "Windows"},
    "tostem doors": {"price": 900, "category": "Doors"},
    "ultrafresh kitchen": {"price": 2200, "category": "Kitchen"},
    "mikasa engineered wood": {"price": 350, "category": "Flooring"},
    "mikasa laminate": {"price": 220, "category": "Flooring"},
    "welspun lvt": {"price": 180, "category": "Flooring"},
    "welspun spc": {"price": 200, "category": "Flooring"},
}


class Room(BaseModel):
    name: Optional[str] = Field(
        default=None, description="Room label, e.g. 'Living Room'"
    )
    length_ft: float
    width_ft: float


class BudgetInput(BaseModel):
    product: str = Field(
        description="One of: " + ", ".join(p.title() for p in PRICING)
    )
    area_sqft: Optional[float] = Field(
        default=None, description="Total area in sq ft, if already known as a single number"
    )
    rooms: Optional[List[Room]] = Field(
        default=None,
        description=(
            "List of rooms, each with length_ft and width_ft. Use this "
            "instead of area_sqft whenever the user gives room dimensions "
            "or multiple rooms -- the tool will sum the area itself."
        ),
    )
    include_wastage: bool = Field(
        default=True, description="Add a 5% wastage buffer to material cost"
    )


@tool("calculate_budget", args_schema=BudgetInput)
def calculate_budget(
    product: str,
    area_sqft: Optional[float] = None,
    rooms: Optional[List[dict]] = None,
    include_wastage: bool = True,
) -> str:
    """Calculate an approximate material budget for a Conatus product.

    Give EITHER area_sqft directly, OR a list of rooms with length_ft/width_ft
    (for multi-room jobs) -- never compute area or price math yourself, this
    tool does all arithmetic deterministically.
    """
    key = product.strip().lower()
    match = PRICING.get(key)
    if not match:
        return json.dumps(
            {
                "error": True,
                "message": f'No mock price found for "{product}". '
                f'Available products: {", ".join(p.title() for p in PRICING)}',
            }
        )

    total_area = 0.0
    room_breakdown = []

    if rooms:
        for r in rooms:
            length = r["length_ft"] if isinstance(r, dict) else r.length_ft
            width = r["width_ft"] if isinstance(r, dict) else r.width_ft
            name = (r.get("name") if isinstance(r, dict) else r.name) or "Room"
            area = length * width
            total_area += area
            room_breakdown.append({"room": name, "area_sqft": round(area, 2)})
    elif area_sqft:
        total_area = area_sqft
    else:
        return json.dumps(
            {"error": True, "message": "Provide either area_sqft or a list of rooms."}
        )

    material_cost = total_area * match["price"]
    wastage = material_cost * 0.05 if include_wastage else 0
    total = material_cost + wastage

    return json.dumps(
        {
            "product": product,
            "category": match["category"],
            "total_area_sqft": round(total_area, 2),
            "room_breakdown": room_breakdown or None,
            "mock_price_per_sqft": match["price"],
            "material_cost": round(material_cost),
            "wastage_included": include_wastage,
            "wastage_amount": round(wastage),
            "estimated_total": round(total),
            "disclaimer": "Mock average price for prototype demonstration -- not an actual quotation.",
        }
    )
