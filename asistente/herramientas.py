"""Manejo de errores común a las tools: el modelo recibe un texto "Error: ..." en vez de una excepción."""

from langchain_core.tools import BaseTool
from pydantic import ValidationError


def validation_message(exc: ValidationError) -> str:
    """Los argumentos que no cumplen el schema, en una línea que el modelo puede corregir."""
    problems = "; ".join(
        f"{'.'.join(str(part) for part in error['loc']) or 'argumentos'}: {error['msg']}"
        for error in exc.errors(include_url=False, include_input=False)
    )
    return f"Error: argumentos inválidos ({problems}). Volvé a llamar a la herramienta con valores válidos."


def answer_errors(tool: BaseTool) -> BaseTool:
    """Un ToolException o un ValidationError del schema vuelven al modelo como observación."""
    tool.handle_tool_error = True
    tool.handle_validation_error = validation_message
    return tool
