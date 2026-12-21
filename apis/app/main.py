"""Start from the project folder: uv run uvicorn --app-dir apis app.main:app --reload
Then open http://127.0.0.1:8000/docs"""

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from .errors import ApiError
from .routers import reconstructions, scans

app = FastAPI(title="MRI reconstruction API", version="0.1.0")
app.include_router(scans.router, prefix="/api/v1")
app.include_router(reconstructions.router, prefix="/api/v1")


def reply(status, code, message):
    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status)


@app.exception_handler(ApiError)
def known_error(request: Request, error: ApiError):
    return reply(error.status, error.code, error.message)


@app.exception_handler(RequestValidationError)
def bad_input(request: Request, error: RequestValidationError):
    problems = [f"{'.'.join(str(p) for p in e['loc'][1:]) or 'body'}: {e['msg']}" for e in error.errors()]
    return reply(422, "INVALID_INPUT", "; ".join(problems))


@app.exception_handler(HTTPException)
def http_error(request: Request, error: HTTPException):
    return reply(error.status_code, "HTTP_ERROR", str(error.detail))


@app.exception_handler(Exception)
def unexpected(request: Request, error: Exception):
    return reply(500, "SERVER_ERROR", "Something went wrong on our side.")
