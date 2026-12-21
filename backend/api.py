import hashlib
import shutil
import tempfile

from pathlib import Path

import redis
import structlog

from fastapi import (
    FastAPI,
    Request,
    Response,
    HTTPException,
    UploadFile,
    File,
    Form
)
import asyncio

from contextlib import (
    asynccontextmanager,
    suppress
)

from modules.usage.rate_limiter import (
    admit_request,
    release_request,
    SESSION_TIMEOUT
)

from workers.session_cleanup_worker import (
    start_session_cleanup_worker
)

from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from core.config import get_settings

from infrastructure.cache.redis_client import (
    get_redis_client
)

from modules.sessions.session_manager import (
    create_guest_session
)

from modules.modules_main import (
    execuite_task
)


# ==================================================
# APPLICATION CONFIGURATION
# ==================================================

settings = get_settings()

logger = structlog.get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

FRONTEND_PATH = PROJECT_ROOT / "frontend"

SUPPORTED_FILE_TYPES = {".pdf", ".txt"}

MAX_FILES_PER_UPLOAD = 2

MAX_FILE_SIZE = 65 * 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):

    cleanup_task = asyncio.create_task(
        start_session_cleanup_worker()
    )

    try:

        yield

    finally:

        cleanup_task.cancel()

        with suppress(asyncio.CancelledError):

            await cleanup_task

# ==================================================
# FASTAPI APPLICATION
# ==================================================

app = FastAPI(
    title="ARAGS",
    description="Advanced Retrieval-Augmented Generation System",
    version="1.0.0",
    lifespan = lifespan
)

app.mount(
    "/static",
    StaticFiles(directory=str(FRONTEND_PATH)),
    name="static"
)


# ==================================================
# FRONTEND
# ==================================================

@app.get("/")
def serve_frontend():

    return FileResponse(
        FRONTEND_PATH / "index.html"
    )


# ==================================================
# HEALTH ENDPOINT
# ==================================================

@app.get("/api/health")
def health_check():

    return {
        "application": "ARAGS",
        "status": "healthy"
    }


# ==================================================
# CREATE GUEST SESSION
# ==================================================

@app.post("/api/session/start", status_code=201)
def start_guest_session(response: Response):

    try:

        result = create_guest_session()

    except redis.RedisError:

        raise HTTPException(
            status_code=503,
            detail="Unable to create guest session."
        )

    session = result["session"]

    session_token = result["session_token"]

    response.set_cookie(
        key="arags_session",
        value=session_token,
        httponly=True,
        secure=False,
        samesite="lax",
        max_age=settings.session_inactivity_seconds,
        path="/"
    )

    return {
        "status": "success",
        "user_id": session["user_id"],
        "expires_at": session["expires_at"],
        "inactivity_timeout": (
            settings.session_inactivity_seconds
        )
    }


# ==================================================
# IDENTIFY USER
# ==================================================

def identify_user(request: Request) -> str:

    session_token = request.cookies.get(
        "arags_session"
    )

    if not session_token:

        raise HTTPException(
            status_code=401,
            detail="Session not found."
        )

    token_hash = hashlib.sha256(
        session_token.encode("utf-8")
    ).hexdigest()

    try:

        client = get_redis_client()

        user_id = client.get(
            f"arags:token:{token_hash}"
        )

        if not user_id:

            raise HTTPException(
                status_code=401,
                detail="Session expired."
            )

        session_exists = client.exists(
            f"arags:session:{user_id}"
        )

        if not session_exists:

            raise HTTPException(
                status_code=401,
                detail="Session expired."
            )

    except redis.RedisError:

        raise HTTPException(
            status_code=503,
            detail="Session service unavailable."
        )

    return user_id


# ==================================================
# IDENTIFY REQUEST TYPE
# ==================================================

def identify_request_type(
    query: str,
    files: list[UploadFile]
) -> str:

    has_query = bool(query.strip())

    has_documents = bool(files)

    if has_query and has_documents:

        return "document+question"

    elif has_documents:

        return "document"

    elif has_query:

        return "question"

    raise HTTPException(
        status_code=400,
        detail="A question or document is required."
    )


# ==================================================
# IDENTIFY FILE TYPE
# ==================================================

def identify_file_type(file: UploadFile) -> str:

    extension = Path(
        file.filename or ""
    ).suffix.lower()

    if extension not in SUPPORTED_FILE_TYPES:

        raise HTTPException(
            status_code=400,
            detail="Only PDF and TXT files are supported."
        )

    return extension.lstrip(".")


# ==================================================
# PREPARE TEMPORARY DOCUMENTS
# ==================================================

def prepare_uploaded_documents(
    files: list[UploadFile],
    temporary_directory: str
) -> list[dict]:

    if len(files) > MAX_FILES_PER_UPLOAD:

        raise HTTPException(
            status_code=400,
            detail="Maximum 2 documents per upload."
        )

    documents = []

    for index, file in enumerate(files):

        file_type = identify_file_type(file)

        # TXT ingestion is not implemented yet.

        if file_type == "txt":

            raise HTTPException(
                status_code=501,
                detail="TXT ingestion is not available yet."
            )

        # Remove directory components from filename.

        file_name = Path(
            (file.filename or "").replace("\\", "/")
        ).name

        if not file_name:

            raise HTTPException(
                status_code=400,
                detail="Invalid file name."
            )

        # Check uploaded file size.

        file.file.seek(0, 2)

        file_size = file.file.tell()

        file.file.seek(0)

        if file_size == 0:

            raise HTTPException(
                status_code=400,
                detail="Empty documents are not supported."
            )

        if file_size > MAX_FILE_SIZE:

            raise HTTPException(
                status_code=413,
                detail="Maximum document size is 65 MB."
            )

        # Create a separate directory for each file.

        document_directory = (
            Path(temporary_directory) / str(index)
        )

        document_directory.mkdir(
            parents=True,
            exist_ok=True
        )

        file_path = document_directory / file_name

        # Copy uploaded file to temporary storage.

        with file_path.open("xb") as destination:

            shutil.copyfileobj(
                file.file,
                destination
            )

        documents.append({
            "file_name": file_name,
            "file_type": file_type,
            "file_path": str(file_path),
            "file_size_bytes": file_size
        })

    return documents


# ==================================================
# CHAT ENDPOINT
# ==================================================
@app.post("/api/chat")
def chat(
    request: Request,
    response: Response,
    query: str = Form(default=""),
    files: list[UploadFile] = File(default=[])
):

    user_id = None
    admission = None

    try:

        # ------------------------------------------
        # Stage 1: Authenticate guest
        # ------------------------------------------

        user_id = identify_user(request)

        session_token = request.cookies.get(
            "arags_session"
        )

        query = query.strip()

        request_type = identify_request_type(
            query,
            files
        )

        # ------------------------------------------
        # Stage 2: Validate uploaded documents
        # ------------------------------------------

        with tempfile.TemporaryDirectory(
            prefix="arags_upload_"
        ) as temporary_directory:

            documents = prepare_uploaded_documents(
                files,
                temporary_directory
            )

            # --------------------------------------
            # Stage 3: Atomic request admission
            # --------------------------------------

            admission = admit_request(
                user_id=user_id,
                session_token=session_token,
                incoming_documents=len(documents)
            )

            # --------------------------------------
            # Stage 4: Refresh session cookie
            # --------------------------------------

            response.set_cookie(
                key="arags_session",
                value=session_token,
                httponly=True,
                secure=False,
                samesite="lax",
                max_age=SESSION_TIMEOUT,
                path="/"
            )

            # --------------------------------------
            # Stage 5: Prepare task
            # --------------------------------------

            task = {
                "task": request_type,
                "user_id": user_id,
                "question": query,
                "documents": documents
            }

            logger.info(
                "chat_request_started",
                user_id=user_id,
                request_type=request_type,
                remaining_requests=(
                    admission["remaining_requests"]
                )
            )

            # --------------------------------------
            # Stage 6: Execute pipeline
            # --------------------------------------

            result = execuite_task(task)

        # Temporary upload directory is now removed.

        logger.info(
            "chat_request_completed",
            user_id=user_id,
            request_type=request_type
        )

        # ------------------------------------------
        # Stage 7: Return response
        # ------------------------------------------

        return {
            "status": "success",
            "user_id": user_id,
            "task": request_type,
            "result": result,
            "usage": {
                "remaining_requests": (
                    admission["remaining_requests"]
                ),
                "expires_at": (
                    admission["expires_at"]
                )
            }
        }

    except HTTPException:

        raise

    except Exception as error:

        logger.error(
            "chat_request_failed",
            user_id=user_id,
            error_type=type(error).__name__
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to process the request."
        )

    finally:

        # Always release the processing lock.

        try:

            if admission is not None:

                release_request(
                    user_id=user_id,
                    request_id=admission["request_id"]
                )

        finally:

            for file in files:

                file.file.close()