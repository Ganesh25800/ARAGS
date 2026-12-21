from time import perf_counter

import structlog

from core.config import get_settings

from infrastructure.vectorstore.qdrant_client import (
    get_qdrant_client,
)

from modules.indexing.indexing_validator import (
    validate_indexing_input,
)

from modules.indexing.document_identifier import (
    create_document_identity,
)

from modules.indexing.embedding_processor import (
    process_embeddings,
)

from modules.indexing.embedding_validator import (
    validate_embeddings,
)

from modules.indexing.payload_builder import (
    build_payloads,
)

from modules.indexing.point_builder import (
    build_qdrant_points,
)

from modules.indexing.vector_indexer import (
    COLLECTION_NAME,
    validate_collection,
    upsert_points,
    activate_document,
    rollback_document,
)

from modules.indexing.indexing_verifier import (
    verify_document_indexing,
    verify_document_activation,
)


logger = structlog.get_logger(__name__)


INDEXING_VERSION = "1.0"


class IndexingPipelineError(RuntimeError):

    def __init__(
        self,
        stage: str,
        message: str,
    ):

        self.stage = stage

        super().__init__(
            f"Indexing stage '{stage}' failed: {message}"
        )


def run_indexing_stage(
    stage_name,
    operation,
    performance,
    *args,
    **kwargs,
):

    start_time = perf_counter()

    logger.info(
        "indexing_stage_started",
        stage=stage_name,
        version=INDEXING_VERSION,
    )

    try:

        result = operation(
            *args,
            **kwargs,
        )

    except Exception as error:

        elapsed_ms = round(
            (perf_counter() - start_time) * 1000,
            2,
        )

        performance[
            f"{stage_name}_ms"
        ] = elapsed_ms

        logger.error(
            "indexing_stage_failed",
            stage=stage_name,
            error_type=type(error).__name__,
            processing_time_ms=elapsed_ms,
        )

        raise IndexingPipelineError(
            stage_name,
            type(error).__name__,
        ) from error

    elapsed_ms = round(
        (perf_counter() - start_time) * 1000,
        2,
    )

    performance[
        f"{stage_name}_ms"
    ] = elapsed_ms

    logger.info(
        "indexing_stage_completed",
        stage=stage_name,
        processing_time_ms=elapsed_ms,
    )

    return result


def start_indexing_pipeline(
    chunked_data: dict,
    user_type: str,
    user_id: str | None = None,
    session_id: str | None = None,
    session_expires_at: str | None = None,
) -> dict:
    """
    Public entry point for the ARAGS indexing pipeline.

    Receives:
        Complete ingestion dictionary and ownership details.

    Performs:
        Validation, document identification, embedding
        generation, payload construction, Qdrant insertion,
        verification and activation.

    Returns:
        JSON-compatible indexing summary.
    """

    pipeline_start = perf_counter()

    settings = get_settings()

    performance = {}

    document_identity = None

    client = None

    insertion_started = False

    try:

        # ======================================
        # Stage 1: Input validation
        # ======================================

        input_validation = run_indexing_stage(
            "input_validation",
            validate_indexing_input,
            performance,
            chunked_data=chunked_data,
            user_type=user_type,
            user_id=user_id,
            session_id=session_id,
        )

        chunks = chunked_data["chunks"]


        # ======================================
        # Stage 2: Qdrant connection
        # ======================================

        client = run_indexing_stage(
            "qdrant_connection",
            get_qdrant_client,
            performance,
        )


        # ======================================
        # Stage 3: Collection validation
        # ======================================

        run_indexing_stage(
            "collection_validation",
            validate_collection,
            performance,
            client=client,
            expected_dimensions=settings.embedding_dimensions,
            collection_name=COLLECTION_NAME,
        )


        # ======================================
        # Stage 4: Document identification
        # ======================================

        document_identity = run_indexing_stage(
            "document_identification",
            create_document_identity,
            performance,
            chunked_data=chunked_data,
            user_type=user_type,
            user_id=user_id,
            session_id=session_id,
            session_expires_at=session_expires_at,
        )


        # ======================================
        # Stage 5: Embedding generation
        # ======================================

        embedding_result = run_indexing_stage(
            "embedding_generation",
            process_embeddings,
            performance,
            chunks,
        )


        # ======================================
        # Stage 6: Embedding validation
        # ======================================

        embedding_validation = run_indexing_stage(
            "embedding_validation",
            validate_embeddings,
            performance,
            embedding_result=embedding_result,
            expected_count=len(chunks),
            expected_dimensions=settings.embedding_dimensions,
        )


        # ======================================
        # Stage 7: Payload construction
        # ======================================

        payloads = run_indexing_stage(
            "payload_construction",
            build_payloads,
            performance,
            chunks=chunks,
            document_identity=document_identity,
        )


        # ======================================
        # Stage 8: Qdrant point construction
        # ======================================

        points = run_indexing_stage(
            "point_construction",
            build_qdrant_points,
            performance,
            chunks=chunks,
            payloads=payloads,
            embedding_result=embedding_result,
            document_identity=document_identity,
        )

        del payloads

        del embedding_result


        # ======================================
        # Stage 9: Batch indexing
        # ======================================

        insertion_started = True

        indexing_result = run_indexing_stage(
            "vector_indexing",
            upsert_points,
            performance,
            client=client,
            points=points,
            collection_name=COLLECTION_NAME,
        )


        # ======================================
        # Stage 10: Indexing verification
        # ======================================

        verification_result = run_indexing_stage(
            "indexing_verification",
            verify_document_indexing,
            performance,
            client=client,
            points=points,
            document_identity=document_identity,
            expected_dimensions=settings.embedding_dimensions,
            collection_name=COLLECTION_NAME,
            expected_status="staging",
        )


        # ======================================
        # Stage 11: Document activation
        # ======================================

        run_indexing_stage(
            "document_activation",
            activate_document,
            performance,
            client=client,
            document_identity=document_identity,
            collection_name=COLLECTION_NAME,
        )


        # ======================================
        # Stage 12: Activation verification
        # ======================================

        activation_result = run_indexing_stage(
            "activation_verification",
            verify_document_activation,
            performance,
            client=client,
            document_identity=document_identity,
            expected_count=len(points),
            collection_name=COLLECTION_NAME,
        )


        # ======================================
        # Stage 13: Final indexing result
        # ======================================

        performance[
            "total_processing_time_ms"
        ] = round(
            (perf_counter() - pipeline_start) * 1000,
            2,
        )

        final_result = {

            "indexing_version": INDEXING_VERSION,

            "status": "completed",

            "collection_name": COLLECTION_NAME,

            "document_id": (
                document_identity["document_id"]
            ),

            "indexing_id": (
                document_identity["indexing_id"]
            ),

            "document_name": (
                document_identity["document_name"]
            ),

            "document_checksum": (
                document_identity["document_checksum"]
            ),

            "document_version": (
                document_identity["document_version"]
            ),

            "user_type": user_type,

            "user_id": user_id,

            "session_id": (
                document_identity["session_id"]
            ),

            "created_at": (
                document_identity["created_at"]
            ),

            "expires_at": (
                document_identity["expires_at"]
            ),

            "total_chunks": len(chunks),

            "indexed_points": (
                indexing_result["indexed_points"]
            ),

            "embedding_model": settings.embedding_model,

            "embedding_dimensions": (
                settings.embedding_dimensions
            ),

            "quality_status": (
                input_validation["quality_status"]
            ),

            "input_validation": input_validation,

            "embedding_validation": embedding_validation,

            "indexing_summary": indexing_result,

            "verification": verification_result,

            "activation": activation_result,

            "performance": performance,
        }

        logger.info(
            "indexing_pipeline_completed",
            document_id=final_result["document_id"],
            total_chunks=final_result["total_chunks"],
            indexed_points=final_result["indexed_points"],
            total_processing_time_ms=performance[
                "total_processing_time_ms"
            ],
        )

        return final_result

    except Exception:

        if (
            insertion_started
            and client is not None
            and document_identity is not None
        ):

            try:

                rollback_document(
                    client=client,
                    document_identity=document_identity,
                    collection_name=COLLECTION_NAME,
                )

            except Exception as rollback_error:

                logger.error(
                    "indexing_rollback_failed",
                    document_id=document_identity[
                        "document_id"
                    ],
                    error_type=type(rollback_error).__name__,
                )

        raise