
01.System Architecture


1.2 - Technology Stack
    . Frontend - React + TypeScript
    . Programming Language - Python 3.12
    . Backend - FastAPI
    . AI Frameworks - LangChain + LangGraph
    . Vector Database - Qdrant
    . Relational Database - PostgreSQL
    . Cache and temporary storage - Valkey
    . Local inference - Ollama
    . Containerization - Docker

    Additional Technology
    . PDF Parsing - Pymupdf
    . OCR - Tessract
    . Google Authentication - OAuth 2.0 / OpenID Connect
    . Monitoring - Prometheus
    . Visualization - Grafana
    . Unit testing - Pytest
    . Version Control - Git and GitHub

    AI Models
    . Generation - Qwen 2.5 3B
    . Embeddings - Nomic Embed Text
    . Reranking - MiniLM / BGE Reraker


1.3 - System Boundaries and Components

    ** System Boundaries:   . Web Application
                            . Backend API
                            . Ingestion engine
                            . RAG Engine
                            . Security and sessions
                            . Data Storage
                            . Evaluation engine
                            . Administration

    ** Internal Components :
                            . Web Application - User Interaction
                            . Backend API - Request management
                            . Authentication - User Identity
                            . Authorization - Access Control
                            . Document manager - File Lifecycle
                            . Ingestion engine - Document processing
                            . Retrival engine - evidence discovery
                            . Generation engine - Answer creation
                            . Verification engine - evidence checking
                            . conversation engine - chat and memory
                            . usage manager - quotes and limits
                            etc...


1.4 - Component Responsibilities

    ** Frontend application -   . render_chat_interface()
                                . upload_documents()
                                . display_streamed_response()
                                . display_citations()

    ** API Layer -  . validate_request()
                    . resolve_request_context()
                    . route_request()
                    . format_error_response()

    ** Authentication Modules - . register_user()
                                . authenticate_user()
                                . verify_password()
                                . create_session()
                                . revoke_session() 

    ** Authorization Methods -  . authorize_document_access()
                                . authorize_conversation_access()
                                . build_access_filter()

    ** Ingestion Engine -   . detect_document_type()
                            . extract_content()
                            . normalize_text()
                            . create_chunks()
                            . generate_embeddings()
                            . index_chunks()  


1.5 - Component Communication protocols

    A. RestAPI over HTTP/HTTPS : frontend send a request and backend process and return a json response


                  http request
                 -------------> 
        Frontend                Backend
                 <-------------
                  JSON response


    B. Direct Function Calling : because we are using moduler monolith, internal modules can compunicate 
                                 through python functions


    C. Message Queue : Message queues allow components to submit jobs rom backend execution

        Example : Document uploaded -> create a injection job -> publish job to queue -> process document


    D. Server Send Events(SSE) : SSE allows the server to continuesly send events to client over HTTP Connection


    Communication Path                          Protocal
    . Frontend -> Backend                       . HTTPS REST
    . Backend -> Frontend Streaming             . SSE- style HTTP streaming
    . Internal Python Modules                   . Direct Function Calls
    . Backend -> Background Workers             . Message Queues
    . Backend -> PostgreSQL                     . PostgreSQL Protocol
    . Backend -> Ollama                         . HTTP REST
    . Backend -> Google                         . HTTPS OAuth



1.6 - Synchronous and Asynchronous processing: for this project most of modules or functions are designed 

1.7 - Praposed Architecture:

                                        Guest / Registered User / Admin
                                                    |
                                                    |
                                            React + TypeScript
                                            (Web Application)
                                                    |
                                                    |(HTTP/SEE)
                                                    |
                                                Reverse Proxy
                                                    |
                                                    |
                    --------------------------------------------------------------------

                        Authentication      Authorization       Rate Limiting           

                        Documents           Conversations       Administration

                    --------------------------------------------------------------------
                                                    |
                                                    |
                                ----------------------------------------
                                |                                       |
                    1.7.1 - Ingestion Pipeline          1.7.2 - Advanced RAG Pipeline
                                |                                       |
                                |                                       |
                                -----------------------------------------
                                                    |
                                                    |
                                        Infrastructure and storage
                    -----------------------------------------------------------------------
                    PostgreSQL . Qdrant . Valkey . File Storage . Model runtime . job broker
                    -----------------------------------------------------------------------



                                    ---------------------------
                                    1.7.1 - Ingestion Pipeline
                                    ---------------------------

                                        Upload request
                                User submits one or two documents.
                                                |
                                                |
                                        Authentication and validation
                                Verify ownership, quotas, file type and size.
                                                |
                                                |
                                        Store original document
                                    Create metadata and ingestion job.
                                                |
                                                |
                                        Return acknowledgment
                                User sees document processing status.
                                                |
                                                |
                                        Background processing
                                Worker parses the document or performs OCR.
                                                |
                                                |
                                        Normalize and chunk
                                Preserve page, section and source information.
                                                |
                                                |
                                        Generate embeddings
                                Process chunks in controlled batches.
                                                |
                                                |
                                        Index document
                        Publish dense and sparse searchable representations.
                                                |
                                                |
                                        Document ready
                        Authorized queries can now retrieve its content.




                                    -----------------------------
                                    1.7.2 - Advanced RAG Pipeline
                                    -----------------------------


                                        Receive user question
                            Question, selected documents and Fast/Deep mode.
                                                |
                                                |
                                        Security and usage checks
                            Validate session, ownership, quotas and concurrency.
                                                |
                                                |
                                        Conversation context
                                Retrieve relevant conversation history.
                                                |
                                                |
                                        Query intelligence
                        Classify, rewrite or decompose the question when needed.
                                                |
                                                |
                                        Retrieval planning
                        Determine authorized knowledge scope and retrieval strategy.
                                                |
                                                |
                                        Hybrid retrieval
                                Perform dense and sparse search.
                                                |
                                                |
                                        Fusion and reranking
                            Combine results and prioritize relevant evidence.
                                                |
                                                |
                                        Context optimization
                            Remove redundancy and manage the token budget.
                                                |
                                                |
                                        Answer generation
                        Generate candidate claims using the available evidence.
                                                |
                                                |
                                        Evidence verification
                            Check claims, citations and evidence sufficiency.
                                                |
                                                |
                                        Verified streaming
                            Deliver approved answer segments and citations.
                                                |
                                                |
                                        Persistence and metrics
                            Save conversation state and operational statistics.


