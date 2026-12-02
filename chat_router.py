
import logging
import base64
import os
import json

from io import BytesIO, StringIO
from uuid import uuid4
from typing import Optional, Dict

import pandas as pd

from fastapi import (
    APIRouter,
    HTTPException,
    UploadFile,
    File,
    Form
)

from pypdf import PdfReader

from app.services.ai_service import (
    generate_reply,
    generate_image_reply,
    generate_document_reply
)


logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["Institute360 Chat"])


# =========================================================
# CONFIGURATION
# =========================================================

MAX_FILE_SIZE = 10 * 1024 * 1024

MAX_DOCUMENT_CHARS = 30000
MAX_INSTRUCTIONS_CHARS = 5000
MAX_PDF_PAGES = 200
MAX_CSV_ANALYSIS_CHARS = 10000

TEXT_EXTENSIONS = {
    ".txt",
    ".md",
    ".csv",
    ".json",
    ".py",
    ".html",
    ".css",
    ".js",
    ".xml",
    ".yaml",
    ".yml"
}

IMAGE_MIME_TYPES = {
    "image/jpeg",
    "image/png",
    "image/webp"
}


# =========================================================
# SESSION STORAGE
# =========================================================

document_contexts: Dict[str, str] = {}

csv_contexts: Dict[str, str] = {}

csv_dataframes: Dict[str, pd.DataFrame] = {}

session_instructions: Dict[str, str] = {}


# =========================================================
# INSTRUCTIONS
# =========================================================

def build_instructions(
    assistant_instructions: Optional[str],
    project_instructions: Optional[str]
) -> str:

    parts = []

    if assistant_instructions:
        parts.append(
            "ASSISTANT INSTRUCTIONS:\n" +
            assistant_instructions[:MAX_INSTRUCTIONS_CHARS]
        )

    if project_instructions:
        parts.append(
            "PROJECT INSTRUCTIONS:\n" +
            project_instructions[:MAX_INSTRUCTIONS_CHARS]
        )

    return "\n\n".join(parts)


def build_ai_message(
    message: str,
    instructions: str
) -> str:

    if not instructions:
        return message

    return (
        instructions +
        "\n\nUSER QUESTION:\n" +
        message
    )


# =========================================================
# FILE READING
# =========================================================

async def read_upload(file: UploadFile) -> bytes:

    content = await file.read()

    if not content:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty."
        )

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File size exceeds the 10 MB limit."
        )

    return content


# =========================================================
# CSV LOADING
# =========================================================

def load_csv(content: bytes) -> pd.DataFrame:

    try:

        text = content.decode("utf-8-sig")

        df = pd.read_csv(
            StringIO(text),
            encoding_errors="replace"
        )

        if df.empty:
            raise HTTPException(
                status_code=400,
                detail="The CSV file contains no data."
            )

        if len(df.columns) == 0:
            raise HTTPException(
                status_code=400,
                detail="No columns were found in the CSV file."
            )

        # Remove accidental spaces from column names.
        df.columns = [
            str(column).strip()
            for column in df.columns
        ]

        return df

    except HTTPException:
        raise

    except Exception as error:

        logger.exception("CSV loading failed")

        raise HTTPException(
            status_code=400,
            detail=f"Unable to read CSV file: {str(error)}"
        )


# =========================================================
# CSV ANALYSIS
# =========================================================

def analyze_csv(
    content: bytes,
    df: Optional[pd.DataFrame] = None
) -> str:

    if df is None:
        df = load_csv(content)

    lines = []

    lines.append("CSV DATASET SUMMARY")
    lines.append("===================")

    lines.append(f"Number of rows: {len(df)}")
    lines.append(f"Number of columns: {len(df.columns)}")

    lines.append("\nCOLUMN INFORMATION")

    for column in df.columns:

        lines.append(
            f"- {column}: {df[column].dtype}"
        )

    lines.append("\nMISSING VALUES")

    missing = df.isnull().sum()

    for column, count in missing.items():

        lines.append(
            f"- {column}: {count}"
        )

    lines.append("\nNUMERICAL SUMMARY")

    try:

        numeric = df.select_dtypes(include="number")

        if not numeric.empty:

            lines.append(
                numeric.describe().to_string()
            )

        else:

            lines.append("No numerical columns found.")

    except Exception as error:

        logger.warning(
            "Numerical summary failed: %s",
            error
        )

    lines.append("\nSAMPLE RECORDS")

    lines.append(
        df.head(10).to_string(index=False)
    )

    return "\n".join(lines)


# =========================================================
# CSV CONTEXT BUILDER
# =========================================================

def build_csv_context(df: pd.DataFrame) -> str:

    analysis = analyze_csv(b"", df)

    parts = [
        "UPLOADED CSV DOCUMENT",
        "",
        analysis[:MAX_CSV_ANALYSIS_CHARS],
        "",
        "ACTUAL CSV DATA:",
        "Use the following actual records to answer questions.",
        "",
        ",".join(str(column) for column in df.columns),
        ""
    ]

    context = "\n".join(parts)

    for index in range(len(df)):

        row_text = df.iloc[[index]].to_csv(
            index=False,
            header=False,
            lineterminator="\n"
        )

        if len(context) + len(row_text) > MAX_DOCUMENT_CHARS:

            context += (
                "\nCSV DATA TRUNCATED: Not all records "
                "were supplied to the AI."
            )

            break

        context += row_text

    return context


# =========================================================
# CSV DETERMINISTIC QUESTION ANSWERING
# =========================================================

def answer_csv_question(
    message: str,
    csv_context: str,
    df: Optional[pd.DataFrame] = None
) -> str:

    question = message.lower()

    asks_highest = any(
        word in question
        for word in [
            "highest",
            "maximum",
            "max",
            "top",
            "best",
            "largest",
            "greatest"
        ]
    )

    asks_lowest = any(
        word in question
        for word in [
            "lowest",
            "minimum",
            "min",
            "smallest",
            "least"
        ]
    )

    # -----------------------------------------------------
    # DIRECT CALCULATION FOR HIGHEST / LOWEST QUESTIONS
    # -----------------------------------------------------

    if df is not None and (asks_highest or asks_lowest):

        numeric_columns = []

        for column in df.columns:

            values = pd.to_numeric(
                df[column],
                errors="coerce"
            )

            if values.notna().any():

                numeric_columns.append(column)

        if not numeric_columns:

            return (
                "The uploaded CSV does not contain "
                "valid numerical data."
            )

        # Find columns related to scores.
        score_columns = [
            column
            for column in numeric_columns
            if "score" in str(column).lower()
        ]

        # Prefer final_score when available.
        if score_columns:

            final_score_columns = [
                column
                for column in score_columns
                if "final" in str(column).lower()
            ]

            target_column = (
                final_score_columns[0]
                if final_score_columns
                else score_columns[0]
            )

        else:

            target_column = numeric_columns[0]

        numeric_values = pd.to_numeric(
            df[target_column],
            errors="coerce"
        )

        valid_values = numeric_values.dropna()

        if valid_values.empty:

            return (
                f"No valid numerical values were found "
                f"in the column '{target_column}'."
            )

        # Calculate the exact result.
        if asks_highest:

            target_value = valid_values.max()

            matching_rows = df.loc[
                numeric_values == target_value
            ]

            heading = "Highest"

        else:

            target_value = valid_values.min()

            matching_rows = df.loc[
                numeric_values == target_value
            ]

            heading = "Lowest"

        # Identify student or record ID columns.
        id_columns = [
            column
            for column in df.columns
            if str(column).lower().strip() in [
                "student_id",
                "student id",
                "studentid",
                "id",
                "roll_no",
                "roll_number",
                "registration_number"
            ]
        ]

        if id_columns:

            display_columns = [
                id_columns[0],
                target_column
            ]

        else:

            display_columns = [
                target_column
            ]

        result_table = matching_rows[
            display_columns
        ].to_string(index=False)

        return (
            f"{heading} score: {target_value}\n\n"
            f"Student(s) with the "
            f"{heading.lower()} score:\n"
            f"{result_table}\n\n"
            f"Calculated directly from the CSV column "
            f"'{target_column}'."
        )

    # -----------------------------------------------------
    # OTHER CSV QUESTIONS: AI-BASED ANSWERING
    # -----------------------------------------------------

    prompt = f"""
You are Institute360, an intelligent data-analysis assistant.

Answer the user's question using ONLY the CSV data supplied below.

IMPORTANT RULES:

1. Examine the actual CSV records.
2. Do not invent student names, scores, or values.
3. Compare numerical values carefully.
4. If requested information is missing, say so.
5. If multiple records have the same result, mention all of them.
6. Give a clear answer in simple English.
7. Do not introduce unrelated information.

CSV DATA:

{csv_context}

USER QUESTION:

{message}

ANSWER:
"""

    return generate_document_reply(
        "Answer the question using the supplied CSV data.",
        prompt[:MAX_DOCUMENT_CHARS]
    )


# =========================================================
# PDF EXTRACTION
# =========================================================

def extract_pdf_text(content: bytes) -> str:

    try:

        reader = PdfReader(BytesIO(content))

        if reader.is_encrypted:

            try:
                reader.decrypt("")

            except Exception:

                raise HTTPException(
                    status_code=400,
                    detail="The PDF is password protected."
                )

        total_pages = len(reader.pages)

        if total_pages == 0:

            raise HTTPException(
                status_code=400,
                detail="The PDF contains no pages."
            )

        if total_pages > MAX_PDF_PAGES:

            raise HTTPException(
                status_code=400,
                detail=f"PDF exceeds the {MAX_PDF_PAGES}-page limit."
            )

        extracted_pages = []

        for page_number, page in enumerate(
            reader.pages,
            start=1
        ):

            try:

                page_text = page.extract_text() or ""

                if page_text.strip():

                    extracted_pages.append(
                        f"\n--- PAGE {page_number} ---\n"
                        f"{page_text}"
                    )

            except Exception as error:

                logger.warning(
                    "Could not extract PDF page %s: %s",
                    page_number,
                    error
                )

        extracted_text = "\n".join(
            extracted_pages
        ).strip()

        if not extracted_text:

            raise HTTPException(
                status_code=400,
                detail=(
                    "No readable text was extracted from the PDF. "
                    "The document may contain scanned images."
                )
            )

        return extracted_text[:MAX_DOCUMENT_CHARS]

    except HTTPException:
        raise

    except Exception as error:

        logger.exception("PDF extraction failed")

        raise HTTPException(
            status_code=400,
            detail=f"Unable to extract PDF text: {str(error)}"
        )


# =========================================================
# TEXT DOCUMENT EXTRACTION
# =========================================================

def extract_text_document(
    content: bytes,
    filename: str
) -> str:

    extension = os.path.splitext(filename)[1].lower()

    try:

        if extension == ".csv":

            df = load_csv(content)

            return build_csv_context(df)

        text = content.decode(
            "utf-8-sig",
            errors="replace"
        )

        if not text.strip():

            raise HTTPException(
                status_code=400,
                detail="The document contains no readable text."
            )

        if extension == ".json":

            try:

                parsed = json.loads(text)

                text = json.dumps(
                    parsed,
                    indent=2,
                    ensure_ascii=False
                )

            except json.JSONDecodeError:

                logger.warning(
                    "JSON formatting failed for %s",
                    filename
                )

        return text[:MAX_DOCUMENT_CHARS]

    except HTTPException:
        raise

    except Exception as error:

        logger.exception("Document extraction failed")

        raise HTTPException(
            status_code=400,
            detail=f"Unable to read document: {str(error)}"
        )


# =========================================================
# SESSION MANAGEMENT
# =========================================================

def clear_document_context(session_id: str):

    document_contexts.pop(session_id, None)

    csv_contexts.pop(session_id, None)

    csv_dataframes.pop(session_id, None)


# =========================================================
# CHAT ENDPOINT
# =========================================================

@router.post("/chat")
async def chat(

    message: str = Form(""),

    session_id: Optional[str] = Form(None),

    image: Optional[UploadFile] = File(None),

    document: Optional[UploadFile] = File(None),

    assistant_instructions: Optional[str] = Form(None),

    project_instructions: Optional[str] = Form(None)

):

    try:

        # -------------------------------------------------
        # SESSION MANAGEMENT
        # -------------------------------------------------

        if not session_id:

            session_id = str(uuid4())

        instructions = build_instructions(
            assistant_instructions,
            project_instructions
        )

        if instructions:

            session_instructions[session_id] = instructions

        else:

            instructions = session_instructions.get(
                session_id,
                ""
            )

        user_message = (message or "").strip()

        if not user_message and not image and not document:

            raise HTTPException(
                status_code=400,
                detail="Please enter a question or upload a file."
            )

        logger.info(
            "Processing request for session %s",
            session_id
        )

        # -------------------------------------------------
        # IMAGE PROCESSING
        # -------------------------------------------------

        if image:

            if image.content_type not in IMAGE_MIME_TYPES:

                raise HTTPException(
                    status_code=400,
                    detail="Only JPG, PNG, and WEBP images are supported."
                )

            image_content = await read_upload(image)

            image_base64 = base64.b64encode(
                image_content
            ).decode("utf-8")

            image_question = user_message or (
                "Describe this image and explain its important details."
            )

            final_message = build_ai_message(
                image_question,
                instructions
            )

            reply = generate_image_reply(
                final_message,
                image_base64
            )

            return {
                "reply": reply,
                "session_id": session_id,
                "success": True
            }

        # -------------------------------------------------
        # DOCUMENT PROCESSING
        # -------------------------------------------------

        if document:

            filename = document.filename or "uploaded_file"

            extension = os.path.splitext(
                filename
            )[1].lower()

            if (
                extension not in TEXT_EXTENSIONS
                and extension != ".pdf"
            ):

                raise HTTPException(
                    status_code=400,
                    detail="Unsupported document format."
                )

            content = await read_upload(document)

            # ---------------------------------------------
            # PDF PROCESSING
            # ---------------------------------------------

            if extension == ".pdf":

                extracted_text = extract_pdf_text(
                    content
                )

                document_contexts[session_id] = extracted_text

                csv_contexts.pop(session_id, None)

                csv_dataframes.pop(session_id, None)

                document_prompt = f"""
You are Institute360, an intelligent question-answering assistant.

Answer the user's question using the supplied PDF text.

STRICT GROUNDING RULES:

1. Use only information explicitly supported by the PDF.
2. Do not mix unrelated subjects or datasets.
3. Do not invent findings, conclusions, statistics, or facts.
4. Clearly distinguish documented findings from your interpretation.
5. If the PDF does not contain the requested information, say:
   "This information is not explicitly stated in the provided PDF."
6. If the extracted text is incomplete, explain the limitation.
7. Use simple, clear English.

PDF CONTENT:

{extracted_text}

USER QUESTION:

{user_message or "Summarize this PDF and list its important points."}

ANSWER:
"""

                final_message = build_ai_message(
                    "Answer the question using only the supplied PDF content.",
                    instructions
                )

                reply = generate_document_reply(
                    final_message,
                    document_prompt[:MAX_DOCUMENT_CHARS]
                )

                return {
                    "reply": reply,
                    "session_id": session_id,
                    "success": True
                }

            # ---------------------------------------------
            # CSV PROCESSING
            # ---------------------------------------------

            if extension == ".csv":

                df = load_csv(content)

                csv_context = build_csv_context(df)

                csv_contexts[session_id] = csv_context

                csv_dataframes[session_id] = df

                document_contexts.pop(session_id, None)

                csv_question = user_message or (
                    "Analyze this CSV file and explain its important information."
                )

                reply = answer_csv_question(
                    csv_question,
                    csv_context,
                    df
                )

                return {
                    "reply": reply,
                    "session_id": session_id,
                    "success": True
                }

            # ---------------------------------------------
            # TEXT / JSON / CODE DOCUMENT PROCESSING
            # ---------------------------------------------

            extracted_text = extract_text_document(
                content,
                filename
            )

            document_contexts[session_id] = extracted_text

            csv_contexts.pop(session_id, None)

            csv_dataframes.pop(session_id, None)

            document_prompt = f"""
You are Institute360, an intelligent document assistant.

Answer using only the supplied document.

Do not invent information.
If an answer is not present, clearly say that it is not stated in the document.

DOCUMENT:

{extracted_text}

USER QUESTION:

{user_message or "Summarize this document and explain its important points."}
"""

            final_message = build_ai_message(
                "Answer using the supplied document.",
                instructions
            )

            reply = generate_document_reply(
                final_message,
                document_prompt[:MAX_DOCUMENT_CHARS]
            )

            return {
                "reply": reply,
                "session_id": session_id,
                "success": True
            }

        # -------------------------------------------------
        # CSV FOLLOW-UP QUESTIONS
        # -------------------------------------------------

        if session_id in csv_contexts:

            reply = answer_csv_question(
                user_message,
                csv_contexts[session_id],
                csv_dataframes.get(session_id)
            )

            return {
                "reply": reply,
                "session_id": session_id,
                "success": True
            }

        # -------------------------------------------------
        # PDF / DOCUMENT FOLLOW-UP QUESTIONS
        # -------------------------------------------------

        if session_id in document_contexts:

            document_text = document_contexts[session_id]

            document_prompt = f"""
You are Institute360, an intelligent question-answering assistant.

Answer using only the following document content.

Do not invent information.
Do not introduce unrelated topics.
If the answer is not present, clearly say so.

DOCUMENT:

{document_text}

USER QUESTION:

{user_message}
"""

            final_message = build_ai_message(
                "Answer the user's question using the supplied document.",
                instructions
            )

            reply = generate_document_reply(
                final_message,
                document_prompt[:MAX_DOCUMENT_CHARS]
            )

            return {
                "reply": reply,
                "session_id": session_id,
                "success": True
            }

        # -------------------------------------------------
        # NORMAL TEXT CHAT
        # -------------------------------------------------

        final_message = build_ai_message(
            user_message,
            instructions
        )

        reply = generate_reply(final_message)

        return {
            "reply": reply,
            "session_id": session_id,
            "success": True
        }

    except HTTPException:
        raise

    except Exception as error:

        logger.exception(
            "Institute360 chat request failed"
        )

        raise HTTPException(
            status_code=500,
            detail=f"Unexpected server error: {str(error)}"
        )
