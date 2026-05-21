"""
Research Contract Adviser — FastAPI Backend
azure-ai-projects==2.1.0 + azure-ai-agents==1.1.0
"""

import os, io, asyncio, logging
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("contract-adviser")

AZURE_ENDPOINT = os.getenv("AZURE_ENDPOINT",
    "https://ai-team-04-hack.services.ai.azure.com/api/projects/team-04")
AZURE_AGENT_ID = os.getenv("AZURE_AGENT_ID", "")

app = FastAPI(title="Research Contract Adviser API")
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["POST","GET"], allow_headers=["*"])

STATIC_DIR = Path(__file__).parent
if (STATIC_DIR / "index.html").exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    def serve_frontend():
        return FileResponse(str(STATIC_DIR / "index.html"))

@app.get("/health")
def health():
    return {"status": "ok", "agent": AZURE_AGENT_ID}

@app.post("/review")
async def review_contract(file: UploadFile = File(...)):
    if not AZURE_AGENT_ID:
        raise HTTPException(500, "AZURE_AGENT_ID 未配置")
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "请上传 PDF 文件")
    pdf_bytes = await file.read()
    if not pdf_bytes:
        raise HTTPException(400, "文件为空")

    log.info(f"收到文件: {file.filename} ({len(pdf_bytes):,} bytes)")
    try:
        report = await asyncio.get_event_loop().run_in_executor(
            None, run_agent_sync, pdf_bytes, file.filename)
    except Exception as exc:
        log.exception("Agent 调用失败")
        raise HTTPException(500, str(exc))

    return {"report": report, "filename": file.filename}


def run_agent_sync(pdf_bytes: bytes, filename: str) -> str:
    from azure.ai.agents import AgentsClient
    from azure.ai.agents.models import ListSortOrder, MessageAttachment, FileSearchTool
    from azure.identity import DefaultAzureCredential

    # AgentsClient 直接用 endpoint + credential，不需要 AIProjectClient
    with AgentsClient(
        endpoint=AZURE_ENDPOINT,
        credential=DefaultAzureCredential(),
    ) as agents:

        # 1. 上传 PDF
        log.info("上传文件...")
        uploaded = agents.files.upload(
            file=(filename, io.BytesIO(pdf_bytes), "application/pdf"),
            purpose="assistants",
        )
        log.info(f"文件已上传: {uploaded.id}")

        # 2. 创建 thread
        thread = agents.threads.create()
        log.info(f"Thread: {thread.id}")

        # 3. 发送消息
        agents.messages.create(
            thread_id=thread.id,
            role="user",
            content=(
                "Please review the attached research contract against the University of Auckland's "
                "standard contracting positions. Produce a structured report using exactly these "
                "four sections:\n\n"
                "1) Green Flags – Align with UoA Position\n"
                "2) Amber Flags – Requires Contract Manager Review\n"
                "3) Red Flags – Conflicts with UoA Position\n"
                "4) Blue Flags – Not Covered in UoA Position\n\n"
                "For each finding, cite the clause number/title, include a short snippet, "
                "and explain the rationale clearly."
            ),
            attachments=[
                MessageAttachment(
                    file_id=uploaded.id,
                    tools=FileSearchTool().definitions,
                )
            ],
        )

        # 4. 运行（自动等待完成）
        log.info("运行 agent...")
        run = agents.runs.create_and_process(
            thread_id=thread.id,
            agent_id=AZURE_AGENT_ID,
        )

        if run.status == "failed":
            raise RuntimeError(f"Agent run failed: {run.last_error}")

        # 5. 提取回复
        messages = agents.messages.list(
            thread_id=thread.id,
            order=ListSortOrder.ASCENDING,
        )
        for msg in messages:
            if msg.role == "assistant" and msg.text_messages:
                result = msg.text_messages[-1].text.value
                log.info(f"Agent 原始返回:\n{result}")
                return result

    raise RuntimeError("未找到 assistant 回复")
