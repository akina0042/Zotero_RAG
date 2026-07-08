"""FastAPI バックエンドサーバー (M2)。

検索 API、RAG チャット API、および Zotero インデックスのバックグラウンド同期 API を提供します。
フロントエンドの静的ファイルもここから配信されます。
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Literal

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.config import load_env
from src.ingest import reindex
from src.rag import generate_answer
from src.search import Hit, search

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# 環境変数の読み込み
load_env()

app = FastAPI(
    title="Zotero RAG Server",
    description="Zotero蔵書に対するPrivate Semantic Search & RAG アプリケーション",
    version="0.2.0",
)

# 開発用CORS設定（ローカルホスト内なので緩く設定）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# スレッドセーフな進捗追跡クラス
class IndexingProgressTracker:
    def __init__(self):
        self.lock = threading.Lock()
        self.status: Literal["idle", "running", "success", "failed"] = "idle"
        self.processed = 0
        self.total = 0
        self.error_message: str | None = None

    def start(self):
        with self.lock:
            self.status = "running"
            self.processed = 0
            self.total = 0
            self.error_message = None

    def update(self, processed: int, total: int):
        with self.lock:
            self.processed = processed
            self.total = total

    def finish(self, success: bool, error_message: str | None = None):
        with self.lock:
            if success:
                self.status = "success"
            else:
                self.status = "failed"
                self.error_message = error_message


progress_tracker = IndexingProgressTracker()


# --- スキーマ定義 ---
class SearchRequest(BaseModel):
    query: str
    k: int = 5
    all_chunks: bool = False


class HitResponse(BaseModel):
    text: str
    title: str
    parent_item_key: str
    attachment_key: str
    deep_link: str | None
    distance: float


class ChatRequest(BaseModel):
    query: str
    k: int = 5
    all_chunks: bool = False


class ChatResponse(BaseModel):
    answer: str
    hits: list[HitResponse]


class ReindexRequest(BaseModel):
    reset: bool = False


class ReindexStatusResponse(BaseModel):
    status: Literal["idle", "running", "success", "failed"]
    processed: int
    total: int
    error_message: str | None


# --- バックグラウンド同期タスク ---
def bg_reindex_task(reset: bool):
    progress_tracker.start()
    try:
        logger.info("Starting background reindexing (reset=%s)...", reset)
        
        def callback(processed: int, total: int):
            progress_tracker.update(processed, total)
            logger.info("Reindex progress: %d/%d", processed, total)

        reindex(reset=reset, progress_callback=callback)
        progress_tracker.finish(success=True)
        logger.info("Background reindexing completed successfully.")
    except Exception as e:
        logger.error("Error during background reindexing: %s", e)
        progress_tracker.finish(success=False, error_message=str(e))


# --- API エンドポイント ---

@app.post("/api/search", response_model=list[HitResponse])
def api_search(req: SearchRequest):
    """検索エンドポイント（M1相当、LLM回答なし）"""
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="クエリが空です。")
    try:
        hits = search(
            query=req.query,
            k=req.k,
            per_paper=not req.all_chunks,
        )
        return [
            HitResponse(
                text=h.text,
                title=h.title,
                parent_item_key=h.parent_item_key,
                attachment_key=h.attachment_key,
                deep_link=h.deep_link,
                distance=h.distance,
            )
            for h in hits
        ]
    except Exception as e:
        logger.error("Search API error: %s", e)
        raise HTTPException(status_code=500, detail=f"検索エラーが発生しました: {e}")


@app.post("/api/chat", response_model=ChatResponse)
def api_chat(req: ChatRequest):
    """RAGチャットエンドポイント（M2、Geminiによる回答生成付き）"""
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="質問が空です。")
    try:
        rag_res = generate_answer(
            query=req.query,
            k=req.k,
            per_paper=not req.all_chunks,
        )
        return ChatResponse(
            answer=rag_res.answer,
            hits=[
                HitResponse(
                    text=h.text,
                    title=h.title,
                    parent_item_key=h.parent_item_key,
                    attachment_key=h.attachment_key,
                    deep_link=h.deep_link,
                    distance=h.distance,
                )
                for h in rag_res.hits
            ]
        )
    except Exception as e:
        logger.error("Chat API error: %s", e)
        raise HTTPException(status_code=500, detail=f"チャット生成中にエラーが発生しました: {e}")


@app.post("/api/reindex")
def api_reindex(req: ReindexRequest, background_tasks: BackgroundTasks):
    """再インデックス（Zoteroからの同期）を開始するエンドポイント"""
    with progress_tracker.lock:
        if progress_tracker.status == "running":
            raise HTTPException(status_code=409, detail="現在インデックス同期処理が進行中です。")

    background_tasks.add_task(bg_reindex_task, reset=req.reset)
    return {"message": "インデックス同期プロセスをバックグラウンドで開始しました。"}


@app.get("/api/reindex/status", response_model=ReindexStatusResponse)
def api_reindex_status():
    """インデックス同期の進捗状況を取得するエンドポイント"""
    with progress_tracker.lock:
        return ReindexStatusResponse(
            status=progress_tracker.status,
            processed=progress_tracker.processed,
            total=progress_tracker.total,
            error_message=progress_tracker.error_message,
        )


# --- 静的ファイルの配信 ---

# static ディレクトリが存在しない場合はエラーにならないようにする
static_dir = os.path.join(os.path.dirname(__file__), "static")
if not os.path.exists(static_dir):
    os.makedirs(static_dir)

# HTMLを直接返すルートパス
@app.get("/")
def read_root():
    index_path = os.path.join(static_dir, "index.html")
    if not os.path.exists(index_path):
        raise HTTPException(status_code=404, detail="index.html が見つかりません。")
    return FileResponse(index_path)


# staticマウントはパスの競合を防ぐため最後に定義
app.mount("/static", StaticFiles(directory=static_dir), name="static")
