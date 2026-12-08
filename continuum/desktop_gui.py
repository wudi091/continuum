from __future__ import annotations

import ctypes
import shutil
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Any

from continuum.domain.models import PrivacyLevel
from continuum.engine.generic_pipeline import GenericPipelineTrace, run_generic_review_with_trace
from continuum.index.sqlite_index import SQLiteReadIndex
from continuum.inference.providers import LlamaCppGGUFProvider
from continuum.retrieval.embedder import LocalONNXEmbedder
from continuum.retrieval.reranker import LocalONNXReranker
from eval.run_generic_blind_eval import build_open_domain_vault


QUICK_PROMPTS: list[str] = [
    "最近两周去医院看病一共花了多少钱？",
    "最近两周我的睡眠时长是在变好还是变差？",
    "之前谁给我推荐过一本讲分布式系统的书？",
    "这两周练背是不是偷懒降量了？",
    "我确认要冲的那个秋招大方向截止到什么时候？",
    "我最近买新显卡花了多少钱？",
]


def _enable_windows_hidpi() -> None:
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass


class ContinuumQAGUI:
    """Minimalist native Windows desktop GUI: ONLY Q&A + Live Advanced RAG Pipeline Process."""

    def __init__(self, root: tk.Tk, workspace: Path | None = None, *, init_models: bool = True) -> None:
        self.root = root
        self.root.title("Continuum — 本地问答与执行过程")
        self.root.geometry("1180x720")
        self.root.minsize(900, 560)

        self.repo_root = Path(__file__).resolve().parents[1]
        self.workspace = workspace or (self.repo_root / ".desktop_data_v2")
        if not (self.workspace / "vault" / "manifest.json").exists():
            if self.workspace.exists():
                shutil.rmtree(self.workspace)
            self.workspace.mkdir(parents=True, exist_ok=True)
            self.vault = build_open_domain_vault(self.workspace / "vault")
        else:
            from continuum.vault.store import VaultStore

            self.vault = VaultStore(self.workspace / "vault")

        self.index = SQLiteReadIndex(self.workspace / "index.db")
        self.index.sync_from_vault(self.vault)

        self.provider: LlamaCppGGUFProvider | None = None
        self.embedder: LocalONNXEmbedder | None = None
        self.reranker: LocalONNXReranker | None = None
        self._engine_ready = False
        self._engine_lock = threading.Lock()
        self._query_seq = 0
        self._closing = False

        self._configure_styles()
        self._build_ui()

        if init_models:
            self._start_bootstrap()

    def _configure_styles(self) -> None:
        self.bg = "#f3f5f9"
        self.panel_bg = "#ffffff"
        self.border = "#dce2ec"
        self.accent = "#2563eb"

        self.root.configure(bg=self.bg)
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except Exception:
            pass

        style.configure(".", background=self.bg, foreground="#0f172a", font=("Microsoft YaHei UI", 10))
        style.configure("Panel.TFrame", background=self.panel_bg)
        style.configure("Title.TLabel", background=self.panel_bg, font=("Microsoft YaHei UI", 12, "bold"), foreground="#0f172a")
        style.configure("Header.TLabel", background=self.panel_bg, font=("Microsoft YaHei UI", 10, "bold"), foreground="#1e293b")
        style.configure("Subtle.TLabel", background=self.panel_bg, font=("Microsoft YaHei UI", 9), foreground="#64748b")
        style.configure("Accent.TButton", background=self.accent, foreground="#ffffff", font=("Microsoft YaHei UI", 10, "bold"), padding=(14, 6))
        style.map("Accent.TButton", background=[("active", "#1d4ed8")])

    def _build_ui(self) -> None:
        # ---- Minimal Header ----
        top = ttk.Frame(self.root, style="Panel.TFrame", padding=(16, 10))
        top.pack(fill=tk.X, side=tk.TOP)
        ttk.Label(top, text="Continuum", style="Title.TLabel").pack(side=tk.LEFT)
        self.status_lbl = ttk.Label(
            top,
            text="正在加载本机 Qwen2.5-3B + 向量 + 精排模型...",
            style="Subtle.TLabel",
        )
        self.status_lbl.pack(side=tk.RIGHT)
        tk.Frame(self.root, height=1, bg=self.border).pack(fill=tk.X)

        # ---- Main Two-Column Split: Left = Q&A, Right = Process Trace ----
        paned = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True, padx=12, pady=12)

        # ==== Left: Q&A ====
        qa_pane = ttk.Frame(paned, style="Panel.TFrame", padding=12)
        paned.add(qa_pane, weight=5)

        ttk.Label(qa_pane, text="问答", style="Header.TLabel").pack(anchor=tk.W, pady=(0, 8))

        chat_wrap = ttk.Frame(qa_pane, style="Panel.TFrame")
        chat_wrap.pack(fill=tk.BOTH, expand=True)

        self.chat_text = tk.Text(
            chat_wrap,
            wrap=tk.WORD,
            bg="#f8fafc",
            fg="#0f172a",
            relief=tk.SOLID,
            bd=1,
            highlightthickness=0,
            font=("Microsoft YaHei UI", 10),
            padx=12,
            pady=10,
            state=tk.DISABLED,
        )
        chat_sb = ttk.Scrollbar(chat_wrap, orient=tk.VERTICAL, command=self.chat_text.yview)
        self.chat_text.configure(yscrollcommand=chat_sb.set)
        self.chat_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        chat_sb.pack(side=tk.RIGHT, fill=tk.Y)

        self.chat_text.tag_configure("user_label", foreground="#2563eb", font=("Microsoft YaHei UI", 9, "bold"))
        self.chat_text.tag_configure("user_msg", foreground="#0f172a", font=("Microsoft YaHei UI", 10, "bold"))
        self.chat_text.tag_configure("ai_label", foreground="#059669", font=("Microsoft YaHei UI", 9, "bold"))
        self.chat_text.tag_configure("ai_msg", foreground="#1e293b", background="#eef6ff", font=("Microsoft YaHei UI", 10))
        self.chat_text.tag_configure("meta", foreground="#64748b", font=("Microsoft YaHei UI", 9))

        # Quick example chips (wrapped across 2 compact rows)
        chips_wrap = ttk.Frame(qa_pane, style="Panel.TFrame")
        chips_wrap.pack(fill=tk.X, pady=(10, 6))
        for idx, q in enumerate(QUICK_PROMPTS):
            row_frame = chips_wrap if idx < 3 else None
            if idx == 0:
                r1 = ttk.Frame(chips_wrap, style="Panel.TFrame")
                r1.pack(fill=tk.X, pady=(0, 4))
            if idx == 3:
                r2 = ttk.Frame(chips_wrap, style="Panel.TFrame")
                r2.pack(fill=tk.X)
            parent_row = r1 if idx < 3 else r2
            short = q[:13] + ("..." if len(q) > 13 else "")
            tk.Button(
                parent_row,
                text=short,
                relief=tk.FLAT,
                bg="#eef2f7",
                fg="#334155",
                activebackground="#dbeafe",
                activeforeground="#1d4ed8",
                font=("Microsoft YaHei UI", 9),
                padx=8,
                pady=3,
                cursor="hand2",
                command=lambda text=q: self.submit_question(text),
            ).pack(side=tk.LEFT, padx=(0, 6))

        # Input row
        in_row = ttk.Frame(qa_pane, style="Panel.TFrame")
        in_row.pack(fill=tk.X, pady=(4, 0))
        self.input_var = tk.StringVar(value="")
        self.input_entry = ttk.Entry(in_row, textvariable=self.input_var, font=("Microsoft YaHei UI", 10))
        self.input_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8), ipady=5)
        self.input_entry.bind("<Return>", lambda _e: self.on_send())
        self.send_btn = ttk.Button(in_row, text="提问", style="Accent.TButton", command=self.on_send)
        self.send_btn.pack(side=tk.RIGHT)
        self.send_btn.configure(state=tk.DISABLED)

        # ==== Right: Live Pipeline Process Trace ====
        proc_pane = ttk.Frame(paned, style="Panel.TFrame", padding=12)
        paned.add(proc_pane, weight=5)

        ph = ttk.Frame(proc_pane, style="Panel.TFrame")
        ph.pack(fill=tk.X, pady=(0, 8))
        ttk.Label(ph, text="执行过程（高级 RAG 内部流水线）", style="Header.TLabel").pack(side=tk.LEFT)
        self.proc_time_lbl = ttk.Label(ph, text="等待提问", style="Subtle.TLabel")
        self.proc_time_lbl.pack(side=tk.RIGHT)

        proc_wrap = ttk.Frame(proc_pane, style="Panel.TFrame")
        proc_wrap.pack(fill=tk.BOTH, expand=True)

        self.proc_text = tk.Text(
            proc_wrap,
            wrap=tk.WORD,
            bg="#0f172a",
            fg="#e2e8f0",
            relief=tk.FLAT,
            font=("Consolas", 10),
            padx=12,
            pady=10,
            state=tk.DISABLED,
        )
        proc_sb = ttk.Scrollbar(proc_wrap, orient=tk.VERTICAL, command=self.proc_text.yview)
        self.proc_text.configure(yscrollcommand=proc_sb.set)
        self.proc_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        proc_sb.pack(side=tk.RIGHT, fill=tk.Y)

        self.proc_text.tag_configure("step", foreground="#38bdf8", font=("Consolas", 10, "bold"))
        self.proc_text.tag_configure("keep", foreground="#4ade80", font=("Consolas", 10))
        self.proc_text.tag_configure("drop", foreground="#94a3b8", font=("Consolas", 10))
        self.proc_text.tag_configure("stat", foreground="#fbbf24", font=("Consolas", 10))
        self.proc_text.tag_configure("warn", foreground="#f87171", font=("Consolas", 10, "bold"))
        self.proc_text.tag_configure("dim", foreground="#94a3b8", font=("Consolas", 9))

    def _start_bootstrap(self) -> None:
        def _boot() -> None:
            t0 = time.perf_counter()
            try:
                with self._engine_lock:
                    if self._closing:
                        return
                    llm_path = self.repo_root / "models" / "llm" / "qwen2.5-3b-instruct-q4_k_m.gguf"
                    emb_dir = self.repo_root / "models" / "embeddings" / "bge-small-zh-v1.5"
                    rr_dir = self.repo_root / "models" / "reranker" / "bge-reranker-base"

                    self.provider = LlamaCppGGUFProvider(llm_path, n_ctx=2048, n_threads=6)
                    self.embedder = LocalONNXEmbedder(emb_dir)
                    self.reranker = LocalONNXReranker(rr_dir)

                    self.index.enrich_missing_events(self.provider)
                    self.index.index_embeddings(self.embedder)
                    self._engine_ready = True
                dt = time.perf_counter() - t0
                if not self._closing:
                    self.root.after(0, lambda: self._on_ready(dt))
            except Exception as exc:
                err = str(exc)
                if not self._closing:
                    self.root.after(0, lambda: self._on_boot_error(err))

        threading.Thread(target=_boot, daemon=True).start()

    def _on_ready(self, dt: float) -> None:
        self.status_lbl.configure(text=f"Qwen2.5-3B + 精排就绪（加载 {dt:.1f}s）")
        self.send_btn.configure(state=tk.NORMAL)
        self.input_entry.focus_set()
        self._append_chat("meta", "已就绪：直接在下方输入任何问题，或点快捷问题，右侧会实时展示每一步检索、精排、计算与校验过程。\n\n")

    def _on_boot_error(self, err: str) -> None:
        self.status_lbl.configure(text=f"加载失败: {err}")
        messagebox.showerror("模型加载失败", err)

    def _append_chat(self, tag: str, text: str) -> None:
        self.chat_text.configure(state=tk.NORMAL)
        self.chat_text.insert(tk.END, text, tag)
        self.chat_text.see(tk.END)
        self.chat_text.configure(state=tk.DISABLED)

    def _clear_proc(self) -> None:
        self.proc_text.configure(state=tk.NORMAL)
        self.proc_text.delete("1.0", tk.END)
        self.proc_text.configure(state=tk.DISABLED)

    def _append_proc(self, text: str, tag: str = "") -> None:
        self.proc_text.configure(state=tk.NORMAL)
        if tag:
            self.proc_text.insert(tk.END, text, tag)
        else:
            self.proc_text.insert(tk.END, text)
        self.proc_text.see(tk.END)
        self.proc_text.configure(state=tk.DISABLED)

    def on_send(self) -> None:
        q = self.input_var.get().strip()
        if q:
            self.input_var.set("")
            self.submit_question(q)

    def submit_question(self, question: str) -> None:
        if not self._engine_ready:
            return
        self._query_seq += 1
        req_seq = self._query_seq

        self.send_btn.configure(state=tk.DISABLED)
        self.proc_time_lbl.configure(text="执行中...")
        self._append_chat("user_label", "你：\n")
        self._append_chat("user_msg", f"{question}\n\n")

        self._clear_proc()
        self._append_proc(f"问题：{question}\n" + "=" * 54 + "\n", "step")

        def _on_stage(msg: str) -> None:
            if not self._closing:
                self.root.after(0, lambda m=msg: self._live_stage_line(req_seq, m))

        def _worker() -> None:
            try:
                with self._engine_lock:
                    if self._closing or self.provider is None or self.embedder is None:
                        return
                    res, trace = run_generic_review_with_trace(
                        question=question,
                        index=self.index,
                        embedder=self.embedder,
                        provider=self.provider,
                        reranker=self.reranker,
                        today="2026-12-03",
                        max_privacy_level=PrivacyLevel.L0_LOCAL_ONLY,
                        top_k=4,
                        on_stage=_on_stage,
                    )
                if not self._closing:
                    self.root.after(0, lambda: self._render_result(req_seq, question, res, trace))
            except Exception as exc:
                err = str(exc)
                if not self._closing:
                    self.root.after(0, lambda: self._render_error(req_seq, err))

        threading.Thread(target=_worker, daemon=True).start()

    def _live_stage_line(self, req_seq: int, msg: str) -> None:
        if req_seq != self._query_seq:
            return
        self._append_proc(msg + "\n", "dim")

    def _render_error(self, req_seq: int, err: str) -> None:
        if req_seq != self._query_seq:
            return
        self.send_btn.configure(state=tk.NORMAL)
        self.proc_time_lbl.configure(text="出错")
        self._append_proc(f"\n[错误] {err}\n", "warn")
        self._append_chat("meta", f"执行出错：{err}\n\n")

    def _render_result(self, req_seq: int, question: str, res: Any, trace: GenericPipelineTrace) -> None:
        if req_seq != self._query_seq:
            return
        self.send_btn.configure(state=tk.NORMAL)

        total_s = trace.stage_ms.get("total", 0.0) / 1000.0
        self.proc_time_lbl.configure(text=f"总耗时 {total_s:.2f}s")

        # Update Q&A panel
        self._append_chat("ai_label", f"Continuum ({total_s:.2f}s)：\n")
        self._append_chat("ai_msg", f"{res.narrative}\n")
        self._append_chat(
            "meta",
            f"窗口 {trace.start_date}~{trace.end_date} · 精排保留 {len(trace.rerank_kept)} 条 · 引用校验 {'PASS' if trace.citation_guard_passed else 'FAIL'}\n\n",
        )

        # Render full structured process trace on right panel
        self._clear_proc()
        self._append_proc(f"问题：{question}\n", "step")
        self._append_proc("=" * 54 + "\n\n", "dim")

        # Step 1
        self._append_proc(f"Step 1 · 时间窗解析 & 双时态硬边界  ({trace.stage_ms.get('1_parse', 0)} ms)\n", "step")
        self._append_proc(f"  时间区间 : {trace.start_date} ~ {trace.end_date}\n")
        self._append_proc(f"  档案版本 : v{trace.archive_version}（自动过滤已修订/撤回记录）\n\n")

        # Step 2
        self._append_proc(f"Step 2 · SQL 硬过滤 + 向量粗召回  ({trace.stage_ms.get('2_recall', 0)} ms)\n", "step")
        self._append_proc(f"  SQL 窗口内候选: {trace.sql_candidate_count} 条 -> bge-small-zh 粗召回: {len(trace.recall_candidates)} 条\n")
        for c in trace.recall_candidates[:6]:
            tag_str = f"  [标签: {c['tags']}]" if c["tags"] else ""
            self._append_proc(f"  · [{c['date']}] cos={c['cosine']:.3f} | {c['summary']}{tag_str}\n", "dim")
        self._append_proc("\n")

        # Step 3
        self._append_proc(f"Step 3 · Cross-Encoder 精排与噪声截断  ({trace.stage_ms.get('3_rerank', 0)} ms)\n", "step")
        if trace.rerank_kept:
            for item in trace.rerank_kept:
                self._append_proc(
                    f"  [保留] prob={item['prob']:.4f} | [{item['date']}] {item['summary']}\n",
                    "keep",
                )
        else:
            self._append_proc("  [保留] 无达标记录\n", "warn")
        for item in trace.rerank_dropped[:4]:
            self._append_proc(
                f"  [滤除] prob={item['prob']:.4f} | [{item['date']}] {item['summary']}\n",
                "drop",
            )
        self._append_proc("\n")

        # Step 4
        if trace.skipped_llm_reason:
            self._append_proc("Step 4 & 5 · 快速安全拒答\n", "step")
            self._append_proc(f"  {trace.skipped_llm_reason}\n\n", "stat")
        else:
            self._append_proc(f"Step 4 · 关联链展开 & 确定性计算  ({trace.stage_ms.get('4_aggregate', 0)} ms)\n", "step")
            if trace.expanded_event_ids:
                self._append_proc(f"  同实体关联展开: +{len(trace.expanded_event_ids)} 条 {trace.expanded_event_ids}\n", "keep")
            else:
                self._append_proc("  同实体关联展开: 0 条\n", "dim")
            if trace.deterministic_stats:
                for st in trace.deterministic_stats:
                    self._append_proc(f"  {st}\n", "stat")
            else:
                self._append_proc("  无数值聚合项（纯文本/事件问答）\n", "dim")
            if trace.coverage_gaps:
                for g in trace.coverage_gaps:
                    self._append_proc(f"  [缺口] {g}\n", "warn")
            self._append_proc("\n")

            # Step 5
            llm_s = trace.stage_ms.get("5_llm", 0.0) / 1000.0
            self._append_proc(f"Step 5 · 本地 Qwen2.5-3B 单步归纳  ({llm_s:.2f} s)\n", "step")
            self._append_proc(f"  模型输出: {res.narrative}\n\n")

        # Step 6
        self._append_proc(f"Step 6 · CitationGuard 引用校验  (总计 {total_s:.2f} s)\n", "step")
        if trace.citation_guard_passed:
            self._append_proc("  校验结果: PASS（无编造引用）\n", "keep")
        else:
            self._append_proc(f"  校验结果: FAIL（已拦截无效引用 {trace.rejected_citations}）\n", "warn")

    def close(self) -> None:
        self._closing = True
        with self._engine_lock:
            if self.provider is not None:
                self.provider.close()
                self.provider = None
            if self.embedder is not None:
                self.embedder.close()
                self.embedder = None
            if self.reranker is not None:
                self.reranker.close()
                self.reranker = None
            self.index.close()


def launch_desktop_gui(workspace: Path | None = None) -> None:
    _enable_windows_hidpi()
    root = tk.Tk()
    app = ContinuumQAGUI(root, workspace=workspace, init_models=True)

    root.update_idletasks()
    root.deiconify()
    root.lift()
    root.attributes("-topmost", True)
    root.update()
    if sys.platform == "win32":
        try:
            hwnd = ctypes.windll.user32.GetParent(root.winfo_id()) or root.winfo_id()
            ctypes.windll.user32.ShowWindow(hwnd, 9)
            ctypes.windll.user32.SetForegroundWindow(hwnd)
        except Exception:
            pass
    root.after(800, lambda: root.attributes("-topmost", False))
    root.focus_force()

    def _on_close() -> None:
        app.close()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", _on_close)
    root.mainloop()


if __name__ == "__main__":
    launch_desktop_gui()
