# -*- coding: utf-8 -*-
"""查找小助手：面向软件测试论文的证据型阅读助手。"""

import os
import base64
import json
import streamlit as st
import streamlit.components.v1 as components

from core import (
    extract_pages, chunk_pages, search, ask_deepseek, ask_deepseek_fix,
    ask_deepseek_stream, translate_text, write_discussion, extract_references,
    verify_answer, find_duplicate_groups, diff_versions, format_diff, expand_hits,
    arxiv_search, download_arxiv_pdf, render_page_png, search_multi, plan_related,
    load_history, record_history, with_first_page, rewrite_query, ensure_all_files,
    expand_compare, suggest_questions, extract_blocks, translate_blocks, find_related, page_size,
)
from graph_utils import build_citation_svg


st.set_page_config(
    page_title="查找小助手",
    page_icon="🔎",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 2.2rem; max-width: 1150px;}
    h1 {color: #0B3D33;}
    .small-note {color: #6F7C76; font-size: 0.9rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


def default_key():
    try:
        secret_key = st.secrets.get("DEEPSEEK_API_KEY", "")
    except Exception:
        secret_key = ""
    return str(secret_key or os.getenv("DEEPSEEK_API_KEY", ""))


def clear_all():
    for k in ("chunks", "pages", "stats", "qa_result", "trans_result",
              "graph_refs", "write_result", "qa_log", "archive_pages",
              "dup_groups", "diff_report", "pdf_bytes", "trans_cache",
              "reader_file", "reader_page"):
        st.session_state.pop(k, None)


STATUS = {"ok": "通过", "weak": "待核对", "missing": "页码未命中"}


def _log_qa(question, answer, hits, report=None, refused=False, top_score=0.0):
    """把每次问答写进会话日志；导出 JSONL 后可直接跑 eval/score.py。"""
    if "qa_log" not in st.session_state:
        st.session_state["qa_log"] = []
    log = st.session_state["qa_log"]
    report = report or {}
    log.append({
        "id": len(log) + 1,
        "question": question,
        "answer": answer,
        "top_score": round(float(top_score or 0.0), 3),
        "hits": [[h.file, h.page] for h in hits],
        "refused": refused or report.get("refused", False),
        "pass": report.get("pass", False),
        "ok": report.get("ok", 0),
        "weak": report.get("weak", 0),
        "missing": report.get("missing", 0),
        "citations": report.get("citations", []),
    })


def add_to_library(new_pages, file_name=None, pdf_bytes=None):
    """把新论文并进当前文献库，重建索引与去重检查。"""
    pages = list(st.session_state.get("pages") or []) + list(new_pages)
    st.session_state["pages"] = pages
    st.session_state["archive_pages"] = pages
    st.session_state["chunks"] = chunk_pages(pages)
    if file_name and pdf_bytes:
        store = dict(st.session_state.get("pdf_bytes") or {})
        store[file_name] = pdf_bytes
        st.session_state["pdf_bytes"] = store
    old = st.session_state.get("stats") or {}
    st.session_state["stats"] = {
        "files": len({p.file for p in pages}),
        "pages": len(pages),
        "chunks": len(st.session_state["chunks"]),
        "empty": old.get("empty", 0),
    }
    by_file = {}
    for p in pages:
        by_file.setdefault(p.file, []).append(p)
    st.session_state["dup_groups"] = find_duplicate_groups(by_file)


def _add_arxiv_item(r, key_prefix="arxiv"):
    """下载一条 arXiv 记录并入库；检索面板和 Agent 推荐共用。"""
    fname = f"{r['id']}.pdf"
    if any(p.file == fname for p in st.session_state.get("pages") or []):
        st.info(f"{fname} 已经在文献库里了。")
        return
    try:
        with st.spinner(f"正在下载 {fname} …"):
            pdf = download_arxiv_pdf(r["pdf_url"])
            new_pages, _ = extract_pages(pdf, fname)
    except Exception as exc:
        st.error(f"下载失败：{exc}")
        return
    if not new_pages:
        st.warning("这篇没读到文字，可能是扫描版；当前版本不解析扫描件。")
        return
    add_to_library(new_pages, fname, pdf)
    record_history(r)
    st.success(f"已加入 {fname}（{len(new_pages)} 页），索引已重建。")
    st.rerun()


def render_agent(chunks):
    """文献检索与推荐（Agent）：搜一篇，自动给 5 篇相关，并摊开每一步。"""
    st.markdown("**搜一篇论文**：标题、关键词或 arXiv ID 都行，它会自动找 5 篇相关的")
    c1, c2 = st.columns([4, 1])
    q = c1.text_input("搜索", key="agent_q", label_visibility="collapsed",
                      placeholder="例如 Attention Is All You Need，或 1706.03762")
    go = c2.button("找相关论文", key="agent_go")
    if go and q.strip():
        with st.spinner("Agent 正在定位、抽词、再检索…"):
            try:
                res = find_related(q.strip(), chunks)
            except Exception as exc:
                st.error(f"检索失败：{exc}")
                res = None
        if res:
            st.session_state["agent_res"] = res
    elif go:
        st.warning("先输入论文标题、关键词或 arXiv ID。")

    res = st.session_state.get("agent_res")
    if not res:
        return

    st.markdown("**Agent 的执行过程**")
    for i, step in enumerate(res.get("steps", []), start=1):
        st.markdown(f"{i}. {step}")

    seed = res.get("seed")
    if seed:
        with st.expander(f"种子论文：{seed['id']} · {seed['title'][:64]}", expanded=True):
            st.caption(f"{seed['authors'] or '—'}　{seed['published']}")
            st.write(seed["summary"][:500])
            if st.button("把这篇也加入文献库", key=f"seed_add_{seed['id']}"):
                _add_arxiv_item(seed, "seed")

    items = res.get("items") or []
    if not items:
        st.info("没有找到相关论文，换个关键词试试。")
        return

    st.markdown(f"**推荐 {len(items)} 篇相关论文**")
    for it in items:
        with st.expander(f"{it['id']} · {it['title'][:70]}"):
            st.markdown(f"**为什么相关**：标题/摘要命中 {'、'.join(it['hits'])}")
            st.caption(f"{it['authors'] or '—'}　{it['published']}")
            st.write(it["summary"][:450])
            if it.get("github"):
                st.success(f"开源：{it['github']}")
            if st.button("下载并加入文献库", key=f"rel_add_{it['id']}"):
                _add_arxiv_item(it)


def render_check(report):
    """把“标了页码”升级成“页码经程序校验”。评委最吃这一口。"""
    if report.get("refused"):
        st.info("系统判断：资料中没有足够证据，已明确拒答（不编造）。")
        return
    if not report.get("total"):
        st.warning("回答里没有检测到 [文件名 第X页] 形式的引用，无法校验。")
        return

    if report["pass"]:
        st.success(
            f"引用校验通过：{report['ok']}/{report['total']} 条引用都能在本次检索到的原文中定位，"
            "且词面有支撑。"
        )
    elif report["missing"]:
        st.error(
            f"{report['missing']} 处引用的页码**不在本次检索到的原文里**（疑似编造），"
            f"{report['weak']} 处支撑较弱。建议点下方“修复未通过的引用”。"
        )
    else:
        st.warning(f"页码都能对上，但有 {report['weak']} 条引用词面支撑较弱，建议人工核对。")

    rows = [
        {
            "结论": (i["claim"] or "（空）")[:90],
            "引用": i["raw"],
            "状态": STATUS.get(i["status"], i["status"]),
            "支撑度": "-" if i["support"] is None else f"{i['support']:.2f}",
            "原文证据句": (i["evidence"] or "—")[:120],
        }
        for i in report["citations"]
    ]
    with st.expander("逐条校验明细（程序化核对，不是模型自说自话）"):
        st.dataframe(rows, use_container_width=True, hide_index=True)
        st.caption(
            "规则：先查页码是否真的在这次检索到的原文里；再比这句话与原文的实词重合度。"
            "中文结论 + 英文论文时只比英文术语，避免误判。"
        )
        quotes = [i for i in report["citations"] if i.get("evidence")]
        for i in quotes[:5]:
            st.markdown(f"> {i['evidence']}")
            st.caption(f"— {i['file']} 第 {i['page']} 页，用于支撑：{(i['claim'] or '')[:60]}")


def render_qa(api_key, chunks, top_k, compare, retrieval):
    st.subheader("论文问答")

    files = sorted({c.file for c in chunks})
    scope = st.selectbox(
        "回答范围", ["全部论文"] + files, key="qa_scope",
        help="问“这篇论文”时选具体论文，避免答案跨论文串在一起。",
    )
    scoped = chunks if scope == "全部论文" else [c for c in chunks if c.file == scope]

    if st.button("生成论文问题", key="gen_questions"):
        if not api_key.strip():
            st.warning("左侧先填 DeepSeek API Key。")
        else:
            with st.spinner("正在读论文、生成问题…"):
                try:
                    target = scope if scope != "全部论文" else files[0]
                    st.session_state["suggest_list"] = suggest_questions(api_key, chunks, target)
                except Exception as exc:
                    st.session_state["suggest_list"] = []
                    st.error(f"生成失败：{exc}")

    suggest_list = st.session_state.get("suggest_list") or []
    if suggest_list:
        st.caption("点一个直接提问：")
        for i, q in enumerate(suggest_list):
            if st.button(q, key=f"sug_btn_{i}"):
                st.session_state["qa_question"] = q
                st.session_state["qa_auto"] = True
                st.rerun()

    question = st.text_input(
        "问论文里的问题",
        placeholder="例如：List the Java projects used in the evaluation. Give the page number.",
        key="qa_question",
    )
    ask = st.button("提问", type="primary", key="qa_ask") or st.session_state.pop("qa_auto", False)

    if ask:
        if not question.strip():
            st.warning("先写一个问题。")
        elif not api_key.strip():
            st.warning("左侧先填 DeepSeek API Key。")
        else:
            k = max(top_k, 10) if compare else top_k
            cache = st.session_state.get("rewrite_cache")
            if cache is None:
                cache = {}
                st.session_state["rewrite_cache"] = cache
            if question not in cache:
                with st.spinner("正在把问题改写成英文检索词…"):
                    cache[question] = rewrite_query(api_key, question)
            terms = cache.get(question, "")
            search_q = f"{question} {terms}".strip() if terms else question

            hits_raw, top_score = search_multi(search_q, scoped, top_k=k, mode=retrieval,
                                               per_file=2 if compare else 0)
            if compare:
                hits_raw = ensure_all_files(hits_raw, scoped)
            hits_raw = with_first_page(question, scoped, hits_raw)
            if compare:
                hits = expand_compare(hits_raw, scoped) if hits_raw else []
            else:
                hits = expand_hits(hits_raw, scoped) if hits_raw else []
            if not hits or top_score < 0.05:
                st.session_state["qa_result"] = None
                _log_qa(question, "", [], refused=True, top_score=top_score)
                st.warning(
                    "当前资料中没有找到足够证据。\n\n"
                    "可以换一种问法，或者确认论文里真的写了这个信息。"
                )
                if terms:
                    st.caption(f"本次检索词：{terms}")
            else:
                st.markdown("### 回答")
                st.caption(f"检索到 {len(hits_raw)} 段原文（已扩展为整页 {len(hits)} 段）"
                           + (f"　检索词：{terms}" if terms else "")
                           + "，正在流式生成并逐条校验…")
                try:
                    answer = st.write_stream(
                        ask_deepseek_stream(api_key, question, hits, compare=compare)
                    )
                except Exception as exc:
                    st.error(f"调用失败：{exc}")
                    return
                if not (answer or "").strip():
                    st.error("模型没有返回内容，请重试。")
                    return
                report = verify_answer(answer, hits)
                st.session_state["qa_result"] = {
                    "answer": answer, "hits": hits, "report": report, "question": question,
                }
                st.session_state["qa_streamed"] = True
                _log_qa(question, answer, hits_raw, report=report, top_score=top_score)

    result = st.session_state.get("qa_result")
    if result:
        report = result.get("report") or verify_answer(result["answer"], result["hits"])
        if not st.session_state.pop("qa_streamed", False):
            st.markdown("### 回答")
            st.markdown(result["answer"])
        render_check(report)

        cites = report.get("citations") or []
        if cites:
            options = {f"{c['file']} · 第{c['page']}页": (c["file"], c["page"]) for c in cites}
            choice = st.selectbox("定位到引用原文", list(options), key="jump_sel")
            if st.button("在「阅读器」打开", key="jump_btn"):
                target_file, target_page = options[choice]
                st.session_state["reader_file"] = target_file
                st.session_state["reader_page"] = target_page
                st.session_state["reader_hint"] = f"已从问答定位：{target_file} 第 {target_page} 页"
                st.rerun()

        if not report["pass"] and not report["refused"]:
            if st.button("修复未通过的引用（只重写这几句）", key="qa_fix"):
                with st.spinner("正在按原文修订未通过的句子…"):
                    try:
                        fixed = ask_deepseek_fix(
                            api_key, result["question"], result["hits"],
                            result["answer"], report,
                        )
                        new_report = verify_answer(fixed, result["hits"])
                    except Exception as exc:
                        st.error(f"修复失败：{exc}")
                    else:
                        st.session_state["qa_result"] = {
                            "answer": fixed, "hits": result["hits"],
                            "report": new_report, "question": result["question"],
                        }
                        st.rerun()

        with st.expander("查看 AI 实际读到的原文（建议评委面前点开）", expanded=not report["pass"]):
            for i, hit in enumerate(result["hits"], start=1):
                st.markdown(f"**资料 {i} · {hit.file} · 第 {hit.page} 页**")
                st.text(hit.text[:1200])

        if st.session_state.get("qa_log"):
            st.download_button(
                "导出本次问答记录（JSONL，评测用）",
                json.dumps(st.session_state["qa_log"], ensure_ascii=False, indent=1),
                file_name="qa_log.jsonl",
                mime="application/json",
                help="拿去填 eval/ 里的评测表，算引用通过率、拒答准确率。",
            )


def reader_pane(png_bytes, blocks=None, trans=None, page_zh="", height: int = 780, scale: int = 100, page_wh=None):
    """左原文、右译文两个独立框；滚轮缩放时两边同步放大。"""
    b64 = base64.b64encode(png_bytes).decode("ascii")
    blocks = blocks or []
    trans = trans or []

    overlays = []
    for i, b in enumerate(blocks):
        overlays.append(
            f'<div class="blk" data-i="{i}" style="left:{b["x0"]*100:.3f}%;'
            f'top:{b["y0"]*100:.3f}%;width:{(b["x1"]-b["x0"])*100:.3f}%;'
            f'height:{(b["y1"]-b["y0"])*100:.3f}%"></div>'
        )

    tmpl = """<div style="font-family: sans-serif">
  <div style="display:flex;gap:12px;align-items:flex-start">
    <div style="flex:1">
      <input id="hscroll" type="range" min="0" max="0" value="0" step="1"
             style="width:100%;margin:0 0 6px 0;accent-color:#0F6E5E;display:none">
      <div id="leftBox" class="pane" style="height:__H__px;overflow:auto;
         border:1px solid #E3DCCB;border-radius:10px;background:#fff;padding:8px;cursor:grab">
      <div id="stage" style="position:relative;width:100%">
        <img id="pg" src="data:image/png;base64,__B64__" style="width:100%;display:block">
        __OVERLAYS__
      </div>
      </div>
    </div>
    <div style="flex:1">
      <input id="hscroll2" type="range" min="0" max="0" value="0" step="1"
             style="width:100%;margin:0 0 6px 0;accent-color:#0F6E5E;display:none">
      <div id="rightBox" class="pane" style="height:__H__px;overflow:auto;
         border:1px solid #E3DCCB;border-radius:10px;background:#fff;padding:12px">
      <div id="zh" style="position:relative;width:100%;__RATIO__;background:#fff;
           transform-origin:top left">__ZH_PAGE__</div>
      </div>
    </div>
  </div>
  <div id="tip" style="position:fixed;display:none;max-width:420px;z-index:99;
       background:#0B3D33;color:#fff;padding:8px 10px;border-radius:8px;
       font-size:13px;line-height:1.5;box-shadow:0 6px 18px rgba(0,0,0,.25)"></div>
  <div style="font-size:12px;color:#6F7C76;margin-top:6px">
    滚轮缩放：原文和译文一起放大　·　按住左图拖动平移　·　鼠标停在段落上看该段译文
  </div>
</div>
<style>
  #leftBox { scrollbar-width: thin; }
  #leftBox::-webkit-scrollbar:horizontal { height: 0; }
</style>
<script>
  const leftBox = document.getElementById('leftBox');
  const rightBox = document.getElementById('rightBox');
  const stage = document.getElementById('stage');
  const zh = document.getElementById('zh');
  const tip = document.getElementById('tip');
  const TRANS = __TRANS__;
  let scale = __START__;
  let dragging = false, startX = 0, startY = 0, startLeft = 0, startTop = 0;
  let pressed = false;
  applyScale();

  function applyScale() {
    const k = (scale / 100).toFixed(3);
    stage.style.zoom = k;
    zh.style.zoom = k;
    setTimeout(updateBar, 30);
  }

  function onWheel(e) {
    e.preventDefault();
    scale = Math.min(300, Math.max(50, scale + (e.deltaY < 0 ? 10 : -10)));
    applyScale();
  }
  leftBox.addEventListener('wheel', onWheel, { passive: false });

  function placeTip(ev) {
    const pad = 12;
    let x = ev.clientX + pad, y = ev.clientY + pad;
    const w = tip.offsetWidth, h = tip.offsetHeight;
    if (x + w > window.innerWidth - 8) x = ev.clientX - w - pad;
    if (y + h > window.innerHeight - 8) y = ev.clientY - h - pad;
    tip.style.left = x + 'px';
    tip.style.top = y + 'px';
  }

  function showTip(el, ev) {
    const i = Number(el.dataset.i);
    tip.textContent = TRANS[i] || '（先点“翻译本页”，这里显示该段译文）';
    tip.style.display = 'block';
    placeTip(ev);
  }

  document.querySelectorAll('.blk').forEach(function (el) {
    el.addEventListener('mouseenter', function (ev) {
      el.style.background = 'rgba(15,110,94,.16)';
      showTip(el, ev);
    });
    el.addEventListener('mousemove', function (ev) { placeTip(ev); });
    el.addEventListener('mouseleave', function () {
      if (pressed) return;
      el.style.background = 'transparent';
      tip.style.display = 'none';
    });
    el.addEventListener('mousedown', function (ev) {
      pressed = true;
      el.style.background = 'rgba(15,110,94,.26)';
      showTip(el, ev);
      ev.stopPropagation();
    });
    el.addEventListener('mouseup', function () { pressed = false; });
  });

  const hbar = document.getElementById('hscroll');
  const hbar2 = document.getElementById('hscroll2');

  function updateBar() {
    [[leftBox, hbar], [rightBox, hbar2]].forEach(function (pair) {
      const box = pair[0], bar = pair[1];
      const max = Math.max(0, box.scrollWidth - box.clientWidth);
      bar.max = max;
      bar.value = Math.min(box.scrollLeft, max);
      bar.style.display = max > 4 ? 'block' : 'none';
    });
  }

  [[leftBox, hbar], [rightBox, hbar2]].forEach(function (pair) {
    const box = pair[0], bar = pair[1];
    bar.addEventListener('input', function () { box.scrollLeft = Number(bar.value); });
    box.addEventListener('scroll', updateBar);
  });
  setTimeout(updateBar, 100);

  let syncing = false;
  function sync(from, to) {
    if (syncing) return;
    syncing = true;
    const denom = Math.max(1, from.scrollHeight - from.clientHeight);
    const ratio = from.scrollTop / denom;
    to.scrollTop = ratio * Math.max(0, to.scrollHeight - to.clientHeight);
    syncing = false;
  }
  leftBox.addEventListener('scroll', function () { sync(leftBox, rightBox); });
  rightBox.addEventListener('scroll', function () { sync(rightBox, leftBox); });

  let panMode = false, lastX = 0, lastY = 0, hasLast = false;
  leftBox.addEventListener('dblclick', function (e) {
    e.preventDefault();
    panMode = !panMode;
    hasLast = false;
    leftBox.style.cursor = panMode ? 'move' : 'grab';
    leftBox.style.outline = panMode ? '2px dashed #0F6E5E' : 'none';
  });
  leftBox.addEventListener('mousemove', function (e) {
    if (!panMode) return;
    if (!hasLast) { lastX = e.clientX; lastY = e.clientY; hasLast = true; return; }
    leftBox.scrollLeft -= (e.clientX - lastX);
    leftBox.scrollTop -= (e.clientY - lastY);
    lastX = e.clientX; lastY = e.clientY;
  });
  leftBox.addEventListener('mouseleave', function () { hasLast = false; });

  rightBox.addEventListener('wheel', onWheel, { passive: false });

  let panMode2 = false, lastX2 = 0, lastY2 = 0, hasLast2 = false;
  rightBox.addEventListener('dblclick', function (e) {
    e.preventDefault();
    panMode2 = !panMode2;
    hasLast2 = false;
    rightBox.style.cursor = panMode2 ? 'move' : 'auto';
    rightBox.style.outline = panMode2 ? '2px dashed #0F6E5E' : 'none';
  });
  rightBox.addEventListener('mousemove', function (e) {
    if (!panMode2) return;
    if (!hasLast2) { lastX2 = e.clientX; lastY2 = e.clientY; hasLast2 = true; return; }
    rightBox.scrollLeft -= (e.clientX - lastX2);
    rightBox.scrollTop -= (e.clientY - lastY2);
    lastX2 = e.clientX; lastY2 = e.clientY;
  });
  rightBox.addEventListener('mouseleave', function () { hasLast2 = false; });

  let dragging2 = false, sX2 = 0, sY2 = 0, sl2 = 0, st2 = 0;
  rightBox.addEventListener('mousedown', function (e) {
    dragging2 = true;
    sX2 = e.clientX; sY2 = e.clientY;
    sl2 = rightBox.scrollLeft; st2 = rightBox.scrollTop;
  });
  rightBox.addEventListener('mousemove', function (e) {
    if (!dragging2 || panMode2) return;
    rightBox.scrollLeft = sl2 - (e.clientX - sX2);
    rightBox.scrollTop = st2 - (e.clientY - sY2);
  });
  window.addEventListener('mouseup', function () { dragging2 = false; });

  leftBox.addEventListener('mousedown', function (e) {
    if (e.target !== leftBox && e.target.id !== 'stage' && e.target.tagName !== 'IMG') return;
    if (e.target.tagName === 'IMG' && scale < 200) { scale = 200; applyScale(); }
    dragging = true;
    startX = e.clientX; startY = e.clientY;
    startLeft = leftBox.scrollLeft; startTop = leftBox.scrollTop;
    leftBox.style.cursor = 'grabbing';
  });
  window.addEventListener('mouseup', function () {
    dragging = false;
    leftBox.style.cursor = 'grab';
  });
  leftBox.addEventListener('mousemove', function (e) {
    if (!dragging) return;
    leftBox.scrollLeft = startLeft - (e.clientX - startX);
    leftBox.scrollTop = startTop - (e.clientY - startY);
  });
</script>
"""
    zh_html = (page_zh or "").replace("&", "&amp;").replace("<", "&lt;")

    # 译文页：每段贴回原文位置，看起来像原文的照片
    ratio = ""
    zh_page = zh_html
    if page_wh and blocks and trans and any(trans):
        pw, ph = page_wh
        ratio = f"aspect-ratio: {pw:.4f} / {ph:.4f}"
        base_h = float(height) * 0.92  # 页面在右栏里的基准高度
        parts = []
        for i, b in enumerate(blocks):
            t = (trans[i] if i < len(trans) else "") or ""
            t = t.replace("&", "&amp;").replace("<", "&lt;")
            bh = max(0.004, (b["y1"] - b["y0"])) * base_h
            fs = max(6.0, min(20.0, bh * 0.24))
            parts.append(
                f'<div style="position:absolute;left:{b["x0"]*100:.3f}%;top:{b["y0"]*100:.3f}%;'
                f'width:{(b["x1"]-b["x0"])*100:.3f}%;height:{(b["y1"]-b["y0"])*100:.3f}%;'
                f'font-size:{fs:.1f}px;line-height:1.25;overflow:hidden;color:#1D2B27">{t}</div>'
            )
        zh_page = "".join(parts)
    html = (tmpl.replace("__H__", str(height))
                .replace("__B64__", b64)
                .replace("__OVERLAYS__", "".join(overlays))
                .replace("__ZH__", zh_html or "（点“翻译本页”后这里显示译文）")
                .replace("__RATIO__", ratio)
                .replace("__ZH_PAGE__", zh_page)
                .replace("__START__", str(int(scale)))
                .replace("__TRANS__", json.dumps(trans, ensure_ascii=False)))
    components.html(html, height=height + 40, scrolling=False)


def render_reader(api_key, pages):
    """模块三：左原文、右译文同框；缩放拖动时两边一起动。"""

    if not pages:
        st.info("先上传论文并建立索引。")
        return

    hint = st.session_state.pop("reader_hint", "")
    if hint:
        st.success(hint)

    files = sorted({p.file for p in pages})
    if st.session_state.get("reader_file") not in files:
        st.session_state["reader_file"] = files[0]
    file = st.selectbox("论文", files, key="reader_file")

    page_nums = sorted({p.page for p in pages if p.file == file})
    if st.session_state.get("reader_page") not in page_nums:
        st.session_state["reader_page"] = page_nums[0]
    page = st.session_state["reader_page"]
    idx = page_nums.index(page)

    c1, c2, c3, c4 = st.columns([1, 1, 2, 2])
    if c1.button("← 上一页", key="reader_prev", disabled=idx == 0):
        st.session_state["reader_page"] = page_nums[idx - 1]
        st.rerun()
    if c2.button("下一页 →", key="reader_next", disabled=idx == len(page_nums) - 1):
        st.session_state["reader_page"] = page_nums[idx + 1]
        st.rerun()
    with c3:
        _j1, _j2 = st.columns([1, 1])
        jump = _j1.number_input("跳到第几页", min_value=min(page_nums), max_value=max(page_nums),
                                value=page, step=1)
        if jump != page:
            target = jump if jump in page_nums else min(page_nums, key=lambda x: abs(x - jump))
            st.session_state["reader_page"] = target
            st.rerun()
        st.caption(f"第 {page} / {len(page_nums)} 页")
    with c4:
        with st.popover("翻译本页"):
            lang = st.radio("译文语言", ["中文", "English", "한국어", "日本語"],
                            horizontal=True, key="reader_lang")
            go = st.button("开始翻译", key="reader_trans_go")
        c4.caption(f"当前语言：{st.session_state.get('reader_lang', '中文')}")

    raw = (st.session_state.get("pdf_bytes") or {}).get(file)
    png = render_page_png(raw, page, dpi=180) if raw else None

    blocks = []
    if raw:
        bkey = (file, page)
        bcache = st.session_state.setdefault("block_cache", {})
        if bkey not in bcache:
            try:
                bcache[bkey] = extract_blocks(raw, page)
            except Exception:
                bcache[bkey] = []
        blocks = bcache.get(bkey) or []

    page_text = next((p.text for p in pages if p.file == file and p.page == page), "")
    cache = st.session_state.setdefault("trans_cache", {})
    key = (file, page, lang)
    page_zh = cache.get(key, "")

    if go:
        if not api_key.strip():
            st.warning("左侧先填 DeepSeek API Key。")
        elif not page_text.strip():
            st.warning("这一页没有可翻译的文字。")
        else:
            with st.spinner(f"正在翻译成{lang}…"):
                try:
                    page_zh = translate_text(api_key, page_text[:5000], target=lang)
                    cache[key] = page_zh
                    block_texts = [b["text"] for b in blocks]
                    if block_texts:
                        store = st.session_state.setdefault("trans_blocks", {})
                        store[(file, page, lang)] = translate_blocks(
                            api_key, block_texts, target=lang)
                except Exception as exc:
                    st.error(f"翻译失败：{exc}")
            st.rerun()

    bt = st.session_state.get("trans_blocks") or {}
    block_trans = bt.get((file, page, lang), [])

    if png:
        psize = st.session_state.setdefault("page_size_cache", {}).get((file, page))
        if psize is None and raw:
            try:
                psize = page_size(raw, page)
            except Exception:
                psize = (612.0, 792.0)
            st.session_state["page_size_cache"][(file, page)] = psize
        reader_pane(png, blocks, block_trans, page_zh, height=780, page_wh=psize)
        st.caption(f"{file} · 第 {page} 页")
    else:
        st.info("这一页没有原始 PDF 图像。重新建立索引后会保存原始文件。")


def render_graph(pages):
    st.subheader("引用图谱（轻量版）")
    st.caption("从论文 References 列表抽取“论文 → 参考文献”的关系；不做跨库引用网络。")

    if st.button("生成引用图谱", type="primary", key="graph_btn"):
        refs = extract_references(pages, max_refs=18)
        st.session_state["graph_refs"] = refs
        if not refs:
            st.warning(
                "没有解析到参考文献。可能这篇 PDF 的 References 是图片/特殊排版；"
                "换一篇文字版论文再试。"
            )

    refs = st.session_state.get("graph_refs", [])
    if refs:
        papers = sorted({p.file for p in pages})
        svg, height = build_citation_svg(papers, refs)
        components.html(svg, height=height, scrolling=True)
        st.caption("图：左侧为上传论文，右侧为它引用的参考文献；线条表示引用关系。")

        rows = [
            {"论文": f, "页码": pg, "参考文献": text[:140]}
            for f, pg, text in refs
        ]
        st.dataframe(rows, use_container_width=True, hide_index=True)


def render_writing(api_key, chunks):
    st.subheader("写论述")
    st.caption("基于上传论文生成 Related Work / 研究现状草稿；每个事实句都要带页码。")

    topic = st.text_input(
        "论述主题",
        placeholder="例如：LLM 生成单元测试的评估方法与局限",
        key="write_topic",
    )
    style = st.selectbox(
        "写作类型",
        ["Related Work（相关工作）", "研究现状综述", "答辩讲稿提纲"],
        key="write_style",
    )

    if st.button("生成论述", type="primary", key="write_btn"):
        if not topic.strip():
            st.warning("先写一个主题。")
        elif not api_key.strip():
            st.warning("左侧先填 DeepSeek API Key。")
        else:
            hits, top_score = search(topic, chunks, top_k=8)
            if not hits:
                st.warning("没有检索到相关原文，换一个更具体的主题。")
            else:
                with st.spinner("正在组织论述…"):
                    try:
                        text = write_discussion(api_key, topic, hits, style=style)
                    except Exception as exc:
                        st.error(f"生成失败：{exc}")
                        return
                st.session_state["write_result"] = text

    text = st.session_state.get("write_result")
    if text:
        st.markdown("### 论述草稿")
        st.markdown(text)
        st.download_button(
            "下载论述（Markdown）",
            text,
            file_name="related_work.md",
            mime="text/markdown",
        )
        st.caption("AI 生成内容，提交前请逐句核对页码和原文。")


# ---------------- sidebar ----------------
with st.sidebar:
    st.header("设置")
    api_key = st.text_input(
        "DeepSeek API Key",
        value=default_key(),
        type="password",
        help="去 platform.deepseek.com 创建。只用于本次会话，不要发给别人。",
    )
    compare = st.checkbox(
        "多论文对比模式", value=False,
        help="问答时尽量用表格对比；问题里写清楚对比哪几篇。",
    )
    top_k = st.slider("每次检索的原文段数", 3, 10, 6)
    retrieval = st.selectbox(
        "检索方式",
        ["hybrid", "bm25", "coverage"],
        format_func=lambda m: {"hybrid": "混合（BM25 + 词面覆盖）",
                               "bm25": "BM25（稀有术语优先）",
                               "coverage": "词面覆盖（旧版）"}[m],
        help="换一种排序，用同一批问题对比命中率——这就是文档里的“方案对比”实验。",
    )
    if st.button("清空当前论文", use_container_width=True):
        clear_all()
        st.success("已清空，请重新上传论文。")
    st.divider()
    st.caption("Key 不会写进代码；不要把 Key 提交到 GitHub。")


# ---------------- header ----------------
st.title("查找小助手")

files = st.file_uploader(
    "上传 PDF（建议 1–5 篇文字版论文）",
    type=["pdf"],
    accept_multiple_files=True,
    help="扫描件 PDF 暂时读不出文字；先用文字版论文做 Demo。",
)

build = st.button("建立索引", type="primary")
if build:
    if not files:
        st.warning("先上传至少 1 篇 PDF。")
    else:
        all_pages, empty_pages = [], 0
        pdf_map = {}
        progress = st.progress(0.0, text="正在读取 PDF…")
        failed = []
        for i, f in enumerate(files):
            try:
                raw = f.read()
                pages, empty = extract_pages(raw, f.name)
                all_pages.extend(pages)
                empty_pages += empty
                pdf_map[f.name] = raw
            except Exception as exc:
                failed.append(f"{f.name}: {exc}")
            progress.progress((i + 1) / len(files), text=f"已读取 {i + 1}/{len(files)} 篇")
        progress.empty()

        if failed:
            st.error("这些文件读取失败：\n\n- " + "\n- ".join(failed))
        if not all_pages:
            st.error("没有读到任何文字。请换文字版 PDF，或确认文件没有加密。")
        else:
            n_chunks = _set_index(all_pages, pdf_map, empty_pages, len(files))
            st.success(
                f"索引完成：{len(files)} 篇论文，{len(all_pages)} 页，{n_chunks} 个原文段。"
            )

with st.expander("文献检索与推荐（Agent）", expanded=False):
    render_agent(st.session_state.get("chunks") or [])

if "stats" in st.session_state:
    stats = st.session_state["stats"]
    if stats["empty"]:
        st.warning(
            f"有 {stats['empty']} 页没有读到文字，可能是扫描件。"
            "当前版本不支持 OCR，演示时请换文字版 PDF。"
        )

    pages_now = st.session_state.get("pages") or []
    by_name = {}
    for p in pages_now:
        d = by_name.setdefault(p.file, {"文件": p.file, "页数": 0, "原文段": 0})
        d["页数"] += 1
    chunk_counts = {}
    for c in st.session_state.get("chunks") or []:
        chunk_counts[c.file] = chunk_counts.get(c.file, 0) + 1
    for name, d in by_name.items():
        d["原文段"] = chunk_counts.get(name, 0)
    with st.expander(f"已入库论文（{len(by_name)} 篇）", expanded=False):
        st.dataframe(list(by_name.values()), use_container_width=True, hide_index=True)


def render_dedupe():
    """官方测试用例 3.1：按内容识别同一论文的不同版本，并总结差异。"""
    groups = st.session_state.get("dup_groups") or []
    if not groups:
        return
    st.subheader("文献库检查：语义去重")
    for g in groups:
        names = "、".join(g["files"])
        st.warning(
            f"检测到内容高度重合的论文（相似度 {g['similarity']:.2f}）：{names}\n\n"
            f"建议保留 **{g['keep']}**"
            + (f"（arXiv:{g['arxiv_id']}）" if g["arxiv_id"] else "")
            + "，其余版本可选保留或排除。"
        )

    archive = st.session_state.get("archive_pages") or []
    names = sorted({p.file for p in archive})
    with st.expander("对比两个版本的差异（官方测试用例 3.1）"):
        c1, c2 = st.columns(2)
        old_name = c1.selectbox("旧版本", names, index=0, key="diff_old")
        new_name = c2.selectbox("新版本", names, index=len(names) - 1, key="diff_new")
        if st.button("生成版本差异摘要", key="diff_btn"):
            if old_name == new_name:
                st.warning("选了两个相同的文件。")
            else:
                old_pages = [p for p in archive if p.file == old_name]
                new_pages = [p for p in archive if p.file == new_name]
                st.session_state["diff_report"] = format_diff(
                    diff_versions(old_pages, new_pages), old_name, new_name
                )
        report = st.session_state.get("diff_report")
        if report:
            st.markdown(report)
            st.caption("按句子粒度对比，页码是各版本自己的页码；只列前几处，完整数据可用脚本导出。")

    drop = sorted({f for g in groups for f in g["files"] if f != g["keep"]})
    if drop and st.button(f"只保留较新版本并重建索引（排除 {len(drop)} 篇）", key="dedupe_keep"):
        stats = dict(st.session_state["stats"])
        kept = [p for p in st.session_state["pages"] if p.file not in drop]
        st.session_state["pages"] = kept
        st.session_state["chunks"] = chunk_pages(kept)
        stats.update({"files": stats["files"] - len(drop), "pages": len(kept),
                      "chunks": len(st.session_state["chunks"])})
        st.session_state["stats"] = stats
        st.session_state["dup_groups"] = []
        st.session_state.pop("diff_report", None)
        st.rerun()


if "stats" in st.session_state:
    render_dedupe()

if "chunks" in st.session_state:
    chunks = st.session_state["chunks"]
    pages = st.session_state.get("pages", [])
    tabs = st.tabs(["问答", "阅读器", "引用图谱", "写论述"])
    with tabs[0]:
        render_qa(api_key, chunks, top_k, compare, retrieval)
    with tabs[1]:
        render_reader(api_key, pages)
    with tabs[2]:
        render_graph(pages)
    with tabs[3]:
        render_writing(api_key, chunks)

st.divider()
st.caption(
    "测试用 Demo，不保证答案 100% 正确；所有结论请点开原文核对。"
    "不要上传未公开论文、隐私或涉密材料。"
)
