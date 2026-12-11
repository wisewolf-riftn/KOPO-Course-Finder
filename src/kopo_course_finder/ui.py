"""Gradio 조회 화면. 데이터 적재·파일·키 조회 API는 노출하지 않는다."""

import threading
import html
import unicodedata
import re
import base64

import sqlglot
from pathlib import Path

import gradio as gr
import pandas as pd

from .conversation import Session



# 검색 결과 표 전용: 실제 조회값을 HTML에서 안전하게 표시한다.
# 데이터베이스·SQL 실행 로직은 변경하지 않는다.
COLUMN_LABELS = {
    "year": "연도", "semester": "학기", "grade": "학년",
    "is_ncs": "NCS", "course_no": "강좌번호",
    "dept": "학과", "major": "전공", "day_night": "주야",
    "subject_code": "과목코드", "subject_name": "과목명",
    "section": "분반", "professor": "담당교수",
}



def _text_cell(value):
    if value is None:
        return "—"
    try:
        if pd.isna(value):
            return "—"
    except (TypeError, ValueError):
        pass
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _display_units(value):
    # 글자 길이뿐 아니라 한글의 표시 폭도 대략 반영한다.
    return sum(2 if unicodedata.east_asian_width(c) in ("W", "F") else 1 for c in str(value))


def _result_html(frame):
    if frame is None or frame.empty:
        return (
            '<div class="course-table-empty">'
            '<span class="empty-ico" aria-hidden="true">⌕</span>'
            '<strong>아직 조회 결과가 없습니다</strong>'
            '<small>위에서 강좌에 대해 질문하거나 예시 질문을 선택해 주세요.</small>'
            '</div>'
        )
    headers = [COLUMN_LABELS.get(str(col), str(col)) for col in frame.columns]
    records = [[_text_cell(v) for v in row] for row in frame.itertuples(index=False, name=None)]
    widths = []
    for index, title in enumerate(headers):
        samples = [row[index] for row in records[:50]]
        longest = max([_display_units(title)] + [_display_units(text) for text in samples])
        widths.append(min(300, max(94, longest * 9 + 28)))
    cols = ''.join(f'<col style="width:{w}px;min-width:{w}px">' for w in widths)
    head = ''.join(f'<th scope="col">{html.escape(str(t))}</th>' for t in headers)
    body = ''.join(
        '<tr>' + ''.join(
            f'<td title="{html.escape(value, quote=True)}">{html.escape(value)}</td>'
            for value in row
        ) + '</tr>'
        for row in records
    )
    return (
        '<div class="course-result-head">'
        f'<strong>조회 결과 <em>{len(records)}건</em></strong>'
        '<span>열이 많으면 표를 좌우로 스크롤할 수 있습니다.</span>'
        '</div>'
        '<div class="course-table-scroll" role="region" tabindex="0" aria-label="강좌 조회 결과 표">'
        f'<table class="course-result-table"><colgroup>{cols}</colgroup>'
        f'<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'
        '</div>'
    )




# UI-only rendering. Neither the SQL engine nor conversation state changes.
_SQL_TOKENS = re.compile(
    r"(?P<comment>--[^\n]*|/\*[\s\S]*?\*/)"
    r"|(?P<string>'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\")"
    r"|(?P<number>\b\d+(?:\.\d+)?\b)"
    r"|(?P<word>[A-Za-z_][A-Za-z_0-9]*)", re.MULTILINE,
)
_SQL_KEYWORDS = set("SELECT FROM WHERE AND OR NOT NULL IS IN ON AS WITH GROUP BY ORDER HAVING LIMIT OFFSET ASC DESC DISTINCT CASE WHEN THEN ELSE END LIKE BETWEEN UNION ALL JOIN LEFT RIGHT INNER OUTER CROSS EXISTS".split())
_SQL_FUNCTIONS = set("COUNT SUM ROUND AVG MIN MAX COALESCE IFNULL NULLIF LOWER UPPER SUBSTR CAST ABS LENGTH DATE STRFTIME".split())


def _highlight_sql(sql):
    parts = []
    last = 0
    for token in _SQL_TOKENS.finditer(sql):
        parts.append(html.escape(sql[last:token.start()]))
        plain = token.group(0)
        kind = token.lastgroup
        color = None
        if kind == 'word':
            upper = plain.upper()
            color = 'sql-kw' if upper in _SQL_KEYWORDS else ('sql-fn' if upper in _SQL_FUNCTIONS else None)
        else:
            color = {'comment': 'sql-comment', 'string': 'sql-str', 'number': 'sql-number'}.get(kind)
        escaped = html.escape(plain)
        parts.append(f'<span class="{color}">{escaped}</span>' if color else escaped)
        last = token.end()
    parts.append(html.escape(sql[last:]))
    return ''.join(parts)


def _pretty_sql(sql):
    if not sql:
        return ''
    try:
        tree = sqlglot.parse_one(sql, read='sqlite')
        if tree is not None:
            return tree.sql(dialect='sqlite', pretty=True)
    except Exception:  # formatting is optional; never changes SQL execution or copy
        pass
    return sql


def _sql_panel(sql):
    """Show a read-only SQL inspector; copy always uses exact executed SQL."""
    sql = str(sql or '')
    encoded = base64.b64encode(sql.encode('utf-8')).decode('ascii')
    pretty = _highlight_sql(_pretty_sql(sql)) if sql else '<span class="sql-placeholder">조회 후 실제 실행된 SQL이 표시됩니다.</span>'
    disabled = ' disabled aria-disabled="true"' if not sql else ''
    return (
        '<div class="kopo-sql-host">'
        '<button type="button" class="kopo-sql-open">'
        '<span class="kopo-sql-link-icon">&lt;/&gt;</span>'
        '<span><strong>실행한 SQL 확인</strong><small>실제 조회에 사용된 읽기 전용 SQL 보기</small></span>'
        '<span class="kopo-open-arrow">보기 →</span></button>'
        '<div class="kopo-sql-overlay" aria-hidden="true">'
        '<div class="kopo-sql-dialog" role="dialog" aria-modal="true" aria-label="실행한 SQL" '
        f'data-raw-sql="{encoded}">'
        '<div class="kopo-sql-dialog-head"><div><span>QUERY INSPECTOR</span>'
        '<h2>실행한 SQL</h2></div>'
        '<button type="button" class="kopo-sql-close" aria-label="닫기">×</button></div>'
        '<div class="kopo-sql-note"><span class="kopo-note-check">✓</span>'
        '<div><strong>읽기 전용 SQL 확인</strong><p>조회에 사용한 검증된 SELECT SQL입니다.</p></div></div>'
        '<div class="kopo-sql-editor"><div class="kopo-sql-editor-head">'
        '<span>SQL</span><small>보기용 자동 정렬 · 복사 시 원본 SQL</small></div>'
        f'<div class="kopo-sql-scroll" tabindex="0" role="region" aria-label="실행한 SQL 코드"><pre><code>{pretty}</code></pre></div></div>'
        '<div class="kopo-sql-dialog-foot">'
        '<span class="kopo-copy-status" role="status" aria-live="polite"></span>'
        '<button type="button" class="kopo-sql-dismiss">닫기</button>'
        f'<button type="button" class="kopo-sql-copy"{disabled}>SQL 복사</button></div>'
        '</div></div></div>'
    )



def _settings_cards_and_guide(coverage, departments, total_courses):
    """Two equally sized launch cards + safe static guide overlay.

    Department names are rendered as text, never interpreted as HTML.
    """
    names = sorted({str(item) for item in departments if str(item).strip()})
    dept_html = "".join(f"<li>{html.escape(name)}</li>" for name in names)
    safe_coverage = html.escape(coverage)
    total = f"{int(total_courses):,}"
    return f"""
    <div class="kopo-settings-cards" role="group" aria-label="검색 도움말 및 Gemini 설정">
      <button type="button" class="kopo-setting-card" data-settings-modal="guide"
        aria-haspopup="dialog" aria-label="조회 가능한 학과와 사용 방법 열기">
        <span class="kopo-setting-icon" aria-hidden="true">?</span>
        <span class="kopo-setting-copy"><strong>조회 가능한 학과와 사용 방법</strong>
          <small>검색 방법과 제공 데이터 확인</small></span>
        <span class="kopo-setting-arrow" aria-hidden="true">↗</span>
      </button>
      <button type="button" class="kopo-setting-card" data-settings-modal="gemini"
        aria-haspopup="dialog" aria-label="Gemini 후속 질문 설정 열기">
        <span class="kopo-setting-icon" aria-hidden="true">✧</span>
        <span class="kopo-setting-copy"><strong>Gemini 후속 질문 설정</strong>
          <small>API 키 적용 및 해제</small></span>
        <span class="kopo-setting-arrow" aria-hidden="true">↗</span>
      </button>
    </div>
    <div class="kopo-guide-overlay kopo-settings-overlay" aria-hidden="true">
      <section class="kopo-guide-dialog kopo-settings-dialog" role="dialog" aria-modal="true"
        aria-label="강좌 조회 이용 안내" tabindex="-1">
        <header class="kopo-settings-dialog-head"><div>
          <span>COURSE GUIDE</span><h2>강좌 조회 이용 안내</h2>
        </div><button type="button" class="kopo-settings-close" aria-label="이용 안내 닫기">×</button></header>
        <div class="kopo-guide-body">
          <div class="kopo-guide-summary">
            <span class="kopo-guide-summary-icon" aria-hidden="true">i</span>
            <div><strong>수집 자료를 기준으로 강좌를 찾아보세요.</strong>
              <p>{safe_coverage}학년도 · {len(names)}개 학과 · {total}개 강좌</p></div>
          </div>
          <section class="kopo-guide-section"><h3><span>01</span> 사용 방법</h3>
            <ol class="kopo-guide-steps">
              <li>
                <strong class="kopo-guide-step-title">조회 범위 선택</strong>
                <p class="kopo-guide-step-description">학년도와 학과를 선택해 검색 범위를 좁히세요. 전체 자료를 검색하려면 ‘전체 학년도’와 ‘전체 학과’를 선택하세요.</p>
              </li>
              <li>
                <strong class="kopo-guide-step-title">강좌 검색</strong>
                <p class="kopo-guide-step-description">한국어로 질문하거나 예시 질문을 누른 후 ‘조회’를 선택하세요. 질문 없이 필터 조건만으로도 조회할 수 있습니다.</p>
              </li>
              <li>
                <strong class="kopo-guide-step-title">조회 결과 확인</strong>
                <p class="kopo-guide-step-description">강좌명, 학과, 학년·학기, NCS 여부 등을 표로 볼 수 있습니다. ‘실행한 SQL 확인’을 누르면 실제 조회에 사용된 SQL을 확인하고 복사할 수 있습니다.</p>
              </li>
              <li>
                <strong class="kopo-guide-step-title">후속 질문하기</strong>
                <p class="kopo-guide-step-description">이전 결과를 바탕으로 “그중 NCS 강좌만 보여줘”처럼 질문할 수 있습니다. 맥락이 필요한 후속 질문에는 Gemini API 키 설정이 필요합니다.</p>
              </li>
              <li>
                <strong class="kopo-guide-step-title">새 검색과 초기화</strong>
                <p class="kopo-guide-step-description">‘새 조회’를 선택하면 이전 조건을 이어받지 않습니다. ‘대화 및 결과 초기화’를 누르면 결과와 검색 기록을 지웁니다.</p>
              </li>
            </ol>
          </section>
          <section class="kopo-guide-section"><h3><span>02</span> 조회 가능한 학과</h3>
            <p class="kopo-guide-description">등록된 학과 {len(names)}개 · 학과별 개설 학년도와 학기는 다를 수 있습니다.</p>
            <ul class="kopo-guide-depts">{dept_html}</ul>
          </section>
          <section class="kopo-guide-section"><h3><span>03</span> 조회 정보 및 유의사항</h3>
            <div class="kopo-guide-facts">
              <div><span>수집 학년도</span><strong>{safe_coverage}</strong></div>
              <div><span>개설강좌</span><strong>{total}건</strong></div>
              <div><span>표시 건수</span><strong>최대 200행</strong></div>
            </div>
            <ul class="kopo-guide-notes">
              <li>강좌 수는 분반 단위이며, 과목 수와 다를 수 있습니다.</li>
              <li>교수명은 개인정보 보호를 위해 가명으로 표시됩니다.</li>
              <li>학점·수강 인원·시간·강의실 정보는 제공하지 않습니다.</li>
              <li>과목명 등 검색어는 ‘파이썬’처럼 따옴표로 감싸 주면 좋습니다.</li>
              <li>AI가 생성한 SQL과 결과가 질문 의도에 맞는지 확인해 주세요.</li>
            </ul>
          </section>
        </div>
        <footer class="kopo-settings-dialog-foot">
          <button type="button" class="kopo-settings-close bottom">닫기</button>
        </footer>
      </section>
    </div>"""

def _history_html(history):
    """Messages use escaped text so that even malicious questions remain plain text."""
    if not history:
        return (
            '<section class="kopo-chat-window" aria-label="검색 기록">'
            '<div class="kopo-chat-empty">'
            '<span aria-hidden="true">☏</span><strong>아직 검색 기록이 없습니다</strong>'
            '<small>질문을 입력하면 이전 대화가 이곳에 표시됩니다.</small>'
            '</div></section>'
        )
    rows = []
    for item in history[-40:]:
        if not isinstance(item, dict):
            continue
        who = 'user' if item.get('role') == 'user' else 'assistant'
        content = str(item.get('content') or '')
        if len(content) > 12000:
            content = content[:12000] + '…'
        safe = html.escape(content).replace('\n', '<br>')
        speaker = '나' if who == 'user' else '강좌 도우미'
        rows.append(
            f'<div class="kopo-chat-row {who}"><div class="kopo-chat-message-wrap">'
            f'<span class="kopo-chat-speaker">{speaker}</span>'
            f'<div class="kopo-chat-bubble">{safe}</div>'
            '</div></div>'
        )
    return '<section class="kopo-chat-window" aria-label="검색 기록">' + ''.join(rows) + '</section>'


# Event delegation survives Gradio's dynamic HTML component updates.
# JavaScript has no network behavior; clipboard requests only follow a user click.
_UI_HEAD = r"""<script>
(function(){
  if (window.__kopoUiRedesignInstalled) return;
  window.__kopoUiRedesignInstalled = true;
  let returnFocus = null;
  function closeSql(overlay){
    if (!overlay) return;
    overlay.classList.remove('open');
    overlay.setAttribute('aria-hidden','true');
    document.body.classList.remove('kopo-modal-open');
    if (returnFocus && returnFocus.isConnected) returnFocus.focus();
  }
  async function copyText(text){
    if (navigator.clipboard && window.isSecureContext) {
      try { await navigator.clipboard.writeText(text); return true; } catch(e){}
    }
    const area = document.createElement('textarea');
    area.value=text; area.setAttribute('readonly','');
    area.style.cssText='position:fixed;left:-9999px;top:0';
    document.body.appendChild(area); area.select();
    let ok = false;
    try { ok = document.execCommand('copy'); } catch(e){}
    area.remove(); return ok;
  }
  function decodeB64(raw){
    try {
      const bytes=Uint8Array.from(atob(raw||''), c=>c.charCodeAt(0));
      return new TextDecoder('utf-8').decode(bytes);
    } catch(e){ return ''; }
  }
  document.addEventListener('click', async (event)=>{
    const target = event.target instanceof Element ? event.target : null;
    if (!target) return;
    const launch=target.closest('.kopo-sql-open');
    if (launch) {
      const overlay=launch.closest('.kopo-sql-host')?.querySelector('.kopo-sql-overlay');
      if (overlay) {
        returnFocus=launch;
        overlay.classList.add('open');
        overlay.setAttribute('aria-hidden','false');
        document.body.classList.add('kopo-modal-open');
        overlay.querySelector('.kopo-sql-close')?.focus();
      }
      return;
    }
    const close=target.closest('.kopo-sql-close, .kopo-sql-dismiss');
    if (close) { closeSql(close.closest('.kopo-sql-overlay')); return; }
    if (target.classList.contains('kopo-sql-overlay')) {
      closeSql(target); return;
    }
    const copy=target.closest('.kopo-sql-copy');
    if (copy) {
      let encoded = copy.getAttribute('data-copy');
      if (encoded===null) encoded=copy.closest('.kopo-sql-dialog')?.getAttribute('data-raw-sql');
      const ok=await copyText(decodeB64(encoded));
      const status=copy.closest('.kopo-sql-dialog')?.querySelector('.kopo-copy-status');
      if (status) status.textContent = ok ? 'SQL 복사 완료 ✓' : '복사 실패 · SQL을 직접 선택해 주세요';
      else { const old=copy.textContent; copy.textContent=ok?'복사 완료 ✓':'복사 실패'; setTimeout(()=>{copy.textContent=old;},1600); }
    }
  });
  document.addEventListener('keydown', (e)=>{
    if(e.key==='Escape') closeSql(document.querySelector('.kopo-sql-overlay.open'));
  });
})();
</script>"""


# Settings modal events are delegated so Gradio updates do not remove them.
# API keys remain exclusively in the existing Gradio password component.
_UI_HEAD += r"""<script>
(function(){
  if(window.__kopoSettingsPopupsBound) return;
  window.__kopoSettingsPopupsBound=true;
  let opener=null;
  function overlayFor(kind){
    return document.querySelector(kind==='guide' ? '.kopo-guide-overlay' : '#kopo-gemini-overlay');
  }
  function closePopup(target){
    if(!target) return;
    target.classList.remove('open');
    target.setAttribute('aria-hidden','true');
    if(!document.querySelector('.kopo-settings-overlay.open, .kopo-sql-overlay.open')){
      document.body.classList.remove('kopo-modal-open');
    }
    if(opener && opener.isConnected) opener.focus();
  }
  function showPopup(kind, button){
    const target=overlayFor(kind);
    if(!target) return;
    opener=button;
    target.classList.add('open');
    target.setAttribute('aria-hidden','false');
    target.setAttribute('role','dialog');
    target.setAttribute('aria-modal','true');
    document.body.classList.add('kopo-modal-open');
    const closeButton=target.querySelector('.kopo-settings-close');
    if(closeButton) closeButton.focus();
  }
  document.addEventListener('click', e=>{
    const node=e.target instanceof Element ? e.target : null;
    if(!node) return;
    const btn=node.closest('[data-settings-modal]');
    if(btn){ showPopup(btn.getAttribute('data-settings-modal'),btn); return; }
    const close=node.closest('.kopo-settings-close');
    if(close){ closePopup(close.closest('.kopo-settings-overlay')); return; }
    if(node.matches('.kopo-guide-overlay, #kopo-gemini-overlay')) closePopup(node);
  });
  document.addEventListener('keydown', e=>{
    if(e.key!=='Escape') return;
    const opened=document.querySelector('.kopo-settings-overlay.open');
    if(opened){ e.preventDefault(); closePopup(opened); }
  });
})();
</script>"""

def _status_html(text, *, loading=False):
    """Accessible, light-weight status; loading uses a small circular spinner."""
    safe = html.escape(str(text))
    if loading:
        return (
            '<div class="kopo-query-status is-loading" role="status" aria-live="polite">'
            '<span class="kopo-circle-spinner" aria-hidden="true"></span>'
            f'<span>{safe}</span></div>'
        )
    return (
        '<div class="kopo-query-status" role="status" aria-live="polite">'
        '<span class="kopo-status-dot" aria-hidden="true"></span>'
        f'<span>{safe}</span></div>'
    )


def build_app(conversation, metadata):
    sessions = {}
    registry_lock = threading.Lock()

    def dispose(session):
        if not isinstance(session, Session):
            return
        with registry_lock:
            sessions.pop(session.session_id, None)
        session.reset(release_key=True)

    def register(session, request):
        if session is None:
            session = Session()
        if request.session_hash:
            session.session_id = request.session_hash
            with registry_lock:
                sessions[request.session_hash] = session
        return session

    def unload(request: gr.Request):
        with registry_lock:
            session = sessions.pop(request.session_hash, None)
        if session is not None:
            session.reset(release_key=True)

    def submit(
        question,
        new_query,
        session,
        year,
        department,
        request: gr.Request,
    ):
        session = register(session, request)
        yield (
            session,
            _history_html(session.history),
            "질문을 확인하고 있습니다…",
            question,
            "",
            gr.skip(),
            gr.skip(),
            _status_html("강좌를 조회하고 있습니다…", loading=True),
        )
        try:
            # The dropdown submits readable strings (e.g. "2025학년도").
            # Convert them back to the engine's original int/None, str/None form.
            selected_year = None
            if year and year != "전체 학년도":
                selected_year = int(str(year).removesuffix("학년도"))
            selected_department = None if department in (None, "", "전체 학과") else department
            turn = conversation.ask(
                session,
                question,
                new_query=new_query,
                year=selected_year,
                department=selected_department,
                on_stage=None,
            )
        except Exception:
            # 외부 SDK·개발 예외의 세부 내용은 화면/로그에 노출하지 않는다.
            yield (
                session,
                _history_html(session.history),
                "처리하지 못했습니다. 잠시 후 다시 시도해 주세요.",
                question,
                "",
                gr.skip(),
                gr.skip(),
                _status_html("처리 오류"),
            )
            return
        if turn.status == "cancelled":
            return
        if turn.result is None:
            frame, sql = gr.skip(), gr.skip()
            message = turn.message
            if session.last:
                message += "\n아래 표와 SQL은 마지막으로 성공한 조회 결과입니다."
        else:
            frame = _result_html(pd.DataFrame(turn.result.rows, columns=turn.result.columns))
            sql = _sql_panel(turn.result.sql)
            message = turn.message
        yield (
            session,
            _history_html(session.history),
            message,
            turn.original,
            turn.question,
            frame,
            sql,
            _status_html(f"상태: {turn.status} · 이번 질문 Gemini 호출: {turn.api_calls}회"),
        )

    def set_key(value, session, request: gr.Request):
        session = register(session, request)
        value = value.strip()
        if not value or len(value) > 512:
            return session, "", "키를 올바르게 입력해 주세요."
        session.api_key = value
        return (
            session,
            "",
            "키를 세션 메모리에 보관했습니다. 실제 호출 시 유효성을 확인합니다.",
        )

    def release_key(session, request: gr.Request):
        session = register(session, request)
        session.api_key = ""
        return session, "", "키를 해제했습니다. 독립 질문은 계속 조회할 수 있습니다."

    def reset(session, request: gr.Request):
        session = register(session, request)
        session.reset()
        return (
            session,
            _history_html([]),
            "대화와 결과를 초기화했습니다.",
            "",
            "",
            _result_html(None),
            _sql_panel(""),
            _status_html("준비"),
            "",
            False,
            "전체 학년도",
            "전체 학과",
        )

    years = sorted({row["year"] for row in metadata["coverage"]})
    coverage = ", ".join(map(str, years)) or "없음"
    examples = [
        "2025년 1학기 인공지능소프트웨어과 2학년 강좌를 보여줘.",
        "과목명에 '파이썬'이 들어가는 강좌를 찾아줘.",
        "2025년 1학기 학과별 강좌 수를 알려줘.",
        "연도별 NCS 강좌 비율을 보여줘.",
    ]
    assets = Path(__file__).resolve().parents[2] / "assets"
    css = (assets / "ui.css").read_text(encoding="utf-8")
    logo = (assets / "polytech_logo.svg").read_text(encoding="utf-8")
    logo = re.sub(r'\s(?:width|height)="[^"]*"', '', logo, count=2)
    logo = logo.replace('<svg ', '<svg width="44" height="44" style="width:44px;height:44px;max-width:44px;max-height:44px" ', 1)
    year_range = f"{years[0]}–{years[-1]}" if years else "자료 없음"
    theme = gr.themes.Base(
        primary_hue="blue",
        neutral_hue="slate",
        font=["Pretendard", "Noto Sans KR", "Malgun Gothic", "sans-serif"],
    )
    with gr.Blocks(
        title="KOPO Course Finder", theme=theme, css=css, head=_UI_HEAD, analytics_enabled=False
    ) as app:
        state = gr.State(value=Session(), time_to_live=1800, delete_callback=dispose)
        gr.HTML(
            '<header class="site-brand"><div class="brand-lockup">'
            f'<div class="brand-logo" aria-hidden="true">{logo}</div>'
            "<div><strong>KOREA POLYTECHNICS</strong>"
            "<small>한국폴리텍대학 서울정수캠퍼스 · 개설강좌 조회</small></div></div>"
            '<span class="brand-tag">KOPO COURSE FINDER</span></header>',
            elem_id="brand-header",
        )
        with gr.Column(elem_id="course-content"):
            gr.HTML(
                '<section class="hero-banner"><div class="hero-copy">'
                '<div class="hero-eyebrow">COURSE FINDER</div>'
                "<h1>어떤 강좌를<br>찾으시나요?</h1>"
                "<p>궁금한 강좌를 질문하고, 이전 조회에 이어서 찾아보세요.</p></div>"
                '<div class="hero-scope"><span>COURSE ARCHIVE</span>'
                f"<strong>{metadata['rows']:,}개 강좌</strong>"
                f"<small>{year_range}학년도 수집 자료</small><i></i></div></section>",
                elem_id="hero",
            )
            with gr.Column(elem_id="search-card", elem_classes="course-card"):
                gr.HTML(
                    '<div class="section-head"><span>01</span><div>'
                    "<h2>강좌 찾기</h2>"
                    "<p>학년도·학과를 선택해 조회 범위를 좁힐 수 있어요. 질문 없이 필터만으로도 조회할 수 있습니다.</p>"
                    "</div></div>",
                    elem_classes="section-heading",
                )
                # Each filter is a separate card. Visible caption text is plain HTML,
                # while Gradio remains the sole owner of the dropdown's selected value.
                # This avoids the DOM overlays that previously hid selected values.
                with gr.Row(elem_id="kopo-filters-row"):
                    with gr.Column(elem_classes="kopo-filter-card", min_width=210):
                        gr.HTML('<span class="kopo-filter-caption">학년도</span>')
                        year_filter = gr.Dropdown(
                            choices=["전체 학년도"]
                            + [f"{year}학년도" for year in reversed(years)],
                            value="전체 학년도",
                            label="학년도",
                            show_label=False,
                            container=False,
                            interactive=True,
                            filterable=False,
                            elem_id="year-filter",
                            elem_classes="kopo-filter-standard",
                        )
                    with gr.Column(elem_classes="kopo-filter-card", min_width=210):
                        gr.HTML('<span class="kopo-filter-caption">학과</span>')
                        department_filter = gr.Dropdown(
                            choices=["전체 학과"] + [str(name) for name in metadata["departments"]],
                            value="전체 학과",
                            label="학과",
                            show_label=False,
                            container=False,
                            interactive=True,
                            filterable=False,
                            elem_id="department-filter",
                            elem_classes="kopo-filter-standard",
                        )
                with gr.Row(elem_id="search-row"):
                    question = gr.Textbox(
                        label="강좌 질문",
                        placeholder="예: 2025년 1학기 인공지능소프트웨어과 개설강좌를 보여줘",
                        lines=2,
                        max_length=2000,
                        elem_id="question-input",
                        elem_classes="course-field",
                        scale=7,
                        min_width=260,
                    )
                gr.Examples(
                    examples=[[value] for value in examples],
                    inputs=question,
                    cache_examples=False,
                    label="예시 질문",
                    elem_id="examples",
                )
                with gr.Row(elem_id="query-actions"):
                    run = gr.Button("조회", variant="primary", elem_id="lookup-button", elem_classes="course-button")
                    clear = gr.Button(
                        "대화 및 결과 초기화", elem_classes="course-button",
                        elem_id="reset-button",
                    )
                with gr.Row(elem_id="new-query-line"):
                    new_query = gr.Checkbox(
                        label="새 조회 (이전 조건 사용 안 함)",
                        value=False,
                        elem_id="new-query",
                    )
                gr.HTML(
                    _settings_cards_and_guide(coverage, metadata["departments"], metadata["rows"]),
                    elem_id="settings-cards",
                )
                # Gemini settings must remain genuine Gradio components so the
                # existing per-session key/apply/release callbacks stay intact.
                # CSS hides the overlay until the associated card is clicked.
                with gr.Column(elem_id="kopo-gemini-overlay", elem_classes="kopo-settings-overlay"):
                    with gr.Column(elem_id="kopo-gemini-dialog", elem_classes="kopo-settings-dialog"):
                        gr.HTML(
                            '<header class="kopo-settings-dialog-head"><div>'
                            '<span>AI SETTINGS</span><h2>Gemini 후속 질문 설정</h2>'
                            '</div><button type="button" class="kopo-settings-close" '
                            'aria-label="Gemini 설정 창 닫기">×</button></header>'
                        )
                        gr.HTML(
                            '<div class="kopo-settings-note">'
                            '<span class="kopo-settings-note-icon" aria-hidden="true">i</span>'
                            '<div><strong>Gemini API 키 안내</strong>'
                            '<p>이전 질문을 이어받는 후속 질문을 독립적인 검색 질문으로 정리할 때 사용합니다. '
                            '일반적인 독립 질문은 API 키 없이도 검색할 수 있습니다.</p></div></div>'
                            '<p class="kopo-settings-privacy">후속 질문 해석 시 현재 질문과 마지막 성공 질문·SQL·'
                            '결과 메타데이터가 Google로 전송될 수 있습니다. 전체 결과 표와 원본 엑셀은 '
                            '전송하지 않으며, 입력한 키는 파일에 저장하지 않습니다.</p>'
                        )
                        key = gr.Textbox(
                            label="Gemini API 키",
                            type="password",
                            max_length=512,
                            placeholder="API 키를 입력하세요",
                            elem_id="kopo-gemini-key",
                            elem_classes="course-field",
                        )
                        key_status = gr.Textbox(
                            label="키 상태",
                            value="키가 없습니다. 독립 질문은 조회할 수 있습니다.",
                            interactive=False,
                            elem_id="kopo-gemini-key-status",
                            elem_classes="course-field",
                        )
                        with gr.Row(elem_id="kopo-gemini-actions"):
                            remove_key = gr.Button(
                                "키 해제", elem_id="kopo-gemini-remove",
                                elem_classes="course-button",
                            )
                            apply_key = gr.Button(
                                "키 적용", elem_id="kopo-gemini-apply",
                                elem_classes="course-button", variant="primary",
                            )
                        gr.HTML(
                            '<div class="kopo-settings-dialog-foot">'
                            '<button type="button" class="kopo-settings-close bottom">닫기</button>'
                            '</div>'
                        )
            with gr.Column(elem_id="results-card", elem_classes="course-card"):
                gr.HTML(
                    '<div class="section-head"><span>02</span><div><h2>조회 결과</h2>'
                    "<p>실제 데이터와 실행한 SQL을 함께 확인하세요. 결과는 최대 200행까지 표시합니다.</p>"
                    "</div></div>",
                    elem_classes="section-heading",
                )
                status = gr.HTML(
                    value=_status_html("준비"),
                    elem_id="runtime-status",
                )
                message = gr.Textbox(
                    label="결과 안내",
                    value="학년도·학과를 선택하거나 질문을 입력한 뒤 조회해 주세요.",
                    interactive=False,
                    show_label=False,
                    lines=2,
                    elem_id="result-summary",
                    elem_classes="course-field",
                )
                table = gr.HTML(value=_result_html(None), elem_id="course-table")
                with gr.Accordion(
                    "질문 분석 보기", open=False, elem_classes="course-accordion",
                ):
                    with gr.Row(elem_id="question-details"):
                        original = gr.Textbox(
                            label="사용자 원문",
                            interactive=False,
                            elem_classes="course-field",
                        )
                        rewritten = gr.Textbox(
                            label="SQL 모델에 전달한 질문",
                            interactive=False,
                            elem_classes="course-field",
                        )
                sql = gr.HTML(value=_sql_panel(""), elem_id="sql-inspector")
            with gr.Column(elem_classes="course-card"):
                gr.HTML(
                    '<div class="section-head"><span>03</span><div><h2>검색 기록</h2>'
                    "<p>지금까지의 질문과 안내를 확인하세요.</p></div></div>",
                    elem_classes="section-heading",
                )
                history = gr.HTML(value=_history_html([]), elem_id="search-history")
            gr.HTML(
                '<footer class="site-footer"><strong>KOPO COURSE FINDER</strong>'
                "<span>서울정수캠퍼스 개설강좌 조회 · 교수명은 가명으로 표시됩니다.</span></footer>",
                elem_id="page-footer",
            )
        outputs = [state, history, message, original, rewritten, table, sql, status]
        event = gr.on(
            triggers=[run.click, question.submit],
            fn=submit,
            inputs=[question, new_query, state, year_filter, department_filter],
            outputs=outputs,
            api_name="query",
            concurrency_limit=1,
            concurrency_id="course_queries",
            trigger_mode="once",
            show_progress="hidden",
        )
        apply_key.click(
            set_key, [key, state], [state, key, key_status], api_name=False, queue=False
        )
        remove_key.click(
            release_key, [state], [state, key, key_status], api_name=False, queue=False
        )
        gr.on(
            triggers=[clear.click],
            fn=reset,
            inputs=[state],
            outputs=outputs + [
                question, new_query, year_filter, department_filter,
            ],
            cancels=[event],
            api_name=False,
            queue=False,
            show_progress="hidden",
        )
        app.unload(unload)
    return app
