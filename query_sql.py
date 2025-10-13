# query_sql.py
from __future__ import annotations
import os, re, sys, json, time
from datetime import date, datetime
from typing import List, Tuple, Dict, Any, Optional

import psycopg2

# LangChain + Ollama
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage

# Plot
import matplotlib
matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt


# =========================
# Env
# =========================
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://ollama:11434")
OLLAMA_MODEL    = os.getenv("OLLAMA_MODEL", "sqlcoder-local")

DB_HOST = os.getenv("DB_HOST", "postgres_db")
DB_PORT = int(os.getenv("DB_PORT", "5432"))
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASS = os.getenv("DB_PASSWORD", "postgres")
DB_NAME = os.getenv("DB_NAME", "db_agent")

PLOTS_DIR = os.getenv("PLOTS_DIR", "plots")
ROW_LIMIT_DEFAULT = int(os.getenv("ROW_LIMIT_DEFAULT", "200"))
AUTO_REPAIR_TRIES = int(os.getenv("AUTO_REPAIR_TRIES", "2"))

# Toggle faster behavior & debug prints
FAST_MODE = os.getenv("FAST_MODE", "0") == "1"
DEBUG     = os.getenv("DEBUG", "0") == "1"

# =========================
# LLM
# =========================
llm = ChatOllama(
    base_url=OLLAMA_BASE_URL,
    model=OLLAMA_MODEL,
    temperature=0.0,
    num_predict=256,         # was 256
    request_timeout=30,     # keep
    keep_alive="30m",       # keep the model hot

)

def is_number(v) -> bool:
    try:
        float(v)
        return True
    except Exception:
        return False

def detect_chart_type(question: str) -> str:
    """Extract explicit chart type from user request with flexible matching."""
    question_lower = question.lower()
    
    # Remove common words and punctuation for better matching
    import re
    clean_question = re.sub(r'[^\w\s]', ' ', question_lower)
    words = clean_question.split()
    
    # Define chart type patterns with various forms
    chart_patterns = {
        "line": [
            "line", "lines", "linear", "trend", "trendline", 
            "linechart", "line_chart", "lineplot", "line_plot"
        ],
        "bar": [
            "bar", "bars", "column", "columns", "barchart", "bar_chart", 
            "barplot", "bar_plot", "columnchart", "column_chart"
        ],
        "area": [
            "area", "areas", "filled", "areachart", "area_chart", 
            "areaplot", "area_plot", "fill"
        ],
        "scatter": [
            "scatter", "scatters", "points", "point", "dot", "dots",
            "scatterplot", "scatter_plot", "scatterchart", "scatter_chart"
        ],
        "stacked_bar": [
            "stacked", "stack", "stackedbar", "stacked_bar", 
            "stackedchart", "stacked_chart", "stackedplot", "stacked_plot"
        ],
        "pie": [
            "pie", "pies", "circle", "circular", "piechart", "pie_chart"
        ]
    }
    
    # Score each chart type based on word matches
    chart_scores = {}
    for chart_type, patterns in chart_patterns.items():
        score = 0
        for word in words:
            for pattern in patterns:
                if pattern in word or word in pattern:
                    score += 1
                    # Give extra points for exact matches
                    if word == pattern:
                        score += 2
        chart_scores[chart_type] = score
    
    # Return the chart type with highest score, default to bar if no matches
    if max(chart_scores.values()) > 0:
        return max(chart_scores, key=chart_scores.get)
    else:
        return "bar"  # default

def plot_from_sql_result_auto(columns, rows, title="Chart", chart_type="bar") -> Optional[str]:
    if not rows or not columns:
        return None

    name_candidates = [i for i, c in enumerate(columns) if re.search(r"(name|product|category|title)", c, re.I)]
    if name_candidates:
        i_x = name_candidates[0]
    else:
        i_x = 0
        if all(is_number(r[i_x]) for r in rows[: min(50, len(rows))] if r[i_x] is not None):
            for j in range(1, len(columns)):
                sample = [r[j] for r in rows[: min(50, len(rows))] if r[j] is not None]
                if sample and not all(is_number(v) for v in sample):
                    i_x = j
                    break

    y_candidates = [i for i, c in enumerate(columns) if re.search(r"(total|sum|qty|quantity|amount|sales|value)", c, re.I)]
    i_y = None
    for j in (y_candidates + list(range(len(columns)))):
        sample = [r[j] for r in rows[: min(50, len(rows))] if r[j] is not None]
        if sample and all(is_number(v) for v in sample):
            i_y = j
            break
    if i_y is None or i_x == i_y:
        return None

    x_labels = []
    y_values = []
    for r in rows:
        xv = r[i_x]
        yv = r[i_y]
        if xv is None or yv is None:
            continue
        x_labels.append(str(xv))
        y_values.append(float(yv))

    if not x_labels:
        return None

    ensure_dir(PLOTS_DIR)
    plt.figure(figsize=(10, 6))
    if chart_type == "bar":
        plt.bar(x_labels, y_values)
    elif chart_type in ("line", "area"):
        if chart_type == "area":
            plt.fill_between(range(len(y_values)), y_values, alpha=0.3)
        plt.plot(x_labels, y_values, marker="o")
    elif chart_type == "pie":
        # For pie charts, limit to top 10 items for readability
        if len(x_labels) > 10:
            # Sort by values and take top 10
            combined = list(zip(x_labels, y_values))
            combined.sort(key=lambda x: x[1], reverse=True)
            x_labels, y_values = zip(*combined[:10])
            x_labels, y_values = list(x_labels), list(y_values)
        plt.pie(y_values, labels=x_labels, autopct='%1.1f%%', startangle=90)
        plt.axis('equal')
    elif chart_type == "scatter":
        plt.scatter(x_labels, y_values)
    else:
        plt.plot(x_labels, y_values, marker="o")  
        
    plt.title(title)
    if chart_type != "pie":
        plt.xlabel(columns[i_x])
        plt.ylabel(columns[i_y])
        plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    out_path = os.path.join(PLOTS_DIR, "auto_plot_sql_only.png")
    plt.savefig(out_path, dpi=160)
    plt.close()
    return out_path


# =========================
# DB utils
# =========================
def run_select(sql: str) -> Tuple[List[str], List[Tuple]]:
    """Execute a SELECT/WITH query and return (columns, rows)."""
    conn = psycopg2.connect(
        host=DB_HOST, port=DB_PORT, user=DB_USER, password=DB_PASS, dbname=DB_NAME
    )
    try:
        with conn, conn.cursor() as cur:
            cur.execute(sql)
            rows = cur.fetchall()
            cols = [d[0] for d in cur.description]
            return cols, rows
    finally:
        conn.close()

def fetch_schema_summary(limit_tables: int = 20) -> str:
    """A concise schema snapshot to help the model (limited for speed)."""
    try:
        conn = psycopg2.connect(
            host=DB_HOST, port=DB_PORT, user=DB_USER, password=DB_PASS, dbname=DB_NAME
        )
        with conn, conn.cursor() as cur:
            cur.execute("""
              SELECT table_name, column_name, data_type
              FROM information_schema.columns
              WHERE table_schema='public'
              ORDER BY table_name, ordinal_position
            """)
            rows = cur.fetchall()
    except Exception:
        return ""
    if not rows:
        return "No tables in schema public."
    out, current, tcount = [], None, 0
    for t, c, d in rows:
        if t != current:
            tcount += 1
            if tcount > limit_tables: break
            out.append(f"\nTable: {t}"); current = t
        out.append(f"  - {c} ({d})")
    return "Database schema (public):\n" + "\n".join(out)

def pretty_print_table(columns: List[str], rows: List[Tuple], max_width: int = 30) -> str:
    """Plain table printer (no extra deps)."""
    def clip(x):
        s = str(x)
        return (s[:max_width - 1] + "…") if len(s) > max_width else s
    col_line = " | ".join(clip(c) for c in columns)
    sep_line = "-+-".join("-" * min(max_width, max(len(c), 3)) for c in columns)
    row_lines = [" | ".join(clip(v) for v in r) for r in rows]
    return "\n".join([col_line, sep_line] + row_lines)

# =========================
# SQL cleaning / safety
# =========================
def clean_sql_output(text: str) -> str:
    """Strip code fences, tokens, comments; return bare SQL."""
    if not text: return ""
    s = text.strip()
    s = re.sub(r"^```(?:sql)?\s*", "", s, flags=re.I)
    s = re.sub(r"\s*```$", "", s)
    s = re.sub(r"^\s*<s>\s*", "", s)
    s = re.sub(r"\s*</s>\s*$", "", s)
    s = re.sub(r"^\s*sql\s*:\s*", "", s, flags=re.I)
    s = re.sub(r"^\s*/\*.*?\*/\s*", "", s, flags=re.S)
    s = re.sub(r"^(?:\s*--[^\n]*\n)+", "", s)
    return s.strip().strip(" ;")

def ensure_select_only(sql: str) -> str:
    """Allow only SELECT/WITH."""
    s = clean_sql_output(sql)
    lowered = s.lower()
    if lowered.startswith("select") or lowered.startswith("with "):
        return s + ";"
    raise ValueError("Only SELECT/WITH queries are allowed.")

def add_default_limit(sql: str, default_limit: int = ROW_LIMIT_DEFAULT) -> str:
    """Append LIMIT if missing (to protect memory)."""
    return sql if re.search(r"\blimit\s+\d+\b", sql, flags=re.I) else f"{sql.rstrip(';')} LIMIT {default_limit};"

# =========================
# JSON parsing helpers (robust)
# =========================
JSON_BLOCK_RE = re.compile(r'\{.*\}', re.S)

def parse_json_loose(s: str) -> dict:
    """Extract first JSON object from messy text and parse it."""
    if not s:
        raise ValueError("empty string")
    raw = s.strip()
    # strip code fences if any
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.I)
    raw = re.sub(r"\s*```$", "", raw)
    raw = raw.strip()
    if raw.startswith("{") and raw.endswith("}"):
        return json.loads(raw)
    m = JSON_BLOCK_RE.search(raw)
    if not m:
        raise ValueError("no JSON object found")
    return json.loads(m.group(0))

# =========================
# Planning prompts (JSON spec) + SQL-only fallback
# =========================
SYSTEM_PLAN = SystemMessage(content=(
    "You are an expert PostgreSQL analyst. "
    "Return ONLY a compact single-line JSON object with this exact shape:"
    "{\"sql\":\"<VALID_POSTGRESQL_SELECT_OR_WITH>\","
    "\"columns\":{\"x\":\"<x_col>\",\"y\":\"<y_col>\",\"series\":\"<series_col_optional_or_empty>\"},"
    "\"chart\":{\"type\":\"line|bar|stacked_bar|area|scatter\",\"title\":\"<optional_title>\"}}"
    " No markdown, no explanations, no code fences. Output one JSON object only."
    " Use Postgres functions like date_trunc; never use macros like CURRENT_MONTH."
    " Ensure column aliases in SQL exactly match names used in columns{}."
    " Example:"
    "{\"sql\":\"SELECT date_trunc('month', sale_date) AS month, SUM(quantity) AS total_sales FROM sales GROUP BY month\","
    "\"columns\":{\"x\":\"month\",\"y\":\"total_sales\",\"series\":\"\"},"
    "\"chart\":{\"type\":\"line\",\"title\":\"Monthly sales\"}}"
))
PROMPT_PLAN = ChatPromptTemplate.from_messages([
    SYSTEM_PLAN,
    ("human",
     "Schema (optional):\n{schema}\n\nUser request:\n{question}\n\nReturn ONLY the compact JSON described.")
])

SYSTEM_REPAIR = SystemMessage(content=(
    "Repair the previous JSON plan. You will receive the invalid JSON plan, the DB error (or schema mismatch), "
    "and the available column names if applicable. Return ONLY a corrected compact JSON in the same format."
))
PROMPT_REPAIR = ChatPromptTemplate.from_messages([
    SYSTEM_REPAIR,
    ("human",
     "Schema (optional):\n{schema}\n\nInvalid plan:\n{invalid}\n\nIssue:\n{issue}\n\nAvailable columns (if any):\n{cols}\n\nReturn ONLY corrected JSON.")
])

SQL_ONLY_SYS = SystemMessage(content=(
    "You are an expert PostgreSQL SQL generator. "
    "Return ONLY one valid SQL query that starts with SELECT or WITH. "
    "No markdown, no comments, no explanations."
))
SQL_ONLY_PROMPT = ChatPromptTemplate.from_messages([
    SQL_ONLY_SYS,
    ("human", "Schema (optional):\n{schema}\n\nUser request:\n{question}\n\nReturn ONLY SQL.")
])

SQL_ONLY_PLOT_PROMPT = ChatPromptTemplate.from_messages([
    SQL_ONLY_SYS,
    ("human",
     "Schema (optional):\n{schema}\n\nUser request (plot requested):\n{question}\n\n"
     "Return ONLY SQL that produces TWO columns with clear aliases suitable for plotting:\n"
     "- First column: a label (e.g., product name or time bucket) aliased as x_label\n"
     "- Second column: a numeric measure aliased as y_value\n"
     "Example format:\n"
     "SELECT p.name AS x_label, SUM(s.quantity) AS y_value FROM ... GROUP BY p.name ORDER BY y_value DESC LIMIT 10")
])


# =========================
# LLM wrappers
# =========================
def plan_from_llm(question: str, schema: str) -> Tuple[Dict[str, Any], str]:
    msgs = PROMPT_PLAN.format_messages(schema=schema, question=question)
    out = llm.invoke(msgs).content or ""
    if DEBUG:
        print("\n--- Raw plan output ---\n", out)
    try:
        return parse_json_loose(out), out
    except Exception:
        # retry with stricter wording
        msgs = PROMPT_PLAN.format_messages(
            schema=schema,
            question=question + "\n\nReturn ONLY one-line JSON, no markdown."
        )
        out2 = llm.invoke(msgs).content or ""
        if DEBUG:
            print("\n--- Raw plan output (retry) ---\n", out2)
        return parse_json_loose(out2), out2

def repair_plan(invalid: Dict[str, Any], issue: str, cols: List[str], schema: str) -> Dict[str, Any]:
    msgs = PROMPT_REPAIR.format_messages(
        schema=schema,
        invalid=json.dumps(invalid, ensure_ascii=False),
        issue=issue,
        cols=", ".join(cols) if cols else "(none)"
    )
    out = llm.invoke(msgs).content or ""
    if DEBUG:
        print("\n--- Raw repair output ---\n", out)
    try:
        return parse_json_loose(out)
    except Exception:
        # second attempt with explicit instruction
        msgs = PROMPT_REPAIR.format_messages(
            schema=schema,
            invalid=json.dumps(invalid, ensure_ascii=False),
            issue=issue + "\nReturn ONLY one-line JSON, no markdown.",
            cols=", ".join(cols) if cols else "(none)"
        )
        out2 = llm.invoke(msgs).content or ""
        if DEBUG:
            print("\n--- Raw repair output (retry) ---\n", out2)
        return parse_json_loose(out2)

def generate_sql_only(question: str, schema: str, for_plot: bool = False, chart_type: str = "bar") -> str:
    if for_plot:
        # Enhance the question with chart type information
        enhanced_question = f"{question}\n\nChart type: {chart_type}"
        prompt = SQL_ONLY_PLOT_PROMPT
        out = llm.invoke(prompt.format_messages(schema=schema, question=enhanced_question)).content or ""
    else:
        prompt = SQL_ONLY_PROMPT
        out = llm.invoke(prompt.format_messages(schema=schema, question=question)).content or ""
    
    if DEBUG:
        print("\n--- Raw SQL-only output ---\n", out)
    return ensure_select_only(out)


# =========================
# Plotting (generic)
# =========================
def ensure_dir(p: str) -> None:
    if not os.path.isdir(p): os.makedirs(p, exist_ok=True)

def to_label(x) -> str:
    if isinstance(x, (datetime, date)): return x.strftime("%Y-%m-%d")
    return str(x)

def plot_generic(plan: Dict[str, Any], cols: List[str], rows: List[Tuple]) -> Optional[str]:
    """Generic plotting from plan.columns {x,y,series} and chart.type."""
    chart = plan.get("chart", {}) or {}
    chart_type = (chart.get("type") or "line").lower()
    title = chart.get("title") or "Chart"

    mapping = plan.get("columns", {}) or {}
    x_col = mapping.get("x")
    y_col = mapping.get("y")
    s_col = mapping.get("series")

    if not x_col or not y_col:
        return None

    # Find indices
    name_to_idx = {c.lower(): i for i, c in enumerate(cols)}
    def idx_of(col: Optional[str]) -> Optional[int]:
        return None if not col else name_to_idx.get(col.lower())

    i_x, i_y = idx_of(x_col), idx_of(y_col)
    i_s = idx_of(s_col)
    if i_x is None or i_y is None:
        return None

    # Group rows by series (or single)
    series_data: Dict[str, Dict[str, float]] = {}
    for r in rows:
        xv = to_label(r[i_x])
        yv = float(r[i_y] or 0)
        key = str(r[i_s]) if i_s is not None else "_all"
        series_data.setdefault(key, {})
        series_data[key][xv] = series_data[key].get(xv, 0.0) + yv

    # Sort x labels (try dates first)
    def parse_dt(s: str) -> Optional[datetime]:
        for fmt in ("%Y-%m-%d", "%Y-%m", "%Y/%m/%d", "%d-%m-%Y"):
            try: return datetime.strptime(s, fmt)
            except Exception: pass
        return None

    all_x = set()
    for pts in series_data.values(): all_x.update(pts.keys())
    x_labels = sorted(list(all_x), key=lambda s: (parse_dt(s) or datetime.max, s))

    ensure_dir(PLOTS_DIR)
    plt.figure(figsize=(10, 6))

    if chart_type in ("bar", "stacked_bar"):
        width = 0.8 / max(1, len(series_data))
        bottoms = [0.0] * len(x_labels)
        for si, (sname, points) in enumerate(series_data.items()):
            vals = [points.get(x, 0.0) for x in x_labels]
            if chart_type == "stacked_bar":
                plt.bar(x_labels, vals, bottom=bottoms, label=None if sname=="_all" else sname)
                bottoms = [a + b for a, b in zip(bottoms, vals)]
            else:
                idxs = list(range(len(x_labels)))
                x_pos = [i + (-0.4 + width/2) + si*width for i in idxs]
                plt.bar(x_pos, vals, width=width, label=None if sname=="_all" else sname)
                plt.xticks(range(len(x_labels)), x_labels)
    elif chart_type == "area":
        for sname, points in series_data.items():
            vals = [points.get(x, 0.0) for x in x_labels]
            plt.fill_between(x_labels, vals, step=None, alpha=0.3, label=None if sname=="_all" else sname)
            plt.plot(x_labels, vals)
    elif chart_type == "scatter":
        for sname, points in series_data.items():
            xs = x_labels
            ys = [points.get(x, 0.0) for x in xs]
            plt.scatter(xs, ys, label=None if sname=="_all" else sname)
    elif chart_type == "pie":
        # For pie charts, use only the first series and show top values
        if series_data and "_all" in series_data:
            points = series_data["_all"]
            # Sort by value and take top 10 for readability
            sorted_items = sorted(points.items(), key=lambda x: x[1], reverse=True)[:10]
            if sorted_items:
                labels, values = zip(*sorted_items)
                plt.pie(values, labels=labels, autopct='%1.1f%%', startangle=90)
                plt.axis('equal')  # Equal aspect ratio ensures that pie is drawn as a circle
    else:
        for sname, points in series_data.items():
            vals = [points.get(x, 0.0) for x in x_labels]
            plt.plot(x_labels, vals, marker="o", label=None if sname=="_all" else sname)

    plt.title(title)
    plt.xlabel(x_col); plt.ylabel(y_col)
    if any(k != "_all" for k in series_data.keys()):
        plt.legend(loc="best")
    plt.tight_layout()

    out_path = os.path.join(PLOTS_DIR, "auto_plot.png")
    plt.savefig(out_path, dpi=160)
    plt.close()
    return out_path

# =========================
# Main
# =========================
def answer(user_request: str) -> None:
    print(f"🔎 Request: {user_request}")
    schema = fetch_schema_summary(limit_tables=15 if FAST_MODE else 25)

    wants_plot = ("plot" in user_request.lower()) or ("chart" in user_request.lower())

    if wants_plot:
        t0 = time.time()
        try:
            plan, raw = plan_from_llm(user_request, schema)
            t1 = time.time()
        except Exception as e:
            print(f"⚠️ Plan JSON failed: {e}")
            print("→ Falling back to SQL-only mode (will still try to plot heuristically).")
            try:
                chart_type = detect_chart_type(user_request)
                sql = generate_sql_only(user_request, schema, for_plot=True, chart_type=chart_type)
                if not re.search(r"\blimit\s+\d+\b", sql, flags=re.I):
                    sql = add_default_limit(sql, ROW_LIMIT_DEFAULT if not FAST_MODE else 50)
                t1 = time.time()
                cols, rows = run_select(sql)
                t2 = time.time()
                print("\n--- Final SQL ---\n" + sql)
                print("\n--- Result (top rows) ---")
                if rows:
                    print(pretty_print_table(cols, rows[:20]))
                    print(f"\nReturned {len(rows)} row(s).")
                    if set(c.lower() for c in cols) >= {"x_label", "y_value"}:
                        pseudo_plan = {"columns": {"x": "x_label", "y": "y_value", "series": ""}, "chart": {"type": chart_type, "title": user_request}}
                        out_png = plot_generic(pseudo_plan, cols, rows)
                    else:
                        out_png = plot_from_sql_result_auto(cols, rows, title=user_request, chart_type=chart_type)
                    if out_png:
                        print(f"\n📈 Plot saved to: {out_png}")
                    else:
                        print("\nℹ️ Plot skipped: couldn't infer x/y columns.")
                else:
                    print("(no rows)")
                print(f"\n⏱️ LLM: {t1 - t0:.2f}s | SQL: {t2 - t1:.2f}s | total: {t2 - t0:.2f}s")
                return
            except Exception as e2:
                print(f"❌ SQL-only (plot) fallback failed: {e2}")
                return

        print("\n--- Plan JSON ---")
        print(json.dumps(plan, ensure_ascii=False, indent=2))

        # Execute the plan with auto-repair retry logic
        for attempt in range(AUTO_REPAIR_TRIES):
            try:
                # Extract and execute SQL
                sql = ensure_select_only(plan.get("sql", ""))
                if not re.search(r"\blimit\s+\d+\b", sql, flags=re.I):
                    sql = add_default_limit(sql, ROW_LIMIT_DEFAULT if not FAST_MODE else 50)
                
                t2 = time.time()
                cols, rows = run_select(sql)
                t3 = time.time()
                
                print("\n--- Final SQL ---\n" + sql)
                print("\n--- Result (top rows) ---")
                if rows:
                    print(pretty_print_table(cols, rows[:20]))
                    print(f"\nReturned {len(rows)} row(s).")
                    
                    # Generate plot
                    out_png = plot_generic(plan, cols, rows)
                    if out_png:
                        print(f"\n📈 Plot saved to: {out_png}")
                    else:
                        print("\nℹ️ Plot skipped: couldn't generate plot from data.")
                else:
                    print("(no rows)")
                
                print(f"\n⏱️ LLM: {t1 - t0:.2f}s | SQL: {t3 - t2:.2f}s | total: {t3 - t0:.2f}s")
                return
                
            except Exception as e:
                print(f"\n⚠️ Attempt {attempt + 1} failed: {e}")
                if attempt < AUTO_REPAIR_TRIES - 1:
                    print("→ Attempting to repair plan...")
                    plan = repair_plan(plan, str(e), cols if 'cols' in locals() else [], schema)
                    print("\n--- Repaired Plan ---")
                    print(json.dumps(plan, ensure_ascii=False, indent=2))
                else:
                    print("→ Max repair attempts reached. Falling back to SQL-only mode.")
                    # Fallback to SQL-only mode
                    try:
                        chart_type = detect_chart_type(user_request)
                        sql = generate_sql_only(user_request, schema, for_plot=True, chart_type=chart_type)
                        if not re.search(r"\blimit\s+\d+\b", sql, flags=re.I):
                            sql = add_default_limit(sql, ROW_LIMIT_DEFAULT if not FAST_MODE else 50)
                        t2 = time.time()
                        cols, rows = run_select(sql)
                        t3 = time.time()
                        print("\n--- Fallback SQL ---\n" + sql)
                        print("\n--- Result (top rows) ---")
                        if rows:
                            print(pretty_print_table(cols, rows[:20]))
                            print(f"\nReturned {len(rows)} row(s).")
                            # Try auto-detection plotting
                            out_png = plot_from_sql_result_auto(cols, rows, title=user_request, chart_type=chart_type)
                            if out_png:
                                print(f"\n📈 Plot saved to: {out_png}")
                            else:
                                print("\nℹ️ Plot skipped: couldn't infer x/y columns.")
                        else:
                            print("(no rows)")
                        print(f"\n⏱️ Fallback SQL exec: {t3 - t2:.2f}s")
                        return
                    except Exception as e2:
                        print(f"❌ SQL-only fallback failed: {e2}")
                        return  
    try:
        sql = generate_sql_only(user_request, schema, for_plot=False)
        if not re.search(r"\blimit\s+\d+\b", sql, flags=re.I):
            sql = add_default_limit(sql, ROW_LIMIT_DEFAULT if not FAST_MODE else 50)
        t1 = time.time()
        cols, rows = run_select(sql)
        t2 = time.time()
        print("\n--- Final SQL ---\n" + sql)
        print("\n--- Result (top rows) ---")
        if rows:
            print(pretty_print_table(cols, rows[:20]))
            print(f"\nReturned {len(rows)} row(s).")
        else:
            print("(no rows)")
        print(f"\n⏱️ SQL exec: {t2 - t1:.2f}s")
        return
    except Exception as e2:
        print(f"❌ SQL-only failed: {e2}")
        return

if __name__ == "__main__":
    query = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else input("Your request: ").strip()
    answer(query)
