#!/usr/bin/env python3
"""Generate interactive HTML report from extracted jobs data.

Usage:
    python generate_report.py                           # All jobs (newest first)
    python generate_report.py --months 3                # Last 3 months only
    python generate_report.py --since 2026-09-01        # Since specific date
    python generate_report.py --no-browser              # Don't auto-open browser
"""

from __future__ import annotations

import argparse
import calendar
import datetime as dt
import html
import json
import re
import webbrowser
from html.parser import HTMLParser
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from sync_comments import parse_iso8601

# --- CONSTANTS ---
BASE_DIR = Path(__file__).parent
DEFAULT_INPUT_PATH = BASE_DIR / "out" / "extracted_jobs.json"
DEFAULT_OUTPUT_PATH = BASE_DIR / "out" / "report.html"
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


# --- HTML SANITIZATION ---
class SafeHTMLParser(HTMLParser):
    """Sanitize HN comment HTML: preserve safe links, formatting, and paragraph breaks."""

    INLINE_TAGS = {"i", "b", "em", "strong", "code", "pre"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._open_tags: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag == "p":
            if self.parts and not self.parts[-1].endswith("\n\n"):
                self.parts.append("\n\n")
        elif tag == "br":
            self.parts.append("\n")
        elif tag == "a":
            href = (dict(attrs).get("href") or "").strip()
            if href.startswith(("http://", "https://", "mailto:")):
                safe_href = html.escape(href, quote=True)
                self.parts.append(
                    f'<a href="{safe_href}" target="_blank" rel="noopener noreferrer">'
                )
                self._open_tags.append("a")
        elif tag in self.INLINE_TAGS:
            self.parts.append(f"<{tag}>")
            self._open_tags.append(tag)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in self._open_tags:
            self.parts.append(f"</{tag}>")
            self._open_tags.remove(tag)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() == "br":
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        self.parts.append(html.escape(data))

    def get_safe_html(self) -> str:
        while self._open_tags:
            self.parts.append(f"</{self._open_tags.pop()}>")
        return "".join(self.parts).strip()


def sanitize_html_content(raw_html: str) -> str:
    """Sanitize HN comment HTML, keeping safe links, formatting, and paragraph breaks."""
    if not raw_html:
        return ""
    parser = SafeHTMLParser()
    try:
        parser.feed(raw_html)
        parser.close()
        return parser.get_safe_html()
    except Exception:
        return html.escape(raw_html)


def subtract_months(ref: dt.date, months: int) -> dt.date:
    """Subtract calendar months from a date, clamping day to end of month."""
    total_months = ref.year * 12 + (ref.month - 1) - months
    year, month_zero = divmod(total_months, 12)
    month = month_zero + 1
    day = min(ref.day, calendar.monthrange(year, month)[1])
    return dt.date(year, month, day)


def format_date(date_str: str | None) -> str:
    """Format ISO date string as YYYY-MM-DD for display."""
    parsed = parse_iso8601(date_str)
    if parsed:
        return parsed.strftime("%Y-%m-%d")
    return (date_str or "")[:10]


def normalize_url(url: str | None) -> str:
    """Ensure URL has a safe http(s) protocol prefix."""
    if not url:
        return ""
    url = url.strip()
    if not url or " " in url:
        return ""
    if url.startswith(("http://", "https://")):
        return url
    if "." in url and not url.startswith(("javascript:", "data:")):
        return f"https://{url}"
    return ""


def normalize_apply_url(apply_method: str | None) -> str:
    """Convert application method to a clickable URL or mailto link if valid."""
    if not apply_method:
        return ""
    value = apply_method.strip()
    if value.startswith(("http://", "https://", "mailto:")):
        return value
    if EMAIL_RE.match(value):
        return f"mailto:{value}"
    return ""


def format_salary(item: dict) -> str:
    """Format salary range from extracted data."""
    salary_raw = item.get("salary_raw")
    if salary_raw:
        return salary_raw

    salary_min = item.get("salary_min")
    salary_max = item.get("salary_max")
    currency = item.get("salary_currency", "USD") or "USD"

    if salary_min and salary_max:
        if currency == "USD":
            return f"${salary_min // 1000}k-${salary_max // 1000}k"
        return f"{salary_min // 1000}k-{salary_max // 1000}k {currency}"
    if salary_min:
        if currency == "USD":
            return f"${salary_min // 1000}k+"
        return f"{salary_min // 1000}k+ {currency}"
    if salary_max:
        if currency == "USD":
            return f"Up to ${salary_max // 1000}k"
        return f"Up to {salary_max // 1000}k {currency}"

    return ""


def get_salary_sort_value(item: dict) -> int:
    """Return numeric annual salary for accurate column sorting."""
    salary_max = item.get("salary_max")
    salary_min = item.get("salary_min")
    if isinstance(salary_max, (int, float)) and salary_max > 0:
        return int(salary_max)
    if isinstance(salary_min, (int, float)) and salary_min > 0:
        return int(salary_min)
    return 0


def build_hn_link(item: dict) -> str:
    """Build direct link to the specific HN comment, falling back to thread URL."""
    comment_id = item.get("comment_id")
    if comment_id:
        return f"https://news.ycombinator.com/item?id={comment_id}"
    return item.get("post_url", "") or ""


def generate_html_report(
    input_path: Path,
    output_path: Path,
    open_browser: bool = True,
    since_date: dt.date | None = None,
    until_date: dt.date | None = None,
) -> int:
    """Generate HTML report from extracted jobs JSON.

    Args:
        input_path: Path to extracted_jobs.json
        output_path: Path to write output HTML file
        open_browser: Whether to open the report in the default browser
        since_date: Optional inclusive lower bound on comment date
        until_date: Optional inclusive upper bound on comment date

    Returns:
        Number of job rows rendered in the report
    """
    print(f"Loading extracted jobs from {input_path}...")
    with open(input_path, encoding="utf-8") as f:
        data = json.load(f)

    items = data.get("items", [])
    jobs = [
        item for item in items if item.get("is_job_posting") and item.get("role_title")
    ]
    total_valid = len(jobs)

    if since_date or until_date:
        filtered: list[dict] = []
        for item in jobs:
            parsed = parse_iso8601(item.get("comment_date"))
            if not parsed:
                continue
            item_date = parsed.date()
            if since_date and item_date < since_date:
                continue
            if until_date and item_date > until_date:
                continue
            filtered.append(item)
        jobs = filtered

    # Sort newest-first, then company name for stable grouping
    jobs.sort(
        key=lambda item: (
            parse_iso8601(item.get("comment_date"))
            or dt.datetime.min.replace(tzinfo=dt.UTC),
            (item.get("company_name") or "").lower(),
        ),
        reverse=True,
    )

    print(
        f"Loaded {len(jobs)} job roles"
        + (f" (filtered from {total_valid} total)" if len(jobs) != total_valid else "")
    )
    print("Generating HTML report...")

    rows: list[dict[str, str | int]] = []
    dates: list[str] = []
    stages_seen: set[str] = set()
    types_seen: set[str] = set()

    for idx, item in enumerate(jobs):
        is_remote = item.get("is_remote")
        locations = item.get("locations") or []
        remote_regions = item.get("remote_regions") or []
        raw_content = item.get("raw_content", "") or ""
        stage = (item.get("company_stage") or "").strip()
        employment = (item.get("employment_type") or "").strip()
        formatted_date = format_date(item.get("comment_date"))

        if formatted_date:
            dates.append(formatted_date)
        if stage:
            stages_seen.add(stage)
        if employment:
            types_seen.add(employment)

        rows.append(
            {
                "row_id": f"row-{idx}",
                "company": (item.get("company_name") or "").strip(),
                "company_url": normalize_url(item.get("company_url")),
                "company_stage": stage,
                "role": (item.get("role_title") or "").strip(),
                "location": ", ".join(locations),
                "remote": "Yes" if is_remote else "No" if is_remote is False else "—",
                "remote_regions": ", ".join(remote_regions),
                "remote_class": (
                    "remote-yes"
                    if is_remote
                    else "remote-no"
                    if is_remote is False
                    else ""
                ),
                "employment": employment,
                "cash_comp": format_salary(item),
                "salary_sort": get_salary_sort_value(item),
                "equity": item.get("equity") or "—",
                "apply_url": normalize_apply_url(item.get("application_method")),
                "commenter": (item.get("commenter") or "").strip(),
                "date": formatted_date,
                # When our pipeline first picked the role up. Incremental
                # extraction skips already-processed comments, so this stays
                # stable across runs (unless extract is run with --force).
                "added": format_date(item.get("extracted_at")),
                "added_sort": item.get("extracted_at") or "",
                "hn_url": build_hn_link(item),
                "full_content_html": sanitize_html_content(raw_content),
            }
        )

    date_range_label = (
        f"{min(dates)} to {max(dates)}" if dates else "No dated postings"
    )
    generated_at = dt.datetime.now().strftime("%Y-%m-%d %H:%M")

    template_dir = Path(__file__).parent / "templates"
    env = Environment(
        loader=FileSystemLoader(str(template_dir)),
        autoescape=select_autoescape(["html", "xml"]),
    )
    template = env.get_template("report.html")
    html_content = template.render(
        rows=rows,
        total_matches=len(rows),
        date_range_label=date_range_label,
        generated_at=generated_at,
        stages=sorted(stages_seen),
        employment_types=sorted(types_seen),
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html_content)

    print(f"Report generated: {output_path} ({len(rows)} roles, {date_range_label})")

    if open_browser:
        print("Opening in browser...")
        webbrowser.open(f"file://{output_path.resolve()}")

    return len(rows)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate HTML report from extracted jobs data"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help=f"Input JSON file (default: {DEFAULT_INPUT_PATH})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Output HTML file (default: {DEFAULT_OUTPUT_PATH})",
    )
    parser.add_argument(
        "--months",
        type=int,
        help="Only include jobs posted within the last N months",
    )
    parser.add_argument(
        "--since",
        type=str,
        help="Only include jobs posted on or after YYYY-MM-DD",
    )
    parser.add_argument(
        "--until",
        type=str,
        help="Only include jobs posted on or before YYYY-MM-DD",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Don't open the report in browser",
    )

    args = parser.parse_args()

    if not args.input.exists():
        print(f"Error: Input file not found: {args.input}")
        print("Run extract_jobs.py first to generate the extracted jobs data.")
        return 1

    since_date: dt.date | None = None
    until_date: dt.date | None = None
    if args.months is not None:
        since_date = subtract_months(dt.date.today(), args.months)
    if args.since:
        since_date = dt.date.fromisoformat(args.since)
    if args.until:
        until_date = dt.date.fromisoformat(args.until)

    generate_html_report(
        input_path=args.input,
        output_path=args.output,
        open_browser=not args.no_browser,
        since_date=since_date,
        until_date=until_date,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
