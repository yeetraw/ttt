"""YouTube Data API v3 helpers (stdlib only, no google client required).

* ``research_topic``  - read-only competitor research (API key). The summary is
  injected into Quill's brief so hooks/angles avoid what already saturates the
  niche.
* ``build_upload_body`` - turns SEO output into the exact ``videos.insert``
  request body (snippet + status). Upload itself needs OAuth; pass the body to
  ``googleapiclient`` ``youtube.videos().insert(part="snippet,status", body=...)``.
"""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any

log = logging.getLogger(__name__)

API_ROOT = "https://www.googleapis.com/youtube/v3"


@dataclass
class CompetitorVideo:
    video_id: str
    title: str
    channel: str
    views: int
    tags: list[str]

    @property
    def url(self) -> str:
        return f"https://www.youtube.com/watch?v={self.video_id}"


class YouTubeAPIError(RuntimeError):
    pass


def _get(endpoint: str, params: dict[str, Any], timeout: float = 15.0) -> dict[str, Any]:
    url = f"{API_ROOT}/{endpoint}?{urllib.parse.urlencode(params)}"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310 (fixed https host)
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")[:300]
        raise YouTubeAPIError(f"YouTube API {endpoint} -> HTTP {e.code}: {body}") from e
    except urllib.error.URLError as e:
        raise YouTubeAPIError(f"YouTube API unreachable: {e.reason}") from e


def search_top_videos(api_key: str, query: str, max_results: int = 10, region: str = "US") -> list[CompetitorVideo]:
    """Most-viewed videos for a query, with stats and tags."""
    search = _get(
        "search",
        {
            "key": api_key,
            "q": query,
            "part": "snippet",
            "type": "video",
            "order": "viewCount",
            "maxResults": min(max_results, 50),
            "regionCode": region,
            "relevanceLanguage": "en",
        },
    )
    ids = [it["id"]["videoId"] for it in search.get("items", []) if it.get("id", {}).get("videoId")]
    if not ids:
        return []
    details = _get("videos", {"key": api_key, "id": ",".join(ids), "part": "snippet,statistics"})
    out: list[CompetitorVideo] = []
    for it in details.get("items", []):
        sn, st = it.get("snippet", {}), it.get("statistics", {})
        out.append(
            CompetitorVideo(
                video_id=it["id"],
                title=sn.get("title", ""),
                channel=sn.get("channelTitle", ""),
                views=int(st.get("viewCount", 0)),
                tags=sn.get("tags", [])[:15],
            )
        )
    return sorted(out, key=lambda v: v.views, reverse=True)


def research_topic(api_key: str | None, topic: str, max_results: int = 10) -> str:
    """Return a compact research brief, or '' when no key / API error."""
    if not api_key:
        return ""
    try:
        videos = search_top_videos(api_key, topic, max_results)
    except YouTubeAPIError as e:
        log.warning("Skipping YouTube research: %s", e)
        return ""
    if not videos:
        return ""
    tag_freq: dict[str, int] = {}
    for v in videos:
        for t in v.tags:
            tag_freq[t.lower()] = tag_freq.get(t.lower(), 0) + 1
    top_tags = sorted(tag_freq, key=tag_freq.get, reverse=True)[:20]  # type: ignore[arg-type]
    lines = ["Top-performing existing videos on this topic (title | channel | views):"]
    lines += [f"- {v.title} | {v.channel} | {v.views:,}" for v in videos]
    if top_tags:
        lines.append("Most common competitor tags: " + ", ".join(top_tags))
    lines.append("Differentiate from these angles; do not copy their titles.")
    return "\n".join(lines)


def build_upload_body(
    *,
    title: str,
    description: str,
    tags: list[str],
    category_id: str = "27",  # 27 = Education
    privacy_status: str = "private",
    made_for_kids: bool = False,
    default_language: str = "en",
) -> dict[str, Any]:
    """Request body for YouTube Data API ``videos.insert`` (part=snippet,status)."""
    return {
        "snippet": {
            "title": title[:100],
            "description": description[:5000],
            "tags": tags,
            "categoryId": category_id,
            "defaultLanguage": default_language,
            "defaultAudioLanguage": default_language,
        },
        "status": {
            "privacyStatus": privacy_status,
            "selfDeclaredMadeForKids": made_for_kids,
        },
    }
