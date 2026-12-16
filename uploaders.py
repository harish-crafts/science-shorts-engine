import json
import os

from googleapiclient.discovery import build
from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request
from googleapiclient.http import MediaFileUpload

from config import INSTA_USER, INSTA_PASS


def _load_youtube_credentials():
    """Load OAuth credentials from YOUTUBE_TOKEN or the legacy local file.

    YOUTUBE_TOKEN must contain the complete JSON contents of the authorized
    user token file (including refresh_token, client_id and client_secret).
    The refreshed access token is kept in memory and is never written to disk.
    """
    token_json = os.getenv("YOUTUBE_TOKEN")

    if token_json:
        try:
            token_info = json.loads(token_json)
        except json.JSONDecodeError as exc:
            raise ValueError(
                "YOUTUBE_TOKEN must contain the complete JSON contents of "
                "your YouTube OAuth token file."
            ) from exc

        if not isinstance(token_info, dict):
            raise ValueError("YOUTUBE_TOKEN must contain a JSON object.")

        creds = Credentials.from_authorized_user_info(
            token_info,
            scopes=token_info.get("scopes")
        )
    elif os.path.isfile("youtube_token.json"):
        # Backward-compatible local development path. Do not commit this file.
        creds = Credentials.from_authorized_user_file("youtube_token.json")
    else:
        raise RuntimeError(
            "YouTube OAuth credentials not found. Set the YOUTUBE_TOKEN "
            "environment variable in GitHub Actions."
        )

    if creds.expired:
        if not creds.refresh_token:
            raise RuntimeError(
                "The YouTube access token has expired and no refresh token "
                "is available. Re-authorize YouTube and update YOUTUBE_TOKEN."
            )
        creds.refresh(Request())

    if not creds.valid:
        raise RuntimeError(
            "YouTube OAuth credentials are invalid. Re-authorize YouTube "
            "and update YOUTUBE_TOKEN."
        )

    return creds


def upload_to_youtube(video_file, data, required=False):
    """Upload a video to YouTube.

    required=False: upload errors are logged and None is returned, so main.py
    can skip marking the article as posted. Pass required=True to raise instead.
    """
    try:
        if not os.path.isfile(video_file):
            raise FileNotFoundError(f"Video file not found: {video_file}")

        print("🎥 Uploading to YouTube...")
        creds = _load_youtube_credentials()
        youtube = build("youtube", "v3", credentials=creds, cache_discovery=False)

        title = str(data.get("youtube_title") or "Science Fact #Shorts").strip()[:100]
        description = str(data.get("caption") or "Science facts #Shorts")
        tags = data.get("youtube_tags") or ["science", "education", "shorts"]
        if not isinstance(tags, list):
            tags = [str(tags)]

        body = {
            "snippet": {
                "title": title,
                "description": description,
                "tags": [str(tag) for tag in tags if str(tag).strip()],
                "categoryId": "28"
            },
            "status": {
                "privacyStatus": "public",
                "selfDeclaredMadeForKids": False
            }
        }

        media = MediaFileUpload(
            video_file,
            mimetype="video/mp4",
            chunksize=8 * 1024 * 1024,
            resumable=True
        )
        request = youtube.videos().insert(
            part=",".join(body.keys()),
            body=body,
            media_body=media
        )

        response = None
        while response is None:
            status, response = request.next_chunk(num_retries=3)
            if status:
                print(f"YouTube upload progress: {int(status.progress() * 100)}%")

        video_id = response["id"]
        video_url = f"https://youtu.be/{video_id}"
        print(f"✅ YouTube upload successful: {video_url}")
        return video_url

    except Exception as exc:
        print(f"❌ YouTube upload failed: {exc}")
        if required:
            raise
        return None


def upload_to_instagram(video_file, caption, cover_image="cover.jpg"):
    if INSTA_USER and INSTA_PASS:
        # Import only when Instagram publishing is requested. This keeps the
        # YouTube-only GitHub workflow from needing the Instagram dependency.
        from instagrapi import Client

        print("📱 Uploading to Instagram...")
        try:
            # session.json holds a live login cookie: it is git-ignored, never commit it.
            cl = Client()
            if os.path.exists("session.json"):
                cl.load_settings("session.json")
            cl.login(INSTA_USER, INSTA_PASS)
            cl.dump_settings("session.json")
            cl.clip_upload(
                video_file,
                caption=caption,
                thumbnail=cover_image if os.path.exists(cover_image) else None
            )
        except Exception as exc:
            print(f"❌ IG Upload failed: {exc}")
