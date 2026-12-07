import os
import re
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from dotenv import load_dotenv
from googleapiclient.discovery import build
from transformers import pipeline

load_dotenv()
DEFAULT_API_KEY = os.getenv("YOUTUBE_API_KEY", "")

st.set_page_config(page_title="유튜브 댓글 군중 심리 분석기", layout="wide")

@st.cache_resource
def load_sentiment_model():
    return pipeline(
        "sentiment-analysis",
        model="sangrimlee/bert-base-multilingual-cased-nsmc"
    )

def extract_video_id(url):
    pattern = r"(?:v=|\/|youtu\.be\/)([0-9A-Za-z_-]{11})"
    match = re.search(pattern, url)
    return match.group(1) if match else None

def fetch_youtube_data(video_id, api_key, max_comments=300):
    youtube = build("youtube", "v3", developerKey=api_key)
    video_res = youtube.videos().list(part="snippet", id=video_id).execute()
    video_title = video_res["items"][0]["snippet"]["title"] if video_res["items"] else "제목 없음"

    comments = []
    next_page_token = None

    while len(comments) < max_comments:
        request = youtube.commentThreads().list(
            part="snippet",
            videoId=video_id,
            maxResults=100,
            order="time",
            pageToken=next_page_token
        )
        response = request.execute()

        for item in response.get("items", []):
            snippet = item["snippet"]["topLevelComment"]["snippet"]
            comments.append({
                "댓글원본": snippet["textOriginal"],
                "작성시간_UTC": snippet["publishedAt"],
                "좋아요": snippet["likeCount"]
            })

        next_page_token = response.get("nextPageToken")
        if not next_page_token:
            break

    return video_title, pd.DataFrame(comments[:max_comments])

def preprocess_data(df):
    def clean_text(text):
        text = re.sub(r"http\S+|www\S+", "", text)
        text = re.sub(r"[^가-힣a-zA-Z0-9\s.,!?~]", " ", text)
        text = re.sub(r"([ㅋㅎㅠㅜ])\1{2,}", r"\1\1", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    df["정제댓글"] = df["댓글원본"].apply(clean_text)
    df = df[df["정제댓글"].str.len() >= 2].drop_duplicates(subset=["정제댓글"]).copy()
    df["작성시간_KST"] = pd.to_datetime(df["작성시간_UTC"], utc=True).dt.tz_convert("Asia/Seoul")
    df = df.sort_values("작성시간_KST").reset_index(drop=True)
    return df

def analyze_sentiment(df, classifier):
    scores = []
    labels = []
    texts = df["정제댓글"].str[:250].tolist()
    results = classifier(texts, batch_size=32)

    for res in results:
        label = res["label"].lower()
        conf = res["score"]
        if "pos" in label or "1" in label:
            scores.append(round(conf, 3))
            labels.append("긍정")
        else:
            scores.append(round(-conf, 3))
            labels.append("부정")

    df["감정점수"] = scores
    df["감정분류"] = labels
    return df

st.title("🎬 영화·드라마 유튜브 댓글 군중 심리(동조 현상) 분석")
st.markdown("유튜브 링크를 입력하면 댓글의 **시간별 감정 변화(꺾은선 그래프)**와 **여론 수렴도**를 분석합니다.")

with st.sidebar:
    st.header("⚙️ 분석 설정")
    api_key_input = st.text_input("YouTube API Key (.env 자동로드)", value=DEFAULT_API_KEY, type="password")
    max_comments = st.slider("수집할 최대 댓글 수", min_value=50, max_value=1000, value=300, step=50)

video_url = st.text_input(
    "유튜브 영상 링크를 붙여넣으세요",
    placeholder="예: https://www.youtube.com/watch?v=DrNM5QhAr_M"
)

if st.button("🚀 분석 시작", type="primary"):
    if not api_key_input:
        st.error("사이드바 또는 .env 파일에 YouTube API Key를 입력해 주세요.")
    elif not video_url:
        st.warning("유튜브 영상 링크를 입력해 주세요.")
    else:
        video_id = extract_video_id(video_url)
        if not video_id:
            st.error("올바른 유튜브 링크 형식이 아닙니다.")
        else:
            with st.spinner("1/3 유튜브 댓글을 수집하고 전처리하는 중..."):
                video_title, raw_df = fetch_youtube_data(video_id, api_key_input, max_comments)
                clean_df = preprocess_data(raw_df)

            with st.spinner("2/3 AI 모델이 댓글의 긍정/부정 감정을 분석하는 중..."):
                classifier = load_sentiment_model()
                result_df = analyze_sentiment(clean_df, classifier)

            st.success(f"분석 완료: **{video_title}** (유효 댓글 {len(result_df)}개)")

            total_hours = (result_df["작성시간_KST"].max() - result_df["작성시간_KST"].min()).total_seconds() / 3600
            freq = "1h" if total_hours <= 72 else "1D"
            unit_label = "시간별" if freq == "1h" else "일별"

            result_df["시간구간"] = result_df["작성시간_KST"].dt.floor(freq)

            grouped = []
            for time_bin, group in result_df.groupby("시간구간"):
                top_comment = group.sort_values("좋아요", ascending=False).iloc[0]["정제댓글"]
                grouped.append({
                    "시간구간": time_bin,
                    "평균감정": round(group["감정점수"].mean(), 3),
                    "감정표준편차": round(group["감정점수"].std(), 3) if len(group) > 1 else 0.0,
                    "댓글수": len(group),
                    "대표댓글": top_comment[:60] + ("..." if len(top_comment) > 60 else "")
                })
            trend_df = pd.DataFrame(grouped)

            split_idx = max(1, len(result_df) // 3)
            early_std = result_df.iloc[:split_idx]["감정점수"].std()
            late_std = result_df.iloc[-split_idx:]["감정점수"].std()
            std_diff = late_std - early_std

            col1, col2, col3 = st.columns(3)
            col1.metric("전체 평균 감정 점수", f"{result_df['감정점수'].mean():.2f}")
            col2.metric("초기 댓글 감정 편차", f"{early_std:.2f}")
            col3.metric(
                "후기 댓글 감정 편차 (동조화 지표)",
                f"{late_std:.2f}",
                delta=f"{std_diff:.2f} (감소 시 의견 수렴)",
                delta_color="inverse"
            )

            st.subheader(f"📈 {unit_label} 댓글 감정 변화 꺾은선 그래프")
            fig1 = go.Figure()
            fig1.add_trace(go.Scatter(
                x=trend_df["시간구간"],
                y=trend_df["평균감정"],
                mode="lines+markers",
                name="평균 감정 점수",
                line=dict(color="#FF4B4B", width=3),
                customdata=trend_df[["댓글수", "대표댓글"]],
                hovertemplate=(
                    "<b>시간:</b> %{x}<br>"
                    "<b>평균 감정 점수:</b> %{y:.3f}<br>"
                    "<b>댓글 수:</b> %{customdata[0]}개<br>"
                    "<b>인기 댓글:</b> %{customdata[1]}<extra></extra>"
                )
            ))
            fig1.add_hline(y=0, line_dash="dash", line_color="gray", annotation_text="중립 기준선(0)")
            fig1.update_layout(
                yaxis=dict(range=[-1.1, 1.1], title="감정 점수 (-1 부정 ~ +1 긍정)"),
                xaxis_title="시간 (한국 표준시 KST)",
                hovermode="x unified"
            )
            st.plotly_chart(fig1, use_container_width=True)

            st.subheader("🧠 사회심리학 동조 현상 검증: 시간별 의견 분산(표준편차) 변화")
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(
                x=trend_df["시간구간"],
                y=trend_df["감정표준편차"],
                mode="lines+markers",
                name="감정 표준편차",
                line=dict(color="#1F77B4", width=2)
            ))
            fig2.update_layout(yaxis_title="표준편차 (낮을수록 의견 일치)", xaxis_title="시간 (KST)")
            st.plotly_chart(fig2, use_container_width=True)

            with st.expander("📋 수집 및 감정 분석 결과 데이터 표 보기"):
                st.dataframe(result_df[["작성시간_KST", "정제댓글", "감정분류", "감정점수", "좋아요"]])