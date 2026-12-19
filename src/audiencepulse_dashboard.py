"""AudiencePulse professional dashboard — run with Streamlit."""
from collections import Counter
from contextlib import closing
from io import BytesIO
import sqlite3
import uuid
from pathlib import Path
from datetime import datetime, timezone
from urllib.parse import urlparse, parse_qs, urlencode
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
import json
import re

EMOTIONS = {0: "Sadness", 1: "Joy", 2: "Love", 3: "Anger", 4: "Fear", 5: "Surprise"}
ROOT = Path(__file__).resolve().parent
if ROOT.name == "src":
    ROOT = ROOT.parent
MODEL_PATH = ROOT / "results" / "bow_lr" / "bow_logistic_regression.joblib"



API_BASE = "https://public.api.bsky.app/xrpc/"


def parse_post_url(value):
    value = value.strip()
    if "://" not in value:
        value = "https://" + value
    parsed = urlparse(value)
    if parsed.scheme != "https" or parsed.hostname != "bsky.app":
        raise ValueError("Enter a public Bluesky post URL from bsky.app.")
    parts = parsed.path.strip("/").split("/")
    if len(parts) != 4 or parts[0] != "profile" or parts[2] != "post":
        raise ValueError("Copy the link to a specific post, not a profile.")
    actor, rkey = parts[1], parts[3]
    if not re.fullmatch(r"[A-Za-z0-9.:-]+", actor) or not re.fullmatch(r"[A-Za-z0-9._~:-]+", rkey):
        raise ValueError("Invalid post URL.")
    return actor, rkey


def api_get(endpoint, **params):
    req = Request(API_BASE + endpoint + "?" + urlencode(params),
                  headers={"Accept": "application/json", "User-Agent": "AudiencePulse/1.0"})
    try:
        with urlopen(req, timeout=25) as response:
            return json.load(response)
    except HTTPError as err:
        errors = {400:"Invalid or unavailable public post.", 403:"Access denied.", 404:"Post not found.", 429:"Rate limit reached; try again later."}
        raise RuntimeError(errors.get(err.code, f"Bluesky API error (HTTP {err.code}).")) from None
    except (URLError, TimeoutError):
        raise RuntimeError("Could not connect to Bluesky. Check your internet connection.") from None


def collect_post(url):
    actor, rkey = parse_post_url(url)
    if actor.startswith("did:"):
        did = actor
    else:
        profile = api_get("app.bsky.actor.getProfile", actor=actor)
        did = profile.get("did", "")
    if not did.startswith("did:"):
        raise ValueError("Could not resolve the public profile.")
    uri = f"at://{did}/app.bsky.feed.post/{rkey}"
    result = api_get("app.bsky.feed.getPostThread", uri=uri, depth=1, parentHeight=0)
    thread = result.get("thread", {})
    post = thread.get("post")
    if not isinstance(post, dict):
        raise ValueError("The post is unavailable, blocked or deleted.")
    # Only direct public replies; ignore blocked/deleted records and deduplicate IDs.
    seen = set()
    replies = []
    inaccessible = 0
    nodes = thread.get("replies") or []
    for node in nodes:
        item = node.get("post")
        if not isinstance(item, dict):
            inaccessible += 1
            continue
        rid = item.get("uri")
        if not rid or rid in seen:
            continue
        seen.add(rid)
        text = item.get("record", {}).get("text", "")
        if not isinstance(text, str):
            text = ""
        replies.append(text)
    return {
        "post_text": post.get("record", {}).get("text", ""),
        "uri": uri,
        "reported_reply_count": post.get("replyCount"),
        "inaccessible": inaccessible,
        "replies": replies
    }


def preprocess(text):
    # Same normalisation as the trained BoW baseline.
    return re.sub(r"\s+", " ", text.lower()).strip()


def english_status(text):
    from langdetect import detect_langs, LangDetectException
    # Remove URLs only for language detection, not model prediction.
    language_text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    # Very short comments are frequently unreliable for language detection.
    if len(re.findall(r"\b[^\W\d_]+\b", language_text, flags=re.UNICODE)) < 4:
        return "Too short / uncertain"
    try:
        guesses = detect_langs(language_text)
        if not guesses or guesses[0].prob < 0.85:
            return "Too short / uncertain"
        return "English" if guesses[0].lang == "en" else "Non-English"
    except LangDetectException:
        return "Too short / uncertain"


def analyse(comments, model, status_fn=english_status):
    exclusions = Counter()
    eligible = []
    for raw in comments:
        text = preprocess(raw)
        if not text:
            exclusions["Empty"] += 1
            continue
        status = status_fn(text)
        if status != "English":
            exclusions[status] += 1
            continue
        eligible.append(text)
    counts = Counter({name: 0 for name in EMOTIONS.values()})
    if eligible:
        features = model.named_steps["vectorizer"].transform(eligible)
        recognised = features.getnnz(axis=1) > 0
        exclusions["No recognised words"] += int((~recognised).sum())
        selected = [t for t, ok in zip(eligible, recognised) if ok]
        if selected:
            for label in model.predict(selected):
                counts[EMOTIONS[int(label)]] += 1
    assert len(comments) == sum(counts.values()) + sum(exclusions.values())
    return counts, exclusions




# Persistent aggregate records. Raw replies and commenter identities are never saved.
HISTORY_PATH = ROOT / "results" / "audiencepulse" / "history.sqlite3"
ASSETS = ROOT / "assets" / "audiencepulse"
PALETTE = {"Sadness":"#557CA1", "Joy":"#D5A447", "Love":"#AD6C88",
           "Anger":"#B95E51", "Fear":"#8876AB", "Surprise":"#4D9B8E"}
SCOPE = "Public direct replies returned by Bluesky; estimated English only."
NOTICE = "Predicted emotions describe analysed replies, not the entire audience. No Neutral class. Language detection and classification may be imperfect."
MODEL_ID = "BoW + Logistic Regression | cleaned dataset | 15188 features"


def connect_history(path=HISTORY_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path), timeout=10)
    con.execute("CREATE TABLE IF NOT EXISTS analyses (id TEXT PRIMARY KEY, created_at TEXT NOT NULL, payload TEXT NOT NULL)")
    return con


def save_record(record, path=HISTORY_PATH):
    with closing(connect_history(path)) as con:
        with con:
            con.execute("INSERT INTO analyses VALUES (?, ?, ?)",
                        (record["id"], record["created_at"], json.dumps(record, ensure_ascii=False)))


def load_records(path=HISTORY_PATH):
    with closing(connect_history(path)) as con:
        return [json.loads(r[0]) for r in con.execute("SELECT payload FROM analyses ORDER BY created_at DESC, id DESC")]


def delete_record(id_, path=HISTORY_PATH):
    with closing(connect_history(path)) as con:
        with con:
            con.execute("DELETE FROM analyses WHERE id=?", (id_,))


def create_record(url, title, model):
    post = collect_post(url)
    fetched = len(post["replies"])
    counts, exclusions = analyse(post["replies"], model)
    actor, rkey = parse_post_url(url)
    # Normalise URL, never keep tracking query strings.
    canonical_url = f"https://bsky.app/profile/{actor}/post/{rkey}"
    return {
        "id": uuid.uuid4().hex,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "title": title.strip()[:100] or f"Post {rkey}",
        "url": canonical_url,
        "post_uri": post["uri"],
        "fetched": fetched,
        "analysed": int(sum(counts.values())),
        "excluded": int(sum(exclusions.values())),
        "reported_reply_count": post["reported_reply_count"],
        "unavailable": post["inaccessible"],
        "counts": {k:int(v) for k,v in counts.items()},
        "exclusions": {k:int(v) for k,v in exclusions.items() if v},
        "model": MODEL_ID,
        "scope": SCOPE
    }


def dominant(record):
    if not record["analysed"]:
        return "Not available", 0.0
    maximum = max(record["counts"].values())
    return " / ".join(k for k,v in record["counts"].items() if v==maximum), maximum / record["analysed"] * 100


def distribution(record):
    import pandas as pd
    n = record["analysed"]
    df = pd.DataFrame({"Emotion":list(EMOTIONS.values()),
                       "Count":[record["counts"].get(e,0) for e in EMOTIONS.values()]})
    df["Percent (%)"] = df["Count"] / n * 100 if n else 0.0
    return df.sort_values("Count", ascending=False, kind="stable")


def record_label(r):
    return f"{r['title']} · {r['created_at'][:16].replace('T',' ')} UTC · {r['id'][:6]}"


def csv_export(record):
    df = distribution(record)
    return df.assign(analysis_id=record["id"], title=record["title"], post_url=record["url"],
                     collected_at_utc=record["created_at"], fetched=record["fetched"],
                     analysed=record["analysed"], excluded=record["excluded"],
                     scope=record["scope"], model=record["model"]).to_csv(index=False).encode("utf-8-sig")


def pdf_export(record):
    from reportlab.pdfgen import canvas
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.colors import HexColor
    from reportlab.lib.utils import simpleSplit
    def safe(s):
        # Helvetica PDF base font supports Latin text. Keep the report English.
        return str(s).encode("latin-1", "replace").decode("latin-1")

    stream = BytesIO()
    c = canvas.Canvas(stream, pagesize=A4)
    c.setTitle("AudiencePulse | Emotion Analysis")
    w,h=A4
    ink="#23354A"; muted="#66768A"; line="#DEE5EB"; accent="#286F77"
    def text(x,y,value,size=10,color=ink,bold=False):
        c.setFillColor(HexColor(color))
        c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        c.drawString(x,y,safe(value))
    def wrap(x,y,value,width=499,size=10,color=muted):
        for s in simpleSplit(safe(value),"Helvetica",size,width):
            text(x,y,s,size,color)
            y-=size+4
        return y
    text(48,h-49,"AudiencePulse",21,accent,True)
    text(48,h-68,"PUBLIC REPLY EMOTION ANALYSIS",9,muted,True)
    c.setStrokeColor(HexColor(line)); c.line(48,h-83,w-48,h-83)
    y=wrap(48,h-104,record["title"],size=13,color=ink)-8
    y=wrap(48,y,record["url"],size=9)-3
    y=wrap(48,y,"Collected: "+record["created_at"]+" (UTC)",size=9)-12
    for x,label,key in [(48,"Fetched","fetched"),(220,"Analysed","analysed"),(392,"Excluded","excluded")]:
        text(x,y,label,10,muted); text(x,y-24,record[key],21,ink,True)
    y-=57
    name,pct=dominant(record)
    text(48,y,"Most frequent predicted emotion",10,muted)
    text(48,y-20,(f"{name} ({pct:.2f}%)" if record["analysed"] else "Not available"),15,accent,True)
    y-=53
    text(48,y,"Emotion distribution",12,ink,True); y-=22
    text(48,y,"Emotion",9,muted,True);text(410,y,"Count",9,muted,True);text(480,y,"Share",9,muted,True);y-=19
    for row in distribution(record).itertuples(index=False,name=None):
        e,count,pct=row
        text(48,y,e,10)
        c.setFillColor(HexColor("#EAF0F3"));c.roundRect(130,y-2,245,10,2,stroke=0,fill=1)
        if pct>0:
            c.setFillColor(HexColor(PALETTE[e]));c.roundRect(130,y-2,245*pct/100,10,2,stroke=0,fill=1)
        text(410,y,count,10);text(480,y,f"{pct:.2f}%",10)
        y-=24
    y-=8
    text(48,y,"Exclusions",11,ink,True);y-=17
    ex=", ".join(f"{k}: {v}" for k,v in record["exclusions"].items()) or "None"
    y=wrap(48,y,ex,size=9)-7
    y=wrap(48,y,"Bluesky reported reply count: "+str(record.get("reported_reply_count") if record.get("reported_reply_count") is not None else "not reported")+". The returned sample may be incomplete.",size=9)-6
    y=wrap(48,y,SCOPE,size=9)-4
    y=wrap(48,y,NOTICE,size=9)-4
    y=wrap(48,y,"Benchmark: 89.12% Accuracy / 83.29% Macro F1 on 1,986 English tweets; not measured on Bluesky.",size=9)
    c.setStrokeColor(HexColor(line));c.line(48,43,w-48,43)
    text(48,29,"AudiencePulse | "+record["id"][:8],8,muted)
    c.showPage();c.save()
    return stream.getvalue()


def main():
    import streamlit as st
    import pandas as pd
    import joblib
    import plotly.graph_objects as go
    from langdetect import DetectorFactory
    DetectorFactory.seed=42
    st.set_page_config(page_title="AudiencePulse", layout="wide", page_icon="📊", initial_sidebar_state="expanded")
    st.markdown("""
    <style>
    .block-container{max-width:1180px;padding-top:2.1rem;padding-bottom:3rem}
    h1,h2,h3{letter-spacing:-.025em}
    [data-testid="stSidebar"]{border-right:1px solid rgba(128,128,128,.18)}
    [data-testid="stMetric"]{padding:15px 17px;border:1px solid rgba(128,128,128,.22);border-radius:9px}
    [data-testid="stMetricValue"]{font-size:1.9rem}
    .stButton button,.stDownloadButton button{border-radius:6px;font-weight:600}
    </style>
    """,unsafe_allow_html=True)
    with st.sidebar:
        st.title("AudiencePulse")
        st.caption("Bluesky · English replies")
        page=st.radio("Navigation",["Overview","Emotion Analytics","Post Comparison","Analysis History","Model Performance"],label_visibility="collapsed")
        st.divider()
        st.caption("BoW + Logistic Regression")
        st.caption("Public direct replies only")

    @st.cache_resource
    def load_model(path, mtime):
        return joblib.load(path)

    def get_model():
        if not MODEL_PATH.is_file():
            raise RuntimeError("Missing trained model: results/bow_lr/bow_logistic_regression.joblib")
        try:
            model=load_model(str(MODEL_PATH),MODEL_PATH.stat().st_mtime_ns)
            if set(map(int,model.classes_))!=set(EMOTIONS) or len(model.named_steps["vectorizer"].vocabulary_)!=15188:
                raise ValueError("Model mismatch")
            return model
        except Exception:
            raise RuntimeError("The cleaned baseline model could not be loaded. Check the saved file and installed scikit-learn version.") from None

    def plot_style(fig,height=340):
        fig.update_layout(height=height,margin=dict(l=15,r=24,t=25,b=15),
                          font=dict(family="Arial",size=13),legend=dict(orientation="h",y=-.18),
                          paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)")
        return fig

    def draw_bar(record):
        df=distribution(record)
        fig=go.Figure(go.Bar(x=df["Percent (%)"],y=df["Emotion"],orientation="h",
            marker_color=[PALETTE[e] for e in df["Emotion"]],customdata=df["Count"],
            text=[f"{v:.1f}%" for v in df["Percent (%)"]],textposition="outside",
            hovertemplate="%{y}<br>%{customdata} replies · %{x:.2f}%<extra></extra>"))
        fig.update_xaxes(range=[0,110],title="Share of analysed replies (%)",ticksuffix="%")
        fig.update_yaxes(autorange="reversed",title=None)
        st.plotly_chart(plot_style(fig),use_container_width=True)

    def draw_donut(record):
        df=distribution(record)
        fig=go.Figure(go.Pie(labels=df["Emotion"],values=df.Count,hole=.66,sort=False,
          marker=dict(colors=[PALETTE[e] for e in df["Emotion"]]),textinfo="percent",
          hovertemplate="%{label}<br>%{value} replies · %{percent}<extra></extra>"))
        fig.add_annotation(text=f"{record['analysed']}<br>replies",x=.5,y=.5,showarrow=False,font_size=16)
        st.plotly_chart(plot_style(fig),use_container_width=True)

    def metrics(r):
        a,b,c,d=st.columns(4)
        a.metric("Fetched replies",r["fetched"])
        b.metric("Analysed",r["analysed"])
        c.metric("Excluded",r["excluded"])
        n,p=dominant(r);d.metric("Most frequent",n if r["analysed"] else "—",f"{p:.1f}%" if r["analysed"] else None,delta_color="off")

    def exports(r):
        a,b=st.columns(2)
        a.download_button("Download PDF report",pdf_export(r),f"AudiencePulse_{r['id'][:8]}.pdf","application/pdf",use_container_width=True)
        b.download_button("Download CSV results",csv_export(r),f"AudiencePulse_{r['id'][:8]}.csv","text/csv",use_container_width=True)

    def show_record(r,detail=True):
        st.subheader(r["title"])
        st.markdown(f"[Open original post]({r['url']})")
        st.caption(f"{r['created_at']} · {SCOPE}")
        metrics(r)
        if r["analysed"]:
            sorted_counts=sorted(r["counts"].values(),reverse=True)
            if len(sorted_counts)>1 and (sorted_counts[0]-sorted_counts[1])<=1:
                st.info("The top two emotion counts are separated by at most one reply; avoid treating this as a clear emotional majority.")
            st.subheader("Emotion distribution")
            a,b=st.columns([1.55,1])
            with a:draw_bar(r)
            with b:draw_donut(r)
            st.dataframe(distribution(r).round(2),hide_index=True,use_container_width=True)
        else:
            st.info("No eligible replies were available. No emotion estimate is reported.")
        if detail:
            with st.expander("Data coverage and exclusions"):
                st.write("Reported reply count:",r["reported_reply_count"] if r["reported_reply_count"] is not None else "Not reported")
                st.write("Unavailable reply records:",r["unavailable"])
                if r["exclusions"]:st.dataframe(pd.DataFrame(list(r["exclusions"].items()),columns=["Reason","Count"]),hide_index=True,use_container_width=True)
                else:st.caption("No excluded replies.")
                if r["fetched"]:st.write(f"Analysed share of fetched replies: {r['analysed']/r['fetched']:.2%}")
                st.caption("Bluesky may return only a subset of public replies.")
        st.caption(NOTICE)
        exports(r)

    def choose_record(records,key):
        lookup={r["id"]:r for r in records}
        id_=st.selectbox("Select analysis",list(lookup),format_func=lambda id_:record_label(lookup[id_]),key=key)
        return lookup[id_]

    records=load_records()

    if page=="Overview":
        st.title("Overview")
        st.caption("Analyse a public Bluesky post using your trained emotion classifier.")
        with st.form("collect"):
            url=st.text_input("Bluesky post URL",placeholder="https://bsky.app/profile/.../post/...")
            title=st.text_input("Analysis name (optional)",placeholder="e.g. Product launch reactions")
            submit=st.form_submit_button("Analyse replies",type="primary",use_container_width=True)
        if submit:
            try:
                with st.spinner("Retrieving public replies and classifying text…"):
                    current=create_record(url,title,get_model())
                    save_record(current)
                    st.session_state["latest_record_id"]=current["id"]
                records=load_records()
                st.success("Analysis saved locally.")
            except (RuntimeError,ValueError) as e:
                st.error(str(e))
            except Exception as e:
                st.error("Analysis could not be completed. Check the network, model and local storage.")
        if records:
            current=next((r for r in records if r["id"]==st.session_state.get("latest_record_id")),records[0])
            st.divider()
            show_record(current)
        else:
            st.info("Paste a post URL to create your first saved analysis.")

    elif page=="Emotion Analytics":
        st.title("Emotion Analytics")
        if not records:
            st.info("Run an analysis in Overview first.")
        else:
            r=choose_record(records,"analytics_record")
            show_record(r)
            if r["analysed"]:
                st.subheader("Analysis coverage")
                fig=go.Figure()
                for label,count,color in [("Analysed",r["analysed"],"#4D9B8E"),("Excluded",r["excluded"],"#C6CDD5")]:
                    fig.add_trace(go.Bar(name=label,y=["Fetched replies"],x=[count],orientation="h",marker_color=color,hovertemplate="%{x} replies<extra></extra>"))
                fig.update_layout(barmode="stack",height=180)
                st.plotly_chart(plot_style(fig,180),use_container_width=True)

    elif page=="Post Comparison":
        st.title("Post Comparison")
        st.caption("Compare emotion shares across saved analyses. Sample sizes are shown for context.")
        if len(records)<2:
            st.info("Analyse at least two posts in Overview first.")
        else:
            lookup={r["id"]:r for r in records}
            ids=st.multiselect("Choose 2–6 saved analyses",list(lookup),default=list(lookup)[:2],format_func=lambda id_:record_label(lookup[id_]),max_selections=6)
            selected=[lookup[k] for k in ids]
            if len(selected)<2:st.info("Select at least two analyses.")
            else:
                fig=go.Figure(); comparison=[]
                for r in selected:
                    row=distribution(r).set_index("Emotion").reindex(list(EMOTIONS.values()))
                    label=f"{r['title']} · {r['id'][:5]}"
                    if r["analysed"]:
                        fig.add_trace(go.Bar(name=label,x=list(EMOTIONS.values()),y=row["Percent (%)"],customdata=row["Count"],hovertemplate="%{x}: %{y:.2f}% (%{customdata} replies)<extra>%{fullData.name}</extra>"))
                    n,p=dominant(r)
                    comparison.append({"Analysis":label,"Fetched":r["fetched"],"Analysed":r["analysed"],"Most frequent":n,"Share (%)":p if r["analysed"] else None,**{e:float(row.loc[e,"Percent (%)"]) if r["analysed"] else None for e in EMOTIONS.values()}})
                fig.update_layout(barmode="group")
                fig.update_yaxes(title="Share of analysed replies (%)",range=[0,100],ticksuffix="%")
                st.plotly_chart(plot_style(fig,420),use_container_width=True)
                cdf=pd.DataFrame(comparison)
                st.dataframe(cdf.round(2),hide_index=True,use_container_width=True)
                st.download_button("Download comparison CSV",cdf.to_csv(index=False),"AudiencePulse_comparison.csv","text/csv")
                st.caption("Differences are descriptive, not causal; samples may differ in size, topic, time and completeness.")

    elif page=="Analysis History":
        st.title("Analysis History")
        st.caption("Saved locally on this computer; raw reply texts and commenter identities are not retained.")
        if not records:st.info("No recorded analyses yet.")
        else:
            df=pd.DataFrame([{"Analysis":r["title"],"UTC":r["created_at"],"Fetched":r["fetched"],"Analysed":r["analysed"],"Most frequent":dominant(r)[0]} for r in records])
            st.dataframe(df,hide_index=True,use_container_width=True)
            r=choose_record(records,"history_record")
            show_record(r)
            with st.expander("Delete this saved analysis"):
                confirmed=st.checkbox("Confirm deletion from this computer",key=f"confirm_{r['id']}")
                if st.button("Delete analysis",disabled=not confirmed,key=f"delete_{r['id']}"):
                    delete_record(r["id"])
                    if st.session_state.get("latest_record_id")==r["id"]:st.session_state.pop("latest_record_id")
                    st.rerun()

    else:
        st.title("Model Performance")
        st.caption("Reported experimental results from the cleaned English tweet dataset; not a measured Bluesky benchmark.")
        a,b,c=st.columns(3);a.metric("Test samples","1,986");b.metric("BoW test accuracy","89.12%");c.metric("BoW test Macro F1","83.29%")
        bench=pd.DataFrame({"Model":["Bag of Words + Logistic Regression","Averaged GloVe + MLP"],"Accuracy (%)":[89.1239,60.4733],"Macro F1 (%)":[83.2930,50.3383]})
        st.dataframe(bench.round(2),hide_index=True,use_container_width=True)
        tabs=st.tabs(["Final evaluation","Dataset & EDA","Feature extraction","Training"])
        groups=[
            [("Final model comparison","final_comparison.png"),("Correct/incorrect predictions","correct_incorrect.png"),("BoW confusion matrix","bow_confusion_counts.png"),("MLP confusion matrix","mlp_confusion_counts.png"),("BoW normalised matrix","bow_confusion_normalised.png"),("MLP normalised matrix","mlp_confusion_normalised.png"),("Per-class F1","test_class_f1.png"),("Validation vs test","validation_test.png"),("Error analysis","error_pairs.png")],
            [("Overall class distribution","class_distribution.webp"),("Dataset split distribution","split_distribution.webp"),("Text length distribution","text_length_distribution.webp"),("Samples removed","cleaning_removed.png"),("Leakage before and after","leakage_before_after.png"),("Conflicting labels","conflicting_pairs.png")],
            [("Embedding coverage","embedding_coverage.png"),("Out-of-vocabulary words","oov_distribution.png")],
            [("BoW before and after cleaning","bow_before_after.png"),("MLP loss curves","mlp_loss.png"),("MLP validation performance","mlp_performance.png"),("Validation per-class F1","validation_class_f1.png")]
        ]
        for tab,group in zip(tabs,groups):
            with tab:
                for i in range(0,len(group),2):
                    cols=st.columns(2)
                    for col,(label,name) in zip(cols,group[i:i+2]):
                        with col:
                            path=ASSETS/"charts"/name
                            if path.is_file():st.image(str(path),caption=label,use_container_width=True)
                            else:st.warning(f"Missing chart: {name}. Copy the bundled assets folder to your project root.")
        st.caption("Charts come from the earlier results archive; original EDA files and reconstructed plots from actual reported values. Training time was not recorded.")
        archive_csv=ASSETS/"data"/"final_test_metrics.csv"
        if archive_csv.is_file():st.download_button("Download original recorded metrics CSV",archive_csv.read_bytes(),"final_test_metrics.csv","text/csv")


if __name__=="__main__":
    main()
