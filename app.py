import streamlit as st
import pandas as pd
import numpy as np
import pickle, re, scipy.sparse, warnings, nltk, os
warnings.filterwarnings("ignore")

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from textblob import TextBlob
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.metrics import (accuracy_score, confusion_matrix,
    classification_report, roc_auc_score, roc_curve, f1_score)
from sklearn.calibration import CalibratedClassifierCV
import shap

for p in ["punkt","punkt_tab","stopwords","wordnet"]:
    nltk.download(p, quiet=True)

# ── Page config ──────────────────────────────────────────────────
st.set_page_config(page_title="Fake Review Detector", page_icon="🔍",
                   layout="wide", initial_sidebar_state="expanded")

# ── CSS ──────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Inter:wght@300;400;500;600&display=swap');
html,body,[class*="css"]{font-family:'Inter',sans-serif;}
.stApp{background:linear-gradient(135deg,#0a0e1a 0%,#0d1117 60%,#0a0e1a 100%);}
[data-testid="stSidebar"]{background:#0d1117;border-right:1px solid #21262d;}
.hero{background:#161b22;border:1px solid #21262d;border-radius:14px;padding:2rem 2.5rem;margin-bottom:1.5rem;}
.htitle{font-family:'Space Mono',monospace;font-size:1.8rem;font-weight:700;color:#e6edf3;margin:0;}
.htitle span{color:#58a6ff;}
.hsub{color:#8b949e;font-size:.9rem;margin-top:.3rem;}
.badge{display:inline-block;background:#21262d;border:1px solid #30363d;border-radius:20px;padding:.18rem .65rem;font-size:.72rem;color:#8b949e;margin:.2rem;}
.badge.b{border-color:#1f6feb;color:#58a6ff;background:#0d2137;}
.badge.g{border-color:#238636;color:#3fb950;background:#0d2619;}
.badge.r{border-color:#da3633;color:#f85149;background:#2d1518;}
.badge.p{border-color:#8957e5;color:#bc8cff;background:#1a1040;}
.badge.o{border-color:#e67e22;color:#ff9f43;background:#2a1a06;}
.mrow{display:grid;grid-template-columns:repeat(4,1fr);gap:1rem;margin-bottom:1.5rem;}
.mc{background:#161b22;border:1px solid #21262d;border-radius:12px;padding:1rem 1.25rem;}
.mc.b{border-left:3px solid #58a6ff;}.mc.g{border-left:3px solid #3fb950;}
.mc.r{border-left:3px solid #f85149;}.mc.p{border-left:3px solid #bc8cff;}.mc.o{border-left:3px solid #ff9f43;}
.ml{font-size:.68rem;color:#8b949e;text-transform:uppercase;letter-spacing:.8px;}
.mv{font-family:'Space Mono',monospace;font-size:1.8rem;font-weight:700;color:#e6edf3;}
.ms{font-size:.72rem;color:#8b949e;}
.sec{font-family:'Space Mono',monospace;font-size:.82rem;color:#58a6ff;text-transform:uppercase;letter-spacing:2px;margin:1.8rem 0 .8rem;padding-bottom:.4rem;border-bottom:1px solid #21262d;}
.pred-g{background:linear-gradient(135deg,#0d2619,#161b22);border:2px solid #238636;border-radius:14px;padding:1.6rem;text-align:center;}
.pred-f{background:linear-gradient(135deg,#2d1518,#161b22);border:2px solid #da3633;border-radius:14px;padding:1.6rem;text-align:center;}
.plbl{font-family:'Space Mono',monospace;font-size:1.8rem;font-weight:700;margin:.3rem 0;}
.pcnf{font-size:.88rem;color:#8b949e;}
.ens-card{background:linear-gradient(135deg,#1a1000,#161b22);border:2px solid #ff9f43;border-radius:14px;padding:1.4rem 1.8rem;margin:.8rem 0;}
.lstm-card{background:linear-gradient(135deg,#0f0820,#161b22);border:2px solid #bc8cff;border-radius:14px;padding:1.4rem 1.8rem;margin:.8rem 0;}
.pg{display:inline-block;background:#0d2619;border:1px solid #238636;border-radius:20px;padding:.16rem .6rem;margin:.15rem;font-size:.78rem;color:#3fb950;font-family:'Space Mono',monospace;}
.pr{display:inline-block;background:#2d1518;border:1px solid #da3633;border-radius:20px;padding:.16rem .6rem;margin:.15rem;font-size:.78rem;color:#f85149;font-family:'Space Mono',monospace;}
.ibox{background:#0d2137;border:1px solid #1f6feb;border-radius:9px;padding:.85rem 1rem;margin:.5rem 0;font-size:.84rem;color:#8b949e;line-height:1.6;}
.stButton>button{background:linear-gradient(135deg,#1f6feb,#388bfd);color:#fff;border:none;border-radius:8px;font-weight:600;padding:.5rem 2rem;}
.stTextArea textarea{background:#161b22!important;border-color:#30363d!important;color:#e6edf3!important;}
footer{display:none;} #MainMenu{visibility:hidden;}
</style>""", unsafe_allow_html=True)

# ── Constants ────────────────────────────────────────────────────
C = {"fake":"#f85149","genuine":"#3fb950","neutral":"#58a6ff",
     "purple":"#bc8cff","amber":"#e3b341","orange":"#ff9f43"}
PL = dict(paper_bgcolor="#161b22", plot_bgcolor="#161b22",
          font=dict(color="#c9d1d9",family="Inter"),
          xaxis=dict(gridcolor="#21262d",linecolor="#30363d"),
          yaxis=dict(gridcolor="#21262d",linecolor="#30363d"),
          margin=dict(l=40,r=20,t=40,b=40))
MODEL_COLORS = {
    "Logistic Regression":"#58a6ff","Random Forest":"#3fb950",
    "Linear SVM":"#f85149","Gradient Boosting":"#e3b341",
    "Naive Bayes":"#bc8cff","Voting Ensemble":"#ff9f43","Bi-LSTM":"#c084fc"
}
MODEL_SHORT = {
    "Logistic Regression":"LR","Random Forest":"RF","Linear SVM":"SVM",
    "Gradient Boosting":"GB","Naive Bayes":"NB","Voting Ensemble":"ENS","Bi-LSTM":"LSTM"
}

# ── NLP helpers ──────────────────────────────────────────────────
_lem = WordNetLemmatizer()
_sw  = set(stopwords.words("english"))

def clean_text(text):
    t = str(text).lower()
    t = re.sub(r"http\S+|www\S+","",t)
    t = re.sub(r"[^a-zA-Z\s]","",t)
    t = re.sub(r"\s+"," ",t).strip()
    tok = nltk.word_tokenize(t)
    return " ".join([_lem.lemmatize(w) for w in tok if w not in _sw and len(w)>2])

# ── Load data ────────────────────────────────────────────────────
@st.cache_data
def load_data():
    return pd.read_csv("reviews.csv")

# ── Load classical models ─────────────────────────────────────────
@st.cache_resource
def load_models():
    with open("tfidf_vectorizer.pkl","rb") as f: vec = pickle.load(f)
    Xte = scipy.sparse.load_npz("X_test_tfidf.npz")
    yte = pd.read_csv("y_test_labels.csv").iloc[:,0]

    model_files = {
        "Logistic Regression": "lr_model.pkl",
        "Random Forest":       "rf_model.pkl",
        "Linear SVM":          "svm_model.pkl",
        "Gradient Boosting":   "gb_model.pkl",
        "Naive Bayes":         "nb_model.pkl",
    }
    clfs = {}
    for name, fname in model_files.items():
        try:
            with open(fname,"rb") as f: clfs[name] = pickle.load(f)
        except FileNotFoundError:
            pass

    res = {}
    for name, clf in clfs.items():
        yp = clf.predict(Xte)
        try:    prob = clf.predict_proba(Xte)[:,1]
        except: prob = clf.decision_function(Xte)
        res[name] = {
            "model":clf, "accuracy":accuracy_score(yte,yp),
            "f1":f1_score(yte,yp,average="weighted"),
            "auc":roc_auc_score(yte,prob),
            "y_pred":yp,"y_prob":prob,"kind":"classical"
        }

    # ── Voting Ensemble (LR + NB + SVM) ──────────────────────────
    try:
        with open("ensemble_lr.pkl","rb")  as f: ens_lr  = pickle.load(f)
        with open("ensemble_nb.pkl","rb")  as f: ens_nb  = pickle.load(f)
        with open("ensemble_svm.pkl","rb") as f: ens_svm = pickle.load(f)
        lr_p  = ens_lr.predict_proba(Xte)[:,1]
        nb_p  = ens_nb.predict_proba(Xte)[:,1]
        svm_p = ens_svm.predict_proba(Xte)[:,1]
        ens_prob = 0.4*lr_p + 0.3*svm_p + 0.3*nb_p
        ens_pred = (ens_prob>=0.5).astype(int)
        res["Voting Ensemble"] = {
            "model":None,"lr_base":ens_lr,"nb_base":ens_nb,"svm_base":ens_svm,
            "accuracy":accuracy_score(yte,ens_pred),
            "f1":f1_score(yte,ens_pred,average="weighted"),
            "auc":roc_auc_score(yte,ens_prob),
            "y_pred":ens_pred,"y_prob":ens_prob,"kind":"ensemble"
        }
    except FileNotFoundError:
        pass

    lr_for_shap = clfs.get("Logistic Regression", list(clfs.values())[0])
    bg   = Xte[np.random.choice(Xte.shape[0],size=min(300,Xte.shape[0]),replace=False)]
    expl = shap.LinearExplainer(lr_for_shap,bg,feature_perturbation="interventional")
    feat = vec.get_feature_names_out()
    return vec, res, expl, feat, yte, Xte

# ── Load Bi-LSTM ─────────────────────────────────────────────────
@st.cache_resource
def load_lstm():
    try:
        import tensorflow as tf
        from tensorflow.keras.preprocessing.sequence import pad_sequences
        model = tf.keras.models.load_model("bilstm_model.keras")
        import pickle
        with open("lstm_tokenizer.pkl","rb") as f: tok = pickle.load(f)
        with open("lstm_params.pkl","rb") as f: params = pickle.load(f)
        return model, tok, params
    except Exception as e:
        return None, None, None

# ── Load everything ───────────────────────────────────────────────
data = load_data()
with st.spinner("Loading models…"):
    vectorizer, results, explainer, feature_names, y_test, X_test_tfidf = load_models()
    lstm_model, lstm_tokenizer, lstm_params = load_lstm()

# If LSTM loaded, add it to results for leaderboard display
if lstm_model is not None and "y_pred_lstm" in st.session_state:
    pass  # loaded from session if available

# Load pre-computed LSTM metrics if saved
lstm_metrics = None
if os.path.exists("lstm_metrics.pkl"):
    with open("lstm_metrics.pkl","rb") as f:
        lstm_metrics = pickle.load(f)
    results["Bi-LSTM"] = {
        "model":None,"accuracy":lstm_metrics["accuracy"],
        "f1":lstm_metrics["f1"],"auc":lstm_metrics["auc"],
        "y_pred":np.array(lstm_metrics["y_pred"]),
        "y_prob":np.array(lstm_metrics["y_prob"]),"kind":"lstm"
    }

indiv_classical = {k:v for k,v in results.items() if v.get("kind")=="classical"}
has_ensemble    = "Voting Ensemble" in results
has_lstm        = "Bi-LSTM" in results
best_overall    = max(results, key=lambda x: results[x]["accuracy"])
best_acc        = results[best_overall]["accuracy"]
all_mnames      = list(results.keys())

# ── Sidebar ───────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding:.8rem 0 .4rem'>
      <div style='font-family:Space Mono,monospace;font-size:1.1rem;color:#58a6ff;font-weight:700'>🔍 FakeGuard</div>
      <div style='font-size:.74rem;color:#8b949e;margin-top:.15rem'>Review Detection System</div>
    </div>
    <hr style='border-color:#21262d;margin:.6rem 0'>""", unsafe_allow_html=True)

    page = st.radio("nav", [
        "🏠  Home", "📊  EDA", "🤖  ML Models",
        "🧠  Bi-LSTM", "🤝  Ensemble", "💡  SHAP", "🔍  Detector"
    ], label_visibility="collapsed")

    st.markdown("<hr style='border-color:#21262d;margin:.8rem 0'>", unsafe_allow_html=True)
    status_rows = ""
    for name in ["Logistic Regression","Random Forest","Linear SVM",
                 "Gradient Boosting","Naive Bayes","Voting Ensemble","Bi-LSTM"]:
        ok = name in results
        status_rows += f"<div style='font-size:.7rem;color:{'#3fb950' if ok else '#8b949e'}'>"
        status_rows += f"{'✅' if ok else '❌'} {name}</div>"
    st.markdown(f"""
    <div style='font-size:.72rem;color:#8b949e;line-height:1.9'>
      <b style='color:#c9d1d9'>Loaded</b><br>{status_rows}<br>
      <b style='color:#c9d1d9'>Best Model</b><br>
      <span style='color:#3fb950'>{best_overall}</span><br>{best_acc*100:.1f}%
    </div>""", unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════
# HOME
# ════════════════════════════════════════════════════════════════
if "Home" in page:
    st.markdown(f"""
    <div class='hero'>
      <div class='htitle'>🔍 Fake Review <span>Detector</span></div>
      <div class='hsub'>NLP + ML pipeline · LR · RF · SVM · GB · NB · Voting Ensemble · Bi-LSTM · SHAP</div>
      <div style='margin-top:.9rem'>
        <span class='badge b'>TF-IDF + Bigrams</span>
        <span class='badge g'>5 Classical ML</span>
        <span class='badge o'>Voting Ensemble</span>
        <span class='badge p'>Bi-LSTM</span>
        <span class='badge r'>SHAP</span>
        <span class='badge g'>{len(data):,} Reviews</span>
      </div>
    </div>""", unsafe_allow_html=True)

    lstm_badge = f"<div class='mc p'><div class='ml'>Bi-LSTM Acc</div><div class='mv'>{results['Bi-LSTM']['accuracy']*100:.1f}%</div><div class='ms'>Deep Learning</div></div>" if has_lstm else "<div class='mc p'><div class='ml'>Bi-LSTM</div><div class='mv'>—</div><div class='ms'>Run Cell 33</div></div>"
    st.markdown(f"""
    <div class='mrow'>
      <div class='mc b'><div class='ml'>Dataset</div><div class='mv'>{len(data)//1000}K</div><div class='ms'>Amazon reviews</div></div>
      <div class='mc g'><div class='ml'>Best Accuracy</div><div class='mv'>{best_acc*100:.1f}%</div><div class='ms'>{best_overall}</div></div>
      <div class='mc o'><div class='ml'>Total Models</div><div class='mv'>{len(results)}</div><div class='ms'>incl. ensemble+LSTM</div></div>
      {lstm_badge}
    </div>""", unsafe_allow_html=True)

    st.markdown("<div class='sec'>Complete Model Leaderboard</div>", unsafe_allow_html=True)
    rows = []
    for rank,(n,r) in enumerate(sorted(results.items(),key=lambda x:x[1]["accuracy"],reverse=True),1):
        tag  = "🥇" if rank==1 else "🥈" if rank==2 else "🥉" if rank==3 else f"#{rank}"
        kind = {"classical":"🤖 Classical","ensemble":"🤝 Ensemble","lstm":"🧠 Deep Learning"}.get(r.get("kind","classical"),"🤖")
        rows.append({"Rank":tag,"Model":n,"Type":kind,
                     "Accuracy":f"{r['accuracy']*100:.2f}%",
                     "F1-Score":f"{r['f1']:.4f}","AUC-ROC":f"{r['auc']:.4f}"})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.markdown("""
    <div class='ibox'>
      <b style='color:#58a6ff'>Pipeline</b><br>
      Raw CSV → Text Cleaning (lemmatize, stopwords) → Feature Engineering (8 features)
      → TF-IDF (10K, bigrams) → 5 Classical ML + Voting Ensemble (LR+NB+SVM) + Bi-LSTM → SHAP
    </div>""", unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════
# EDA
# ════════════════════════════════════════════════════════════════
elif "EDA" in page:
    st.markdown("<div class='htitle' style='font-family:Space Mono,monospace;color:#e6edf3;font-size:1.45rem;margin-bottom:1rem'>📊 Exploratory Data Analysis</div>", unsafe_allow_html=True)
    counts = data["label"].value_counts()
    c1,c2 = st.columns(2)
    with c1:
        fig=go.Figure(go.Bar(x=["Fake (CG)","Genuine (OR)"],y=[counts.get("CG",0),counts.get("OR",0)],
            marker_color=[C["fake"],C["genuine"]],text=[f"{counts.get('CG',0):,}",f"{counts.get('OR',0):,}"],
            textposition="outside",textfont=dict(color="#c9d1d9")))
        fig.update_layout(**PL,title="Label Distribution",height=300,showlegend=False)
        st.plotly_chart(fig,use_container_width=True)
    with c2:
        fig2=go.Figure()
        for lbl,col,nm in [("CG",C["fake"],"Fake"),("OR",C["genuine"],"Genuine")]:
            s=data[data["label"]==lbl]["rating"].value_counts().sort_index()
            fig2.add_trace(go.Scatter(x=s.index,y=s.values,mode="lines+markers",name=nm,line=dict(color=col,width=2.5),marker=dict(size=7)))
        fig2.update_layout(**PL,title="Rating Distribution",height=300)
        st.plotly_chart(fig2,use_container_width=True)
    c3,c4=st.columns(2)
    with c3:
        fig3=go.Figure()
        for lbl,col,nm in [("CG",C["fake"],"Fake"),("OR",C["genuine"],"Genuine")]:
            fig3.add_trace(go.Histogram(x=data[data["label"]==lbl]["text_"].str.len().clip(upper=1000),name=nm,marker_color=col,opacity=.65,nbinsx=40))
        fig3.update_layout(**PL,barmode="overlay",title="Review Length",height=300)
        st.plotly_chart(fig3,use_container_width=True)
    with c4:
        fig4=go.Figure()
        for lbl,col,nm in [("CG",C["fake"],"Fake"),("OR",C["genuine"],"Genuine")]:
            fig4.add_trace(go.Box(y=data[data["label"]==lbl]["text_"].str.split().str.len().clip(upper=200),name=nm,marker_color=col,boxmean=True))
        fig4.update_layout(**PL,title="Word Count",height=300)
        st.plotly_chart(fig4,use_container_width=True)
    st.markdown("<div class='sec'>Top Categories</div>",unsafe_allow_html=True)
    cc=data["category"].value_counts().head(10)
    fig5=go.Figure(go.Bar(x=cc.values,y=cc.index,orientation="h",marker_color=C["neutral"],
        text=cc.values,textposition="outside",textfont=dict(color="#c9d1d9")))
    fig5.update_layout(PL,title="Top 10 Categories",height=360,yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig5,use_container_width=True)
    st.markdown("<div class='sec'>Sentiment Analysis</div>",unsafe_allow_html=True)
    with st.spinner("Computing…"):
        samp=data.sample(min(400,len(data)),random_state=42).copy()
        samp["pol"]=samp["text_"].apply(lambda x:TextBlob(str(x)).sentiment.polarity)
        samp["sub"]=samp["text_"].apply(lambda x:TextBlob(str(x)).sentiment.subjectivity)
    c5,c6=st.columns(2)
    for ax_col,cn,title in [(c5,"pol","Polarity"),(c6,"sub","Subjectivity")]:
        with ax_col:
            fig_s=go.Figure()
            for lbl,col,nm in [("CG",C["fake"],"Fake"),("OR",C["genuine"],"Genuine")]:
                fig_s.add_trace(go.Histogram(x=samp[samp["label"]==lbl][cn],name=nm,marker_color=col,opacity=.65,nbinsx=30))
            fig_s.update_layout(**PL,barmode="overlay",title=title,height=280)
            st.plotly_chart(fig_s,use_container_width=True)
    st.markdown("<div class='sec'>Word Clouds</div>",unsafe_allow_html=True)
    with st.spinner("Generating…"):
        tmp=data.copy(); tmp["cl"]=tmp["text_"].apply(clean_text)
        wc1,wc2=st.columns(2)
        for col,lbl,cmap,title,tc in [(wc1,"CG","Reds","Fake Reviews",C["fake"]),(wc2,"OR","Greens","Genuine Reviews",C["genuine"])]:
            txt=" ".join(tmp[tmp["label"]==lbl]["cl"].dropna().head(2000))
            wc=WordCloud(width=700,height=280,background_color="#161b22",colormap=cmap,max_words=80,collocations=False).generate(txt or "review")
            fw,ax=plt.subplots(figsize=(7,2.8)); fw.patch.set_facecolor("#161b22"); ax.set_facecolor("#161b22")
            ax.imshow(wc,interpolation="bilinear"); ax.axis("off"); ax.set_title(title,color=tc,fontsize=12,pad=6)
            col.pyplot(fw,use_container_width=True); plt.close()

# ════════════════════════════════════════════════════════════════
# ML MODELS — all 5 individual classical
# ════════════════════════════════════════════════════════════════
elif "ML Models" in page:
    st.markdown("<div class='htitle' style='font-family:Space Mono,monospace;color:#e6edf3;font-size:1.45rem;margin-bottom:1rem'>🤖 Classical ML — All 5 Models</div>", unsafe_allow_html=True)
    st.markdown("<div class='ibox'>Five classical ML classifiers trained on TF-IDF features. See 🧠 Bi-LSTM tab for the deep learning model and 🤝 Ensemble tab for the combined model.</div>", unsafe_allow_html=True)

    mnames_c = list(indiv_classical.keys())
    snames_c = [MODEL_SHORT.get(n,n[:4]) for n in mnames_c]
    bcolors_c= [MODEL_COLORS.get(n,"#888") for n in mnames_c]

    # Metric summary cards
    best_c = max(indiv_classical, key=lambda x: indiv_classical[x]["accuracy"])
    mc_cols = st.columns(len(indiv_classical))
    for col,(name,r) in zip(mc_cols, sorted(indiv_classical.items(),key=lambda x:x[1]["accuracy"],reverse=True)):
        sn = MODEL_SHORT.get(name,name[:4])
        col.markdown(f"""
        <div class='mc {"g" if name==best_c else "b"}' style='text-align:center'>
          <div class='ml'>{sn}{"  🥇" if name==best_c else ""}</div>
          <div class='mv' style='font-size:1.25rem'>{r['accuracy']*100:.1f}%</div>
          <div class='ms'>F1 {r['f1']:.3f} · AUC {r['auc']:.3f}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<div class='sec'>Accuracy · F1-Score · AUC-ROC</div>", unsafe_allow_html=True)
    c1,c2,c3=st.columns(3)
    for ax_col,metric,title,rng in [(c1,"accuracy","Accuracy (%)",[70,100]),(c2,"f1","F1-Score",[0.7,1.0]),(c3,"auc","AUC-ROC",[0.7,1.0])]:
        with ax_col:
            vals=[indiv_classical[m][metric]*(100 if metric=="accuracy" else 1) for m in mnames_c]
            txt=[f"{v:.1f}%" if metric=="accuracy" else f"{v:.3f}" for v in vals]
            fig=go.Figure(go.Bar(x=snames_c,y=vals,marker_color=bcolors_c,text=txt,textposition="outside",textfont=dict(color="#c9d1d9")))
            fig.update_layout(PL,title=title,height=320,yaxis=dict(range=rng,gridcolor="#21262d"))
            st.plotly_chart(fig,use_container_width=True)

    st.markdown("<div class='sec'>ROC Curves</div>", unsafe_allow_html=True)
    fig_roc=go.Figure()
    for name in mnames_c:
        r=indiv_classical[name]; fpr,tpr,_=roc_curve(y_test,r["y_prob"])
        fig_roc.add_trace(go.Scatter(x=fpr,y=tpr,mode="lines",
            name=f"{MODEL_SHORT.get(name,name)} — AUC {r['auc']:.3f}",
            line=dict(color=MODEL_COLORS.get(name,"#888"),width=2.5)))
    fig_roc.add_trace(go.Scatter(x=[0,1],y=[0,1],mode="lines",line=dict(color="#444",dash="dash"),showlegend=False))
    fig_roc.update_layout(**PL,title="ROC Curves — All 5 Classical Models",height=400,
                          xaxis_title="False Positive Rate",yaxis_title="True Positive Rate",
                          legend=dict(bgcolor="#161b22",bordercolor="#30363d",borderwidth=1))
    st.plotly_chart(fig_roc,use_container_width=True)

    st.markdown("<div class='sec'>Confusion Matrices</div>", unsafe_allow_html=True)
    items_c=list(indiv_classical.items())
    row1=st.columns(3)
    for i in range(min(3,len(items_c))):
        name,r=items_c[i]
        with row1[i]:
            cm=confusion_matrix(y_test,r["y_pred"])
            pct=cm.astype("float")/cm.sum(axis=1)[:,np.newaxis]*100
            fig_cm=go.Figure(go.Heatmap(z=pct,x=["Pred Fake","Pred Genuine"],y=["True Fake","True Genuine"],
                colorscale=[[0,"#161b22"],[0.5,"#1f6feb"],[1,"#58a6ff"]],
                text=[[f"{v:.1f}%" for v in row] for row in pct],
                texttemplate="%{text}",textfont=dict(size=13,color="white"),showscale=False))
            fig_cm.update_layout(PL,height=240,
                title=f"{name}  ({r['accuracy']*100:.2f}%)" + (" 🥇" if name==best_c else ""),
                margin=dict(l=8,r=8,t=55,b=8))
            st.plotly_chart(fig_cm,use_container_width=True)
    if len(items_c)>3:
        rem=len(items_c)-3
        row2=st.columns(rem)
        for i in range(rem):
            name,r=items_c[3+i]
            with row2[i]:
                cm=confusion_matrix(y_test,r["y_pred"])
                pct=cm.astype("float")/cm.sum(axis=1)[:,np.newaxis]*100
                fig_cm=go.Figure(go.Heatmap(z=pct,x=["Pred Fake","Pred Genuine"],y=["True Fake","True Genuine"],
                    colorscale=[[0,"#161b22"],[0.5,"#1f6feb"],[1,"#58a6ff"]],
                    text=[[f"{v:.1f}%" for v in row] for row in pct],
                    texttemplate="%{text}",textfont=dict(size=13,color="white"),showscale=False))
                fig_cm.update_layout(PL,height=240,title=f"{name}  ({r['accuracy']*100:.2f}%)",margin=dict(l=8,r=8,t=55,b=8))
                st.plotly_chart(fig_cm,use_container_width=True)

    st.markdown("<div class='sec'>Classification Report</div>", unsafe_allow_html=True)
    sel=st.selectbox("Select model",list(indiv_classical.keys()))
    rpt=classification_report(y_test,indiv_classical[sel]["y_pred"],target_names=["Fake","Genuine"],output_dict=True)
    st.dataframe(pd.DataFrame(rpt).T.round(4),use_container_width=True)

# ════════════════════════════════════════════════════════════════
# BI-LSTM PAGE
# ════════════════════════════════════════════════════════════════
elif "Bi-LSTM" in page:
    st.markdown("<div class='htitle' style='font-family:Space Mono,monospace;color:#e6edf3;font-size:1.45rem;margin-bottom:1rem'>🧠 Bidirectional LSTM</div>", unsafe_allow_html=True)

    st.markdown("""
    <div class='ibox'>
      <b style='color:#bc8cff'>What is a Bidirectional LSTM?</b><br>
      A deep learning model that reads each review <b>forward</b> (left→right) AND <b>backward</b>
      (right→left) simultaneously. This lets it understand context from both directions — "not bad"
      is understood differently depending on what comes before and after it.
      Unlike classical ML which uses TF-IDF word counts, the Bi-LSTM learns word embeddings
      (128-dimensional vectors) that capture meaning, then uses two stacked LSTM layers (128 + 64 units)
      to detect sequential patterns in text.
    </div>""", unsafe_allow_html=True)

    if not has_lstm:
        st.warning("⚠️ Bi-LSTM metrics not found. Run Cell 33 in the notebook first (it saves `lstm_metrics.pkl`), then restart the app.")
        st.markdown("""
        <div class='lstm-card'>
          <div style='font-size:.72rem;color:#8b949e;text-transform:uppercase;letter-spacing:2px'>Architecture</div>
          <div style='margin-top:.8rem;font-size:.85rem;color:#c9d1d9;line-height:2'>
            Embedding (5000 vocab, 128 dim) →
            Bidirectional LSTM (128 units, dropout 0.3) →
            Bidirectional LSTM (64 units, dropout 0.3) →
            Dense (64, ReLU) → Dropout (0.4) →
            Dense (32, ReLU) → Dropout (0.3) →
            Dense (1, Sigmoid)
          </div>
        </div>""", unsafe_allow_html=True)
    else:
        lr = results["Bi-LSTM"]

        # ── Metric card ───────────────────────────────────────────
        st.markdown(f"""
        <div class='lstm-card'>
          <div style='font-size:.72rem;color:#8b949e;text-transform:uppercase;letter-spacing:2px'>
            🧠 Bidirectional LSTM Results
          </div>
          <div style='display:grid;grid-template-columns:repeat(3,1fr);gap:1.5rem;margin-top:1rem'>
            <div>
              <div style='font-size:.68rem;color:#8b949e;text-transform:uppercase'>Accuracy</div>
              <div style='font-size:1.6rem;font-weight:700;color:#bc8cff;font-family:Space Mono,monospace'>
                {lr['accuracy']*100:.2f}%
              </div>
            </div>
            <div>
              <div style='font-size:.68rem;color:#8b949e;text-transform:uppercase'>F1-Score</div>
              <div style='font-size:1.6rem;font-weight:700;color:#bc8cff;font-family:Space Mono,monospace'>
                {lr['f1']:.4f}
              </div>
            </div>
            <div>
              <div style='font-size:.68rem;color:#8b949e;text-transform:uppercase'>AUC-ROC</div>
              <div style='font-size:1.6rem;font-weight:700;color:#bc8cff;font-family:Space Mono,monospace'>
                {lr['auc']:.4f}
              </div>
            </div>
          </div>
          <div style='margin-top:1rem;font-size:.8rem;color:#8b949e'>
            Architecture: Embedding(5000,128) → BiLSTM(128) → BiLSTM(64) → Dense(64) → Dense(32) → Sigmoid
          </div>
        </div>""", unsafe_allow_html=True)

        # ── LSTM vs Classical comparison ──────────────────────────
        st.markdown("<div class='sec'>Bi-LSTM vs Classical Models</div>", unsafe_allow_html=True)
        all_compare = {**indiv_classical,"Bi-LSTM":lr}
        comp_names  = list(all_compare.keys())
        comp_snames = [MODEL_SHORT.get(n,n[:5]) for n in comp_names]
        comp_colors = [MODEL_COLORS.get(n,"#888") for n in comp_names]

        fig_cmp=make_subplots(rows=1,cols=3,subplot_titles=("Accuracy (%)","F1-Score","AUC-ROC"))
        for ci,(metric,mul,rng) in enumerate([("accuracy",100,[70,100]),("f1",1,[0.7,1.0]),("auc",1,[0.7,1.0])],1):
            vals=[all_compare[n][metric]*mul for n in comp_names]
            fig_cmp.add_trace(go.Bar(x=comp_snames,y=vals,marker_color=comp_colors,
                text=[f"{v:.1f}%" if metric=="accuracy" else f"{v:.3f}" for v in vals],
                textposition="outside",showlegend=False,textfont=dict(color="#c9d1d9")),row=1,col=ci)
            fig_cmp.update_yaxes(range=rng,gridcolor="#21262d",row=1,col=ci)
        fig_cmp.update_layout(**PL,height=360,title="Bi-LSTM vs Classical Models")
        st.plotly_chart(fig_cmp,use_container_width=True)

        # ── ROC: LSTM vs all ──────────────────────────────────────
        st.markdown("<div class='sec'>ROC Curve — Bi-LSTM vs Classical</div>", unsafe_allow_html=True)
        fig_roc=go.Figure()
        for name,r in indiv_classical.items():
            fpr,tpr,_=roc_curve(y_test,r["y_prob"])
            fig_roc.add_trace(go.Scatter(x=fpr,y=tpr,mode="lines",
                name=f"{MODEL_SHORT.get(name,name)} ({r['auc']:.3f})",
                line=dict(color=MODEL_COLORS.get(name,"#888"),width=1.5,dash="dot")))
        fpr_l,tpr_l,_=roc_curve(y_test,lr["y_prob"])
        fig_roc.add_trace(go.Scatter(x=fpr_l,y=tpr_l,mode="lines",
            name=f"Bi-LSTM ({lr['auc']:.3f})",line=dict(color=C["purple"],width=3.5)))
        fig_roc.add_trace(go.Scatter(x=[0,1],y=[0,1],mode="lines",line=dict(color="#444",dash="dash"),showlegend=False))
        fig_roc.update_layout(**PL,title="ROC — Bi-LSTM (solid) vs Classical (dotted)",height=400,
                              xaxis_title="FPR",yaxis_title="TPR",
                              legend=dict(bgcolor="#161b22",bordercolor="#30363d",borderwidth=1))
        st.plotly_chart(fig_roc,use_container_width=True)

        # ── Confusion matrix ──────────────────────────────────────
        st.markdown("<div class='sec'>Confusion Matrix & Classification Report</div>", unsafe_allow_html=True)
        cl,cr=st.columns([1,1])
        with cl:
            cm=confusion_matrix(y_test,lr["y_pred"])
            pct=cm.astype("float")/cm.sum(axis=1)[:,np.newaxis]*100
            fig_cm=go.Figure(go.Heatmap(z=pct,x=["Pred Fake","Pred Genuine"],y=["True Fake","True Genuine"],
                colorscale=[[0,"#161b22"],[0.4,"#1a1040"],[1,"#bc8cff"]],
                text=[[f"{v:.1f}%" for v in row] for row in pct],
                texttemplate="%{text}",textfont=dict(size=15,color="white"),showscale=False))
            fig_cm.update_layout(PL,height=300,title="Bi-LSTM Confusion Matrix",margin=dict(l=8,r=8,t=50,b=8))
            st.plotly_chart(fig_cm,use_container_width=True)
        with cr:
            rpt=classification_report(y_test,lr["y_pred"],target_names=["Fake","Genuine"],output_dict=True)
            st.markdown("**Classification Report**")
            st.dataframe(pd.DataFrame(rpt).T.round(4),use_container_width=True)

        # ── Training history ──────────────────────────────────────
        if os.path.exists("lstm_history.pkl"):
            with open("lstm_history.pkl","rb") as f: hist = pickle.load(f)
            st.markdown("<div class='sec'>Training History</div>", unsafe_allow_html=True)
            epochs = list(range(1,len(hist["accuracy"])+1))
            h1,h2=st.columns(2)
            with h1:
                fig_h=go.Figure()
                fig_h.add_trace(go.Scatter(x=epochs,y=hist["accuracy"],mode="lines+markers",name="Train",line=dict(color=C["genuine"],width=2.5)))
                fig_h.add_trace(go.Scatter(x=epochs,y=hist["val_accuracy"],mode="lines+markers",name="Val",line=dict(color=C["neutral"],width=2.5,dash="dash")))
                fig_h.update_layout(**PL,title="Accuracy per Epoch",height=280,xaxis_title="Epoch",yaxis_title="Accuracy")
                st.plotly_chart(fig_h,use_container_width=True)
            with h2:
                fig_h2=go.Figure()
                fig_h2.add_trace(go.Scatter(x=epochs,y=hist["loss"],mode="lines+markers",name="Train",line=dict(color=C["fake"],width=2.5)))
                fig_h2.add_trace(go.Scatter(x=epochs,y=hist["val_loss"],mode="lines+markers",name="Val",line=dict(color=C["amber"],width=2.5,dash="dash")))
                fig_h2.update_layout(**PL,title="Loss per Epoch",height=280,xaxis_title="Epoch",yaxis_title="Loss")
                st.plotly_chart(fig_h2,use_container_width=True)

# ════════════════════════════════════════════════════════════════
# ENSEMBLE PAGE
# ════════════════════════════════════════════════════════════════
elif "Ensemble" in page:
    st.markdown("<div class='htitle' style='font-family:Space Mono,monospace;color:#e6edf3;font-size:1.45rem;margin-bottom:1rem'>🤝 Voting Ensemble (LR + NB + SVM)</div>", unsafe_allow_html=True)
    st.markdown("""
    <div class='ibox'>
      <b style='color:#ff9f43'>What is the Voting Ensemble?</b><br>
      Combines three models using <b>weighted soft voting</b>:
      LR (40%) + SVM (30%) + NB (30%). Each outputs a probability — the ensemble takes the
      weighted average. This reduces individual errors → higher accuracy.<br><br>
      <b>Why these 3?</b> LR = linear boundaries · SVM = maximum-margin separation ·
      NB = word frequency probabilities. Their errors are different, so combining cancels weaknesses.
    </div>""", unsafe_allow_html=True)

    if not has_ensemble:
        st.warning("⚠️ Ensemble models not found. Run Cell 34 in the notebook first.")
    else:
        er=results["Voting Ensemble"]
        best_c_name=max(indiv_classical,key=lambda x:indiv_classical[x]["accuracy"])
        gain=(er["accuracy"]-indiv_classical[best_c_name]["accuracy"])*100

        st.markdown(f"""
        <div class='ens-card'>
          <div style='font-size:.72rem;color:#8b949e;text-transform:uppercase;letter-spacing:2px'>
            🤝 Voting Ensemble (LR 40% + SVM 30% + NB 30%)
          </div>
          <div style='display:grid;grid-template-columns:repeat(3,1fr);gap:1.5rem;margin-top:1rem'>
            <div><div style='font-size:.68rem;color:#8b949e;text-transform:uppercase'>Accuracy</div>
            <div style='font-size:1.6rem;font-weight:700;color:#ff9f43;font-family:Space Mono,monospace'>{er["accuracy"]*100:.2f}%</div></div>
            <div><div style='font-size:.68rem;color:#8b949e;text-transform:uppercase'>F1-Score</div>
            <div style='font-size:1.6rem;font-weight:700;color:#ff9f43;font-family:Space Mono,monospace'>{er["f1"]:.4f}</div></div>
            <div><div style='font-size:.68rem;color:#8b949e;text-transform:uppercase'>AUC-ROC</div>
            <div style='font-size:1.6rem;font-weight:700;color:#ff9f43;font-family:Space Mono,monospace'>{er["auc"]:.4f}</div></div>
          </div>
          <div style='margin-top:1rem;font-size:.8rem;color:#8b949e'>
            vs best individual ({best_c_name} {indiv_classical[best_c_name]["accuracy"]*100:.2f}%) →
            gain: <span style='color:{"#3fb950" if gain>=0 else "#f85149"}'>{gain:+.2f}%</span>
          </div>
        </div>""", unsafe_allow_html=True)

        st.markdown("<div class='sec'>Ensemble vs All Models</div>", unsafe_allow_html=True)
        all_for_cmp={**indiv_classical,"Voting Ensemble":er}
        cmp_n=[*list(indiv_classical.keys()),"Voting Ensemble"]
        cmp_s=[MODEL_SHORT.get(n,n[:5]) for n in cmp_n]
        cmp_c=[MODEL_COLORS.get(n,"#888") for n in cmp_n]
        fig_cmp=make_subplots(rows=1,cols=3,subplot_titles=("Accuracy (%)","F1-Score","AUC-ROC"))
        for ci,(metric,mul,rng) in enumerate([("accuracy",100,[70,100]),("f1",1,[0.7,1.0]),("auc",1,[0.7,1.0])],1):
            vals=[all_for_cmp[n][metric]*mul for n in cmp_n]
            fig_cmp.add_trace(go.Bar(x=cmp_s,y=vals,marker_color=cmp_c,
                text=[f"{v:.1f}%" if metric=="accuracy" else f"{v:.3f}" for v in vals],
                textposition="outside",showlegend=False,textfont=dict(color="#c9d1d9")),row=1,col=ci)
            fig_cmp.update_yaxes(range=rng,gridcolor="#21262d",row=1,col=ci)
        fig_cmp.update_layout(**PL,height=360,title="Voting Ensemble vs Individual Models")
        st.plotly_chart(fig_cmp,use_container_width=True)

        # ROC
        st.markdown("<div class='sec'>ROC Curve</div>", unsafe_allow_html=True)
        fig_roc=go.Figure()
        for name,r in indiv_classical.items():
            fpr,tpr,_=roc_curve(y_test,r["y_prob"])
            fig_roc.add_trace(go.Scatter(x=fpr,y=tpr,mode="lines",
                name=f"{MODEL_SHORT.get(name,name)} ({r['auc']:.3f})",
                line=dict(color=MODEL_COLORS.get(name,"#888"),width=1.5,dash="dot")))
        fpr_e,tpr_e,_=roc_curve(y_test,er["y_prob"])
        fig_roc.add_trace(go.Scatter(x=fpr_e,y=tpr_e,mode="lines",
            name=f"Ensemble ({er['auc']:.3f})",line=dict(color=C["orange"],width=3.5)))
        fig_roc.add_trace(go.Scatter(x=[0,1],y=[0,1],mode="lines",line=dict(color="#444",dash="dash"),showlegend=False))
        fig_roc.update_layout(**PL,title="ROC — Ensemble (solid) vs Individuals (dotted)",height=400,
                              xaxis_title="FPR",yaxis_title="TPR",
                              legend=dict(bgcolor="#161b22",bordercolor="#30363d",borderwidth=1))
        st.plotly_chart(fig_roc,use_container_width=True)

        cl,cr=st.columns([1,1])
        with cl:
            cm=confusion_matrix(y_test,er["y_pred"])
            pct=cm.astype("float")/cm.sum(axis=1)[:,np.newaxis]*100
            fig_cm=go.Figure(go.Heatmap(z=pct,x=["Pred Fake","Pred Genuine"],y=["True Fake","True Genuine"],
                colorscale=[[0,"#161b22"],[0.4,"#2a1a06"],[1,"#ff9f43"]],
                text=[[f"{v:.1f}%" for v in row] for row in pct],
                texttemplate="%{text}",textfont=dict(size=15,color="white"),showscale=False))
            fig_cm.update_layout(PL,height=300,title="Ensemble Confusion Matrix",margin=dict(l=8,r=8,t=50,b=8))
            st.plotly_chart(fig_cm,use_container_width=True)
        with cr:
            rpt_e=classification_report(y_test,er["y_pred"],target_names=["Fake","Genuine"],output_dict=True)
            st.markdown("**Classification Report**")
            st.dataframe(pd.DataFrame(rpt_e).T.round(4),use_container_width=True)

# ════════════════════════════════════════════════════════════════
# SHAP
# ════════════════════════════════════════════════════════════════
elif "SHAP" in page:
    st.markdown("<div class='htitle' style='font-family:Space Mono,monospace;color:#e6edf3;font-size:1.45rem;margin-bottom:1rem'>💡 SHAP Explainability</div>", unsafe_allow_html=True)
    st.markdown("""<div class='ibox'><b style='color:#58a6ff'>What is SHAP?</b><br>
    SHAP (SHapley Additive exPlanations) assigns each word a score showing how much it pushed
    the model toward Genuine or Fake. Based on Logistic Regression model.
    Positive score = genuine signal. Negative score = fake signal.</div>""", unsafe_allow_html=True)
    with st.spinner("Computing SHAP values…"):
        sidx=np.random.choice(X_test_tfidf.shape[0],size=min(200,X_test_tfidf.shape[0]),replace=False)
        Xs=X_test_tfidf[sidx]; sv=explainer.shap_values(Xs)
    mean_sv=np.abs(sv).mean(axis=0); top25=np.argsort(mean_sv)[::-1][:25]; dir_sv=sv.mean(axis=0)[top25]
    st.markdown("<div class='sec'>Top 25 Words — Global Impact</div>",unsafe_allow_html=True)
    fig_g=go.Figure(go.Bar(y=feature_names[top25],x=dir_sv,orientation="h",
        marker_color=[C["genuine"] if v>0 else C["fake"] for v in dir_sv],
        text=[f"{v:+.4f}" for v in dir_sv],textposition="outside",textfont=dict(color="#c9d1d9",size=10)))
    fig_g.add_vline(x=0,line_dash="dash",line_color="#8b949e")
    fig_g.update_layout(PL,title="Mean SHAP Value  (← Fake | Genuine →)",height=650,
                        yaxis=dict(autorange="reversed"),xaxis_title="Mean SHAP Value")
    st.plotly_chart(fig_g,use_container_width=True)
    all_dir=sv.mean(axis=0); cp,cn=st.columns(2)
    with cp:
        st.markdown("**🟢 Genuine-signal words**")
        st.markdown("".join([f"<span class='pg'>{feature_names[i]} ({all_dir[i]:+.3f})</span>"
                             for i in np.argsort(all_dir)[::-1][:15]]),unsafe_allow_html=True)
    with cn:
        st.markdown("**🔴 Fake-signal words**")
        st.markdown("".join([f"<span class='pr'>{feature_names[i]} ({all_dir[i]:+.3f})</span>"
                             for i in np.argsort(all_dir)[:15]]),unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════
# LIVE DETECTOR
# ════════════════════════════════════════════════════════════════
elif "Detector" in page:
    st.markdown("<div class='htitle' style='font-family:Space Mono,monospace;color:#e6edf3;font-size:1.45rem;margin-bottom:1rem'>🔍 Live Review Detector</div>", unsafe_allow_html=True)
    ci,cs=st.columns([3,1])
    with cs:
        sel_clf=st.selectbox("Model",list(results.keys()))
        threshold=st.slider("Decision Threshold",0.3,0.7,0.5,0.05)
        show_shap_flag=st.checkbox("Show SHAP",True)
    with ci:
        review_input=st.text_area("Paste review here",height=155,
            placeholder="e.g. This product is absolutely amazing! Best purchase ever!!!")
    st.markdown("**Quick samples:**")
    s1,s2,s3=st.columns(3)
    samples={"⚠️ Likely Fake":"This is absolutely the best product ever made! Five stars! Amazing!! Buy it NOW!!!",
             "✅ Likely Genuine":"Stopped working after 3 weeks. Build quality is cheap and customer service ignored my emails.",
             "🤔 Neutral":"Does what it says. Arrived on time. Average quality for the price."}
    for (lbl,txt),col in zip(samples.items(),[s1,s2,s3]):
        if col.button(lbl,use_container_width=True): st.session_state["rv"]=txt
    if "rv" in st.session_state and not review_input: review_input=st.session_state["rv"]

    if st.button("🔍  Analyze Review",use_container_width=True) and review_input.strip():
        with st.spinner("Analyzing…"):
            cleaned=clean_text(review_input)
            r=results[sel_clf]
            if r.get("kind")=="lstm" and lstm_model is not None:
                from tensorflow.keras.preprocessing.sequence import pad_sequences as ps
                seq=ps(lstm_tokenizer.texts_to_sequences([cleaned]),
                       maxlen=lstm_params["max_len"],padding="post",truncating="post")
                pg=float(lstm_model.predict(seq,verbose=0)[0][0])
            elif r.get("kind")=="ensemble":
                vin=vectorizer.transform([cleaned])
                lr_p=r["lr_base"].predict_proba(vin)[:,1][0]
                nb_p=r["nb_base"].predict_proba(vin)[:,1][0]
                sv_p=r["svm_base"].predict_proba(vin)[:,1][0]
                pg=0.4*lr_p+0.3*sv_p+0.3*nb_p
            else:
                vin=vectorizer.transform([cleaned])
                clf=r["model"]
                try:    pg=clf.predict_proba(vin)[0][1]
                except: pg=float(1/(1+np.exp(-clf.decision_function(vin)[0])))

            is_g=pg>=threshold; conf=pg if is_g else 1-pg
            lc=C["genuine"] if is_g else C["fake"]
            verdict="✅  GENUINE" if is_g else "⚠️  FAKE"
            css_class="pred-g" if is_g else "pred-f"

        st.markdown(f"""
        <div class='{css_class}'>
          <div style='font-size:.72rem;color:#8b949e;text-transform:uppercase;letter-spacing:2px'>
            Prediction ({sel_clf})
          </div>
          <div class='plbl' style='color:{lc}'>{verdict}</div>
          <div class='pcnf'>Confidence: <b style='color:{lc}'>{conf*100:.1f}%</b>
            &nbsp;|&nbsp; P(Genuine): <b>{pg*100:.1f}%</b></div>
        </div>""",unsafe_allow_html=True)

        cg,cm_=st.columns([2,3])
        with cg:
            fig_gauge=go.Figure(go.Indicator(mode="gauge+number",value=pg*100,
                title={"text":"Genuine Probability","font":{"color":"#c9d1d9","size":12}},
                number={"suffix":"%","font":{"color":lc,"size":26}},
                gauge={"axis":{"range":[0,100],"tickcolor":"#8b949e"},
                       "bar":{"color":lc},"bgcolor":"#21262d",
                       "steps":[{"range":[0,threshold*100],"color":"#2d1518"},
                                 {"range":[threshold*100,100],"color":"#0d2619"}],
                       "threshold":{"line":{"color":"#e3b341","width":2},"thickness":0.75,"value":threshold*100}}))
            fig_gauge.update_layout(paper_bgcolor="#161b22",font_color="#c9d1d9",height=240,margin=dict(l=20,r=20,t=40,b=10))
            st.plotly_chart(fig_gauge,use_container_width=True)
        with cm_:
            blob=TextBlob(review_input); a,b=st.columns(2)
            a.metric("Words",len(review_input.split())); a.metric("Exclamations",review_input.count("!")); a.metric("Polarity",f"{blob.sentiment.polarity:+.2f}")
            b.metric("Characters",len(review_input)); b.metric("Capital Ratio",f"{sum(1 for c in review_input if c.isupper())/(len(review_input)+1):.2%}"); b.metric("Subjectivity",f"{blob.sentiment.subjectivity:.2f}")

        if show_shap_flag and r.get("kind") != "lstm":
            vin_s=vectorizer.transform([cleaned])
            st.markdown("<div class='sec'>Word-Level SHAP</div>",unsafe_allow_html=True)
            sv_=explainer.shap_values(vin_s)[0]; tp=np.argsort(sv_)[::-1][:8]; tn=np.argsort(sv_)[:8]
            cp2,cn2=st.columns(2)
            with cp2:
                st.markdown("**Words → Genuine**")
                st.markdown("".join([f"<span class='pg'>{feature_names[i]} ({sv_[i]:+.3f})</span>" for i in tp if sv_[i]>0]) or "<span style='color:#8b949e'>None</span>",unsafe_allow_html=True)
            with cn2:
                st.markdown("**Words → Fake**")
                st.markdown("".join([f"<span class='pr'>{feature_names[i]} ({sv_[i]:+.3f})</span>" for i in tn if sv_[i]<0]) or "<span style='color:#8b949e'>None</span>",unsafe_allow_html=True)
            ta=np.argsort(np.abs(sv_))[::-1][:15]
            fig_e=go.Figure(go.Bar(y=feature_names[ta],x=sv_[ta],orientation="h",
                marker_color=[C["genuine"] if v>0 else C["fake"] for v in sv_[ta]],
                text=[f"{v:+.4f}" for v in sv_[ta]],textposition="outside",textfont=dict(color="#c9d1d9",size=10)))
            fig_e.add_vline(x=0,line_dash="dash",line_color="#8b949e")
            fig_e.update_layout(PL,height=420,title="Top 15 Words — This Review",
                                yaxis=dict(autorange="reversed"),xaxis_title="SHAP Value")
            st.plotly_chart(fig_e,use_container_width=True)
        elif show_shap_flag and r.get("kind")=="lstm":
            st.info("SHAP word-level explanation is based on Logistic Regression. For Bi-LSTM, the gauge above shows the prediction confidence.")
