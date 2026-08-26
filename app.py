import itertools, numpy as np, pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix)

st.set_page_config(page_title="Loan Approval Prediction", page_icon="🏦", layout="wide")
st.markdown("""
<style>
.main{background:#f5fbf5}
.metric-card{background:white;border-radius:12px;padding:1.2rem;
             box-shadow:0 2px 8px rgba(0,0,0,.08);text-align:center}
.proj-header{background:linear-gradient(135deg,#27ae60,#1a7a42);color:white;
             padding:1.4rem 2rem;border-radius:12px;margin-bottom:1rem}
</style>""", unsafe_allow_html=True)

FEATURES = ["income","credit_score","loan_amount","loan_term",
            "employment_years","dti_ratio","num_credit_lines"]
CLASS_NAMES = ["Rejected","Approved"]

@st.cache_data
def load_data():
    return pd.read_csv("loan_data.csv")

@st.cache_resource
def train_models(df):
    X = df[FEATURES]; y = df["Approved"]
    X_tr,X_te,y_tr,y_te = train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    models = {
        "Logistic Regression": LogisticRegression(max_iter=500,random_state=42),
        "Decision Tree":        DecisionTreeClassifier(max_depth=8,random_state=42),
        "Random Forest":        RandomForestClassifier(n_estimators=150,random_state=42),
    }
    results,cms,trained = {},{},{}
    for name,m in models.items():
        m.fit(X_tr,y_tr); pred=m.predict(X_te); trained[name]=m
        results[name] = {
            "Accuracy":  round(accuracy_score(y_te,pred)*100,2),
            "Precision": round(precision_score(y_te,pred,zero_division=0)*100,2),
            "Recall":    round(recall_score(y_te,pred)*100,2),
            "F1 Score":  round(f1_score(y_te,pred)*100,2),
        }
        cms[name] = confusion_matrix(y_te, pred)
    return trained,results,cms

df = load_data()
trained,results,cms = train_models(df)

def plot_cm(cm,title):
    fig,ax = plt.subplots(figsize=(5,4))
    im = ax.imshow(cm,cmap=plt.cm.Greens)
    plt.colorbar(im,ax=ax)
    ax.set_xticks([0,1]); ax.set_yticks([0,1])
    ax.set_xticklabels(CLASS_NAMES); ax.set_yticklabels(CLASS_NAMES)
    thresh=cm.max()/2
    for i,j in itertools.product(range(2),range(2)):
        ax.text(j,i,cm[i,j],ha="center",va="center",fontsize=14,fontweight="bold",
                color="white" if cm[i,j]>thresh else "black")
    ax.set_ylabel("Actual"); ax.set_xlabel("Predicted")
    ax.set_title(title,fontsize=12,fontweight="bold"); fig.tight_layout()
    return fig

st.markdown("""<div class="proj-header">
<h2 style="margin:0">🏦 Loan Approval Prediction</h2>
<p style="margin:4px 0 0">Predicts whether a loan application will be approved based on applicant's financial profile</p>
</div>""", unsafe_allow_html=True)

tab1,tab2,tab3,tab4 = st.tabs(["🔮 Predict","📊 Model Comparison","🔥 Confusion Matrix","📈 Data Insights"])

with tab1:
    st.subheader("Enter Applicant Details")
    c1,c2 = st.columns(2,gap="large")
    with c1:
        income    = st.number_input("💵 Annual Income ($)",20000,150000,60000,step=1000)
        credit    = st.slider("📊 Credit Score",300,850,650)
        loan_amt  = st.number_input("💰 Loan Amount ($)",5000,50000,20000,step=500)
        loan_term = st.selectbox("📅 Loan Term (months)",[12,24,36,60,120,180,240,360],index=3)
    with c2:
        emp_years = st.slider("💼 Employment Years",0.0,30.0,5.0,step=0.5)
        dti       = st.slider("📉 Debt-to-Income Ratio",0.05,0.65,0.30,step=0.01)
        num_cl    = st.slider("💳 Number of Credit Lines",1,15,5)
        model_sel = st.radio("🤖 Model",list(results.keys()),horizontal=True)

    if st.button("🔮 Predict Loan Approval",use_container_width=True,type="primary"):
        inp = pd.DataFrame([[income,credit,loan_amt,loan_term,emp_years,dti,num_cl]],
                           columns=FEATURES)
        model = trained[model_sel]
        pred  = model.predict(inp)[0]
        prob  = model.predict_proba(inp)[0][1]*100

        c1,c2,c3 = st.columns(3)
        clr = "#27ae60" if pred==1 else "#e74c3c"
        c1.markdown(f"""<div class="metric-card"><div style="font-size:2rem;font-weight:700;color:{clr}">
        {"✅ Approved" if pred==1 else "❌ Rejected"}</div><div style="color:#7f8c8d">Decision</div></div>""",
        unsafe_allow_html=True)
        c2.markdown(f"""<div class="metric-card"><div style="font-size:2rem;font-weight:700;color:{clr}">
        {prob:.1f}%</div><div style="color:#7f8c8d">Approval Probability</div></div>""",unsafe_allow_html=True)
        c3.markdown(f"""<div class="metric-card"><div style="font-size:2rem;font-weight:700;color:#3498db">
        {credit}</div><div style="color:#7f8c8d">Credit Score</div></div>""",unsafe_allow_html=True)

        if pred==1:
            st.success(f"🎉 Loan approved! Estimated approval probability: {prob:.1f}%")
        else:
            tips = []
            if credit < 650: tips.append("improve your credit score (aim for 650+)")
            if dti > 0.40:   tips.append("reduce your debt-to-income ratio below 40%")
            if emp_years < 2: tips.append("build more employment history")
            st.error("❌ Loan rejected. To improve your chances: " + ("; ".join(tips) if tips else "review your financials."))

with tab2:
    st.subheader("Model Performance Comparison")
    res_df = pd.DataFrame(results).T.reset_index().rename(columns={"index":"Model"})
    st.dataframe(res_df.style.highlight_max(subset=["Accuracy","Precision","Recall","F1 Score"],
                 color="#d4edda").format({c:"{:.2f}%" for c in ["Accuracy","Precision","Recall","F1 Score"]}),
                 use_container_width=True,hide_index=True)

    fig,ax = plt.subplots(figsize=(8,3.5))
    x = np.arange(len(results)); w = 0.2
    for i,(m,c) in enumerate(zip(["Accuracy","Precision","Recall","F1 Score"],
                                  ["#27ae60","#e74c3c","#3498db","#f39c12"])):
        ax.bar(x+i*w,[results[r][m] for r in results],w,label=m,color=c,alpha=0.85)
    ax.set_xticks(x+w*1.5); ax.set_xticklabels(list(results.keys()),fontsize=10)
    ax.set_ylim(0,110); ax.set_ylabel("Score (%)"); ax.legend()
    ax.grid(True,axis="y",alpha=0.3)
    ax.set_title("Model Comparison",fontsize=13,fontweight="bold")
    fig.tight_layout(); st.pyplot(fig)

with tab3:
    st.subheader("Confusion Matrix")
    sel = st.radio("Select model",list(results.keys()),horizontal=True,key="cm_sel")
    st.pyplot(plot_cm(cms[sel],f"Confusion Matrix — {sel}"))

with tab4:
    st.subheader("Dataset Insights")
    c1,c2 = st.columns(2)
    with c1:
        fig,ax = plt.subplots(figsize=(5,3.5))
        ax.pie(df["Approved"].value_counts(),[0,.05],labels=CLASS_NAMES,
               colors=["#e74c3c","#27ae60"],autopct="%1.1f%%",startangle=90)
        ax.set_title("Approval Distribution"); st.pyplot(fig)
    with c2:
        fig,ax = plt.subplots(figsize=(5,3.5))
        for val,lbl,clr in [(0,"Rejected","#e74c3c"),(1,"Approved","#27ae60")]:
            ax.hist(df[df["Approved"]==val]["credit_score"],bins=25,alpha=0.6,label=lbl,color=clr)
        ax.set_xlabel("Credit Score"); ax.set_ylabel("Count")
        ax.set_title("Credit Score by Approval Status"); ax.legend()
        fig.tight_layout(); st.pyplot(fig)
